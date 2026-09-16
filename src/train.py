"""Training orchestration for the standalone v5 emulator."""

from pathlib import Path
import hashlib

import numpy as np
import torch

from . import checkpoint as checkpoint_io
from .data import create_data_loaders, load_dataset, preprocess_dataset, split_dataset
from .model import MLPEmulator
from .directional_training import (
    DirectionalPairSampler, directional_batch_loss, evaluate_directional_loss,
    split_directional_pairs, validate_directional_metadata, validate_directional_bases,
)


def _device(device):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def set_random_seed(seed):
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _warmup_cosine_learning_rate(
    epoch,
    schedule_epochs,
    learning_rate,
    warmup_epochs,
    warmup_start_factor,
    minimum_learning_rate,
):
    """Return the learning rate used by one one-indexed epoch."""

    if warmup_epochs > 0 and epoch <= warmup_epochs:
        if warmup_epochs == 1:
            return float(learning_rate)
        progress = (epoch - 1) / (warmup_epochs - 1)
        start = learning_rate * warmup_start_factor
        return float(start + progress * (learning_rate - start))

    if schedule_epochs == 1:
        return float(learning_rate)
    if warmup_epochs == 0:
        progress = (epoch - 1) / (schedule_epochs - 1)
    else:
        progress = (epoch - warmup_epochs) / (
            schedule_epochs - warmup_epochs
        )
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return float(
        minimum_learning_rate
        + (learning_rate - minimum_learning_rate) * cosine
    )


def _mean_squared_error(prediction, target):
    """NC/ccbar weighted MSE of log sigma; model outputs remain raw sigma."""

    NC_OUTPUTS = 163
    CCBAR_OUTPUTS = 34

    NC_WEIGHT = 0.3
    CCBAR_WEIGHT = 0.7
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("prediction and target must have the same 2D shape")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise RuntimeError("prediction and target must be finite")

    squared_error = (torch.log(prediction) - torch.log(target)).square()

    # 保留其他非197输出模型的原始行为
    if prediction.shape[1] != NC_OUTPUTS + CCBAR_OUTPUTS:
        return squared_error.mean()

    nc_mse = squared_error[:, :NC_OUTPUTS].mean()
    ccbar_mse = squared_error[:, NC_OUTPUTS:].mean()

    weight_sum = NC_WEIGHT + CCBAR_WEIGHT
    return (
        NC_WEIGHT * nc_mse
        + CCBAR_WEIGHT * ccbar_mse
    ) / weight_sum


def _layer_gradient_statistics(model):
    """Return pre-update gradient statistics grouped by network layer."""

    accumulated = {}
    for parameter_name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        if not torch.isfinite(gradient).all():
            raise RuntimeError(
                f"Training produced a non-finite gradient in {parameter_name}"
            )
        layer_name = parameter_name.rpartition(".")[0] or parameter_name
        layer = accumulated.setdefault(
            layer_name, {"squared_l2": 0.0, "max_abs": 0.0, "numel": 0}
        )
        layer["squared_l2"] += float(gradient.double().square().sum().item())
        layer["max_abs"] = max(
            layer["max_abs"], float(gradient.abs().max().item())
        )
        layer["numel"] += gradient.numel()

    statistics = {}
    for layer_name, values in accumulated.items():
        l2_norm = float(np.sqrt(values["squared_l2"]))
        statistics[layer_name] = {
            "l2_norm": l2_norm,
            "rms": float(l2_norm / np.sqrt(values["numel"])),
            "max_abs": values["max_abs"],
        }
    return statistics


def _format_layer_gradients(layer_statistics):
    ranked = sorted(
        layer_statistics.items(), key=lambda item: item[1]["rms"], reverse=True
    )
    return " | ".join(
        f"{name}: rms={values['rms']:.2e}, "
        f"l2={values['l2_norm']:.2e}, max={values['max_abs']:.2e}"
        for name, values in ranked
    )


def train_model(
    model, train_loader, validation_loader, learning_rate=2.0e-4,
    weight_decay=1.0e-4, warmup_epochs=100,
    warmup_start_factor=0.1, minimum_learning_rate=1.0e-7,
    number_epochs=2500, schedule_epochs=None, print_every=20,
    device=None,
    directional_train_pairs=None, directional_validation_pairs=None,
    directional_weight=1.0e-3, directional_batch_size=16,
    directional_seed=22, directional_response_floor=1.0e-4,
):
    """Train exactly ``number_epochs`` and return the final epoch model.

    The ordinary loss is NC/ccbar weighted log-sigma MSE. Optional exact
    directional pairs add a separate central-response objective in float64.
    ``schedule_epochs`` fixes the cosine schedule horizon, so a shorter rerun
    can reproduce the corresponding prefix of a longer exploratory run.
    """

    if isinstance(learning_rate, bool) or not isinstance(
        learning_rate, (int, float, np.integer, np.floating)
    ):
        raise TypeError("learning_rate must be a real number")
    if isinstance(weight_decay, bool) or not isinstance(
        weight_decay, (int, float, np.integer, np.floating)
    ):
        raise TypeError("weight_decay must be a real number")
    if not np.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be finite and positive")
    if not np.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("learning_rate must be positive and weight_decay non-negative")
    if (
        isinstance(number_epochs, bool)
        or not isinstance(number_epochs, (int, np.integer))
        or number_epochs < 1
    ):
        raise ValueError("number_epochs must be a positive integer")
    number_epochs = int(number_epochs)
    if schedule_epochs is None:
        schedule_epochs = number_epochs
    if (
        isinstance(schedule_epochs, bool)
        or not isinstance(schedule_epochs, (int, np.integer))
    ):
        raise TypeError("schedule_epochs must be an integer")
    schedule_epochs = int(schedule_epochs)
    if schedule_epochs < number_epochs:
        raise ValueError("schedule_epochs must be at least number_epochs")
    if isinstance(print_every, bool) or not isinstance(
        print_every, (int, np.integer)
    ) or print_every < 1:
        raise ValueError("number_epochs and print_every must be positive")
    if not isinstance(warmup_epochs, (int, np.integer)) or isinstance(
        warmup_epochs, bool
    ):
        raise TypeError("warmup_epochs must be an integer")
    if not 0 <= warmup_epochs < schedule_epochs:
        raise ValueError("warmup_epochs must be in [0, schedule_epochs)")
    if isinstance(warmup_start_factor, bool) or not isinstance(
        warmup_start_factor, (int, float, np.integer, np.floating)
    ):
        raise TypeError("warmup_start_factor must be a real number")
    if not np.isfinite(warmup_start_factor) or not 0.0 < warmup_start_factor <= 1.0:
        raise ValueError("warmup_start_factor must be in (0, 1]")
    if isinstance(minimum_learning_rate, bool) or not isinstance(
        minimum_learning_rate, (int, float, np.integer, np.floating)
    ):
        raise TypeError("minimum_learning_rate must be a real number")
    if not np.isfinite(minimum_learning_rate) or not 0.0 <= minimum_learning_rate <= learning_rate:
        raise ValueError(
            "minimum_learning_rate must be in [0, learning_rate]"
        )
    if len(train_loader.dataset) == 0 or len(validation_loader.dataset) == 0:
        raise ValueError("Training and validation loaders must be non-empty")

    directional_enabled = directional_train_pairs is not None
    if directional_enabled != (directional_validation_pairs is not None):
        raise ValueError("Directional training and validation pairs must be supplied together")
    if directional_enabled:
        if not np.isfinite(directional_weight) or directional_weight <= 0:
            raise ValueError("directional_weight must be finite and positive when pairs are supplied")
        if not np.isfinite(directional_response_floor) or directional_response_floor <= 0:
            raise ValueError("directional_response_floor must be finite and positive")
        if (
            isinstance(directional_batch_size, bool)
            or not isinstance(directional_batch_size, (int, np.integer))
            or directional_batch_size < 1
        ):
            raise ValueError("directional_batch_size must be a positive integer")
        if not len(directional_train_pairs) or not len(directional_validation_pairs):
            raise ValueError("Directional train/validation pairs must be non-empty")
        if np.intersect1d(directional_train_pairs.base_ids, directional_validation_pairs.base_ids).size:
            raise ValueError("Directional training and validation base IDs overlap")
        for loader in (train_loader, validation_loader):
            if any(tensor.dtype != torch.float64 for tensor in loader.dataset[0]):
                raise ValueError("Directional training requires float64 ordinary data loaders")
        model = model.double()
        pair_sampler = DirectionalPairSampler(len(directional_train_pairs), directional_seed)

    device = _device(device)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )

    layer_names = {
        parameter_name.rpartition(".")[0] or parameter_name
        for parameter_name, _ in model.named_parameters()
    }
    history = {
        "train_loss": [],
        "validation_loss": [],
        "learning_rate": [],
        "gradient_l2_norm": {name: [] for name in sorted(layer_names)},
        "gradient_rms": {name: [] for name in sorted(layer_names)},
        "gradient_max_abs": {name: [] for name in sorted(layer_names)},
        "largest_gradient_layer": [],
    }
    if directional_enabled:
        history.update({
            "directional_train_loss": [], "directional_validation_loss": [],
            "total_train_loss": [], "total_validation_loss": [],
        })
    print(f"Training device: {device}")

    for epoch in range(1, int(number_epochs) + 1):
        current_lr = _warmup_cosine_learning_rate(
            epoch=epoch,
            schedule_epochs=schedule_epochs,
            learning_rate=float(learning_rate),
            warmup_epochs=int(warmup_epochs),
            warmup_start_factor=float(warmup_start_factor),
            minimum_learning_rate=float(minimum_learning_rate),
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = current_lr

        model.train()
        train_sum, train_count = 0.0, 0
        directional_sum, total_sum = 0.0, 0.0
        epoch_gradient_statistics = {
            name: {"l2_norm": 0.0, "rms": 0.0, "max_abs": 0.0}
            for name in sorted(layer_names)
        }
        for X_batch, Y_batch in train_loader:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            base_loss = _mean_squared_error(model(X_batch), Y_batch)
            loss = base_loss
            if directional_enabled:
                pair_loss = directional_batch_loss(
                    model, directional_train_pairs,
                    pair_sampler.sample(directional_batch_size), directional_response_floor,
                )
                loss = base_loss + float(directional_weight) * pair_loss
                directional_sum += pair_loss.item() * len(X_batch)
                total_sum += loss.item() * len(X_batch)
            if not torch.isfinite(loss):
                raise RuntimeError("Training produced a non-finite loss")
            loss.backward()
            batch_gradient_statistics = _layer_gradient_statistics(model)
            for layer_name, values in batch_gradient_statistics.items():
                for metric_name, metric_value in values.items():
                    epoch_gradient_statistics[layer_name][metric_name] = max(
                        epoch_gradient_statistics[layer_name][metric_name],
                        metric_value,
                    )
            optimizer.step()
            train_sum += base_loss.item() * len(X_batch)
            train_count += len(X_batch)
        train_loss = train_sum / train_count

        model.eval()
        validation_sum, validation_count = 0.0, 0
        with torch.no_grad():
            for X_batch, Y_batch in validation_loader:
                X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
                loss = _mean_squared_error(model(X_batch), Y_batch)
                validation_sum += loss.item() * len(X_batch)
                validation_count += len(X_batch)
        validation_loss = validation_sum / validation_count
        if not np.isfinite(validation_loss):
            raise RuntimeError("Validation produced a non-finite loss")
        history["train_loss"].append(float(train_loss))
        history["validation_loss"].append(float(validation_loss))
        if directional_enabled:
            directional_validation_loss = evaluate_directional_loss(
                model, directional_validation_pairs,
                directional_batch_size, directional_response_floor,
            )
            history["directional_train_loss"].append(directional_sum / train_count)
            history["directional_validation_loss"].append(directional_validation_loss)
            history["total_train_loss"].append(total_sum / train_count)
            history["total_validation_loss"].append(
                validation_loss + float(directional_weight) * directional_validation_loss
            )
        history["learning_rate"].append(float(current_lr))
        for layer_name, values in epoch_gradient_statistics.items():
            history["gradient_l2_norm"][layer_name].append(values["l2_norm"])
            history["gradient_rms"][layer_name].append(values["rms"])
            history["gradient_max_abs"][layer_name].append(values["max_abs"])
        largest_gradient_layer = max(
            epoch_gradient_statistics,
            key=lambda name: epoch_gradient_statistics[name]["rms"],
        )
        history["largest_gradient_layer"].append(largest_gradient_layer)

        recent_loss = history["train_loss"][-21:-1]
        loss_spike = (
            len(recent_loss) == 20
            and train_loss > 2.0 * float(np.median(recent_loss))
        )

        if epoch == 1 or epoch % int(print_every) == 0 or loss_spike:
            alert = " | LOSS SPIKE" if loss_spike else ""
            print(
                f"Epoch {epoch:4d}/{number_epochs} | weighted log-sigma train MSE: "
                f"{train_loss:.3e} | validation MSE: "
                f"{validation_loss:.3e} | "
                f"LR: {current_lr:.2e} | largest gradient RMS: "
                f"{largest_gradient_layer}{alert}"
            )
            print(
                "  Pre-step layer gradients | "
                f"{_format_layer_gradients(epoch_gradient_statistics)}"
            )
            if directional_enabled:
                print(
                    f"  Directional response loss: train={history['directional_train_loss'][-1]:.3e}, "
                    f"validation={directional_validation_loss:.3e} | "
                    f"total train={history['total_train_loss'][-1]:.3e}, "
                    f"validation={history['total_validation_loss'][-1]:.3e}"
                )

    model.eval()
    history["epochs_completed"] = int(number_epochs)
    history["selected_epoch"] = int(number_epochs)
    history["schedule_epochs"] = int(schedule_epochs)
    history["final_train_loss"] = float(history["train_loss"][-1])
    history["final_validation_loss"] = float(history["validation_loss"][-1])
    if directional_enabled:
        for key in ("directional_train_loss", "directional_validation_loss", "total_train_loss", "total_validation_loss"):
            history[f"final_{key}"] = float(history[key][-1])
    print(
        f"Selected final epoch: {number_epochs}/{schedule_epochs} | weighted log-sigma "
        f"validation MSE: {history['final_validation_loss']:.3e}"
    )
    return model, history


def train_emulator(
    Nr_dir, sigma_dir, q2_labels, *, num_samples=1000,
    split_seed=22, shuffle_seed=22, model_seed=22, batch_size=32,
    learning_rate=2.0e-4, weight_decay=1.0e-4,
    warmup_epochs=100, warmup_start_factor=0.1,
    minimum_learning_rate=1.0e-7, number_epochs=2500,
    schedule_epochs=None, print_every=20,
    model_file="models/emulator_v5_logN_raw_sigma.pt", device=None, r_grid=None,
    directional_dataset=None, directional_weight=1.0e-3,
    directional_batch_size=16, directional_seed=22,
    directional_response_floor=1.0e-4, initial_model_file=None,
):
    """Load data, train ``log(N) -> sigma``, and save a v5 checkpoint."""

    q2_labels = [str(label) for label in q2_labels]
    if int(num_samples) < 2 or not q2_labels or model_file is None:
        raise ValueError("At least two samples, Q2 labels, and model_file are required")
    X, Y, sample_ids, metadata = load_dataset(
        Nr_dir, sigma_dir, q2_labels, int(num_samples), r_grid=r_grid
    )
    dataset = split_dataset(X, Y, sample_ids, split_seed)
    processed = preprocess_dataset(dataset)
    directional_enabled = directional_dataset is not None
    directional_train_pairs, directional_validation_pairs = None, None
    directional_config = None
    if directional_enabled:
        from .directional_data import load_directional_dataset

        pair_data = load_directional_dataset(directional_dataset, require_complete=True)
        validate_directional_bases(pair_data, X, sample_ids)
        directional_train_pairs, directional_validation_pairs = split_directional_pairs(
            pair_data, dataset["train_ids"], dataset["validation_ids"], metadata,
        )
        pair_digest = hashlib.sha256()
        for key in ("N0", "N_plus", "N_minus", "sigma_plus", "sigma_minus", "epsilon", "base_ids"):
            values = np.ascontiguousarray(pair_data[key])
            pair_digest.update(f"{key}:{values.dtype}:{values.shape}".encode("utf-8"))
            pair_digest.update(values.tobytes())
        directional_config = {
            "dataset": str(Path(directional_dataset).resolve()),
            "provenance": pair_data["provenance"],
            "training_arrays_sha256": pair_digest.hexdigest(),
            "weight": float(directional_weight),
            "batch_size": int(directional_batch_size),
            "seed": int(directional_seed),
            "response_floor": float(directional_response_floor),
            "sampling": "with_replacement_each_ordinary_batch",
            "split": "original_ordinary_base_ids",
            "train_pairs": len(directional_train_pairs),
            "validation_pairs": len(directional_validation_pairs),
            "train_bases": len(np.unique(directional_train_pairs.base_ids)),
            "validation_bases": len(np.unique(directional_validation_pairs.base_ids)),
            "response_definition": "D=(log(sigma_plus)-log(sigma_minus))/(2*epsilon)",
            "loss_definition": (
                "mean_pairs(weighted_outputs((D_prediction-D_exact)^2) / "
                "max(weighted_outputs(D_exact^2), response_floor^2))"
            ),
        }
    set_random_seed(model_seed)
    if initial_model_file is None:
        model = MLPEmulator(X.shape[1], Y.shape[1])
    else:
        initial_model_sha256 = hashlib.sha256(Path(initial_model_file).read_bytes()).hexdigest()
        initial = checkpoint_io.load_checkpoint(initial_model_file, device="cpu")
        validate_directional_metadata(initial["metadata"], metadata)
        for key in ("train_ids", "validation_ids"):
            if not np.array_equal(np.sort(initial[key]), np.sort(dataset[key])):
                raise ValueError(f"Initial checkpoint {key} differs from this split; refusing validation leakage")
        model = initial["model"]
        if model.input_size != X.shape[1] or model.output_size != Y.shape[1]:
            raise ValueError("Initial checkpoint input/output dimensions differ from ordinary data")
    training_dtype = torch.float64 if directional_enabled else next(model.parameters()).dtype
    model = model.to(dtype=training_dtype)
    train_loader, validation_loader = create_data_loaders(
        processed, batch_size, shuffle_seed, dtype=training_dtype,
    )
    model, history = train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        warmup_start_factor=warmup_start_factor,
        minimum_learning_rate=minimum_learning_rate,
        number_epochs=number_epochs,
        schedule_epochs=schedule_epochs,
        print_every=print_every,
        device=device,
        directional_train_pairs=directional_train_pairs,
        directional_validation_pairs=directional_validation_pairs,
        directional_weight=directional_weight,
        directional_batch_size=directional_batch_size,
        directional_seed=directional_seed,
        directional_response_floor=directional_response_floor,
    )
    training_config = {
        "batch_size": int(batch_size), "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "learning_rate_schedule": "linear_warmup_cosine_warmdown",
        "warmup_epochs": int(warmup_epochs),
        "warmup_start_factor": float(warmup_start_factor),
        "minimum_learning_rate": float(minimum_learning_rate),
        "number_epochs": int(number_epochs),
        "schedule_epochs": int(history["schedule_epochs"]),
        "loss": "weighted_log_sigma_mse" if not directional_enabled else "weighted_log_sigma_mse_plus_directional_response",
        "loss_definition": (
            "0.3*mean_samples_NC((log(sigma_prediction)-log(sigma_target))^2) + "
            "0.7*mean_samples_ccbar((log(sigma_prediction)-log(sigma_target))^2)"
        ) if Y.shape[1] == 197 else "mean_samples_outputs((log(sigma_prediction)-log(sigma_target))^2)",
        "dtype": str(training_dtype).removeprefix("torch."),
        "model_selection": "manual_final_epoch",
        "early_stopping": False,
        "hidden_sizes": list(model.hidden_sizes),
    }
    if directional_enabled:
        training_config["directional"] = directional_config
        training_config["total_loss_definition"] = "ordinary_weighted_log_sigma_mse + directional_weight * directional_response_loss"
    if initial_model_file is not None:
        training_config["initial_model_file"] = str(Path(initial_model_file).resolve())
        training_config["initial_model_sha256"] = initial_model_sha256
    checkpoint = checkpoint_io.save_checkpoint(
        model_file, model=model, metadata=metadata, q2_labels=q2_labels,
        sample_ids=sample_ids, train_ids=dataset["train_ids"],
        validation_ids=dataset["validation_ids"], history=history,
        split_seed=split_seed, shuffle_seed=shuffle_seed, model_seed=model_seed,
        training_config=training_config,
    )
    return {
        "model": model, "metadata": metadata, "q2_labels": q2_labels,
        "checkpoint": checkpoint, "device": next(model.parameters()).device,
        "input_transform": "log", "target_transform": "identity",
        "output_constraint": "softplus_positive",
        "history": history,
        "train_ids": np.asarray(dataset["train_ids"], dtype=np.int64),
        "validation_ids": np.asarray(dataset["validation_ids"], dtype=np.int64),
        "sample_ids": sample_ids, "training_config": training_config,
        "input_size": X.shape[1], "hidden_sizes": list(model.hidden_sizes),
        "output_size": Y.shape[1], "model_file": Path(model_file).resolve(),
    }


__all__ = ["set_random_seed", "train_model", "train_emulator"]
