"""Evaluation and prediction in raw physical sigma units."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import load_dataset
from .r_grid import interpolate_amplitudes


def _bundle(bundle):
    required = ("model", "metadata", "q2_labels")
    if not isinstance(bundle, dict) or any(bundle.get(key) is None for key in required):
        raise ValueError("bundle is missing model, metadata, or q2_labels")
    if bundle.get("input_transform") != "log" or bundle.get("target_transform") != "identity":
        raise ValueError("Expected a log-input/identity-target emulator bundle")
    if bundle.get("output_constraint") != "softplus_positive":
        raise ValueError("Expected a positive-Softplus emulator output bundle")
    return bundle["model"], bundle["metadata"], [str(x) for x in bundle["q2_labels"]]


def _device(model):
    return next(model.parameters()).device


def _loader(X, Y, batch_size, *, dtype=torch.float32):
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or len(X) == 0 or len(X) != len(Y):
        raise ValueError("Evaluation X and Y must be non-empty 2D arrays")
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Evaluation data contain NaN or Inf")
    if np.any(X <= 0.0) or np.any(Y <= 0.0):
        raise ValueError("Evaluation N(r) and sigma must be positive")
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    data = TensorDataset(
        torch.as_tensor(np.log(X), dtype=dtype),
        torch.as_tensor(Y, dtype=dtype),
    )
    return DataLoader(data, batch_size=int(batch_size), shuffle=False)


def evaluate_model(bundle, evaluation_loader, evaluation_name="Evaluation"):
    """Evaluate raw-sigma MSE and physical relative errors."""

    model, _, _ = _bundle(bundle)
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for X_batch, Y_batch in evaluation_loader:
            predictions.append(model(X_batch.to(
                device=_device(model), dtype=next(model.parameters()).dtype
            )).cpu().numpy())
            targets.append(Y_batch.cpu().numpy())
    if not predictions:
        raise ValueError("evaluation_loader contains no samples")
    prediction, target = np.concatenate(predictions), np.concatenate(targets)
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise RuntimeError("Invalid model prediction")
    if np.any(prediction <= 0.0):
        raise RuntimeError("The positive-output model returned non-positive sigma")
    if not np.isfinite(target).all() or np.any(target <= 0.0):
        raise RuntimeError("Raw-sigma targets must be finite and positive")
    error = prediction - target
    absolute_error = np.abs(error)
    relative_error = absolute_error / target
    mse = float(np.mean(error**2))
    results = {
        "Y_prediction": prediction, "Y_target": target,
        "raw_sigma_prediction": prediction, "raw_sigma_target": target,
        "absolute_error": absolute_error, "relative_error": relative_error,
        "signed_relative_error": error / target,
        "relative_error_by_output": np.mean(relative_error, axis=0),
        "mse": mse, "raw_sigma_point_mse": mse, "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(absolute_error)),
        "mean_relative_error": float(np.mean(relative_error)),
        "median_relative_error": float(np.median(relative_error)),
        "maximum_relative_error": float(np.max(relative_error)),
        "mean_signed_relative_error": float(np.mean(error / target)),
        "nonpositive_prediction_fraction": float(np.mean(prediction <= 0.0)),
    }
    print(f"\n{evaluation_name}: raw-sigma MSE={mse:.6e}, RMSE={results['rmse']:.6e}")
    print(f"Mean relative error: {100 * results['mean_relative_error']:.4f}%")
    print(f"Non-positive predictions: {100 * results['nonpositive_prediction_fraction']:.4f}%")
    return results


def evaluate_validation(bundle, Nr_dir, sigma_dir, batch_size=256):
    """Reload the validation IDs recorded in the checkpoint and evaluate them."""

    _, saved_metadata, q2_labels = _bundle(bundle)
    sample_ids = np.asarray(bundle["sample_ids"], dtype=np.int64)
    validation_ids = np.asarray(bundle["validation_ids"], dtype=np.int64)
    X, Y, loaded_ids, metadata = load_dataset(
        Nr_dir, sigma_dir, q2_labels, int(sample_ids.max()) + 1,
        r_grid=saved_metadata["r_grid"],
    )
    rows = {int(sample_id): row for row, sample_id in enumerate(loaded_ids)}
    if any(int(sample_id) not in rows for sample_id in validation_ids):
        raise ValueError("Saved validation IDs are unavailable")
    indices = [rows[int(sample_id)] for sample_id in validation_ids]
    if not np.allclose(metadata["r_grid"], saved_metadata["r_grid"], rtol=1e-12, atol=0):
        raise ValueError("Current r grid differs from checkpoint")
    for label in q2_labels:
        if not np.allclose(
            metadata["x_grids"][label], saved_metadata["x_grids"][label],
            rtol=1e-12, atol=0,
        ):
            raise ValueError(f"Current xB grid for Q2={label} differs from checkpoint")
    loader = _loader(X[indices], Y[indices], batch_size,
                     dtype=next(bundle["model"].parameters()).dtype)
    results = evaluate_model(bundle, loader, "Validation")
    results.update({"evaluation_scope": "validation", "evaluation_ids": validation_ids})
    return results


def _prepare_N(bundle, N_values, r_grid):
    _, metadata, _ = _bundle(bundle)
    values = np.asarray(N_values, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or len(values) == 0 or np.any(values <= 0.0) or not np.isfinite(values).all():
        raise ValueError("N_values must be finite, positive, and one- or two-dimensional")
    target_r = np.asarray(metadata["r_grid"], dtype=np.float64)
    if r_grid is None:
        if values.shape[1] != len(target_r):
            raise ValueError("N_values length differs from checkpoint r grid")
        return values, target_r
    source_r = np.asarray(r_grid, dtype=np.float64)
    if (
        source_r.ndim != 1
        or len(source_r) != values.shape[1]
        or not np.isfinite(source_r).all()
        or np.any(source_r <= 0.0)
        or np.any(np.diff(source_r) <= 0.0)
    ):
        raise ValueError("r_grid must be increasing and match N_values")
    if source_r.shape == target_r.shape and np.allclose(source_r, target_r, rtol=1e-12, atol=0):
        return values, target_r
    interpolated = interpolate_amplitudes(source_r, values, target_r)
    return interpolated, target_r


def predict_sigma(bundle, N_values, r_grid=None, batch_size=256):
    """Return the network output directly as physical sigma."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model, metadata, q2_labels = _bundle(bundle)
    N_values, target_r = _prepare_N(bundle, N_values, r_grid)
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(N_values), int(batch_size)):
            X = torch.as_tensor(
                np.log(N_values[start:start + int(batch_size)]),
                dtype=next(model.parameters()).dtype, device=_device(model),
            )
            outputs.append(model(X).cpu().numpy())
    sigma = np.concatenate(outputs)
    if not np.isfinite(sigma).all() or np.any(sigma <= 0.0):
        raise RuntimeError("Model predictions must be finite and strictly positive")
    by_q2 = {}
    for label in q2_labels:
        section = metadata["output_slices"][label]
        by_q2[label] = {
            "xB": np.asarray(metadata["x_grids"][label]),
            "sigma": sigma[:, int(section["start"]):int(section["stop"])],
        }
    return {"r_grid": target_r, "N_values": N_values, "sigma_full": sigma, "sigma_by_q2": by_q2}


def predict_sigma_from_file(bundle, Nr_file, batch_size=256):
    table = np.loadtxt(Path(Nr_file), usecols=(0, 1), ndmin=2)
    result = predict_sigma(bundle, table[:, 1], table[:, 0], batch_size)
    return {
        "Nr_file": str(Nr_file), "r_grid": result["r_grid"],
        "N_values": result["N_values"][0], "sigma_full": result["sigma_full"][0],
        "sigma_by_q2": {
            label: {"xB": values["xB"], "sigma": values["sigma"][0]}
            for label, values in result["sigma_by_q2"].items()
        },
    }


__all__ = ["evaluate_model", "evaluate_validation", "predict_sigma", "predict_sigma_from_file"]
