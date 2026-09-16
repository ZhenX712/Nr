"""Strict v5 checkpoints: log-N input and identity/raw-sigma target."""

from pathlib import Path

import numpy as np
import torch

from .model import MLPEmulator


CHECKPOINT_FORMAT_VERSION = 5
INPUT_TRANSFORM = "log"
TARGET_TRANSFORM = "identity"
OUTPUT_CONSTRAINT = "softplus_positive"

_KEYS = {
    "format_version", "input_transform", "target_transform", "output_constraint",
    "model_state",
    "input_size", "hidden_sizes", "output_size", "r_grid", "x_grids",
    "q2_labels", "output_slices", "sample_ids", "train_ids",
    "validation_ids", "split_seed", "shuffle_seed", "model_seed", "history",
    "training_config",
}


def _device(device):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _weights_only_numpy_globals():
    try:
        from numpy._core.multiarray import scalar as numpy_scalar
    except ImportError:
        from numpy.core.multiarray import scalar as numpy_scalar

    dtype_classes = {
        type(np.dtype(dtype))
        for dtype in (np.bool_, np.int32, np.int64, np.float32, np.float64)
    }
    return [numpy_scalar, np.dtype, *dtype_classes]


def _safe_checkpoint_value(value, path):
    if isinstance(value, np.generic):
        return _safe_checkpoint_value(value.item(), path)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return _safe_checkpoint_value(value.tolist(), path)
    if isinstance(value, dict):
        return {
            _safe_checkpoint_value(key, f"{path}.key"): _safe_checkpoint_value(
                item, f"{path}.{key}"
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _safe_checkpoint_value(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(
        f"Unsupported checkpoint value at {path}: {type(value).__name__}"
    )


def _metadata(metadata, q2_labels, input_size, output_size):
    r_grid = np.asarray(metadata["r_grid"], dtype=np.float64)
    if (
        r_grid.shape != (input_size,)
        or not np.isfinite(r_grid).all()
        or np.any(r_grid <= 0.0)
        or np.any(np.diff(r_grid) <= 0.0)
    ):
        raise ValueError("metadata r_grid does not match model input_size")
    x_grids, output_slices = {}, {}
    expected_start = 0
    for label in q2_labels:
        grid = np.asarray(metadata["x_grids"][label], dtype=np.float64)
        section = metadata["output_slices"][label]
        start, stop = int(section["start"]), int(section["stop"])
        if (
            grid.ndim != 1
            or not np.isfinite(grid).all()
            or np.any(grid <= 0.0)
            or np.any(np.diff(grid) <= 0.0)
        ):
            raise ValueError(f"Invalid xB grid for Q2={label}")
        if start != expected_start or stop - start != len(grid):
            raise ValueError(f"Invalid output slice for Q2={label}")
        x_grids[label] = torch.as_tensor(grid, dtype=torch.float64)
        output_slices[label] = {"start": start, "stop": stop}
        expected_start = stop
    if expected_start != output_size:
        raise ValueError("Output slices do not cover model output_size")
    return torch.as_tensor(r_grid, dtype=torch.float64), x_grids, output_slices


def save_checkpoint(
    model_file, *, model, metadata, q2_labels, sample_ids, train_ids,
    validation_ids, history, split_seed, shuffle_seed, model_seed,
    training_config=None,
):
    """Save a self-describing version-5 checkpoint with no scalers."""

    model_file = Path(model_file)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    q2_labels = [str(label) for label in q2_labels]
    if not q2_labels or len(q2_labels) != len(set(q2_labels)):
        raise ValueError("q2_labels must be non-empty and unique")
    arrays = [np.asarray(values, dtype=np.int64) for values in (
        sample_ids, train_ids, validation_ids
    )]
    if any(values.ndim != 1 or len(values) == 0 for values in arrays):
        raise ValueError("sample, training, and validation IDs must be non-empty 1D")
    sample_ids, train_ids, validation_ids = arrays
    r_grid, x_grids, output_slices = _metadata(
        metadata, q2_labels, model.input_size, model.output_size
    )
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "input_transform": INPUT_TRANSFORM,
        "target_transform": TARGET_TRANSFORM,
        "output_constraint": OUTPUT_CONSTRAINT,
        "model_state": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
        "input_size": int(model.input_size),
        "hidden_sizes": [int(size) for size in model.hidden_sizes],
        "output_size": int(model.output_size),
        "r_grid": r_grid,
        "x_grids": x_grids,
        "q2_labels": q2_labels,
        "output_slices": output_slices,
        "sample_ids": [int(value) for value in sample_ids],
        "train_ids": [int(value) for value in train_ids],
        "validation_ids": [int(value) for value in validation_ids],
        "split_seed": int(split_seed),
        "shuffle_seed": int(shuffle_seed),
        "model_seed": int(model_seed),
        "history": _safe_checkpoint_value(dict(history), "history"),
        "training_config": _safe_checkpoint_value(
            dict(training_config or {}), "training_config"
        ),
    }
    if set(checkpoint) != _KEYS:
        raise RuntimeError("Internal checkpoint schema mismatch")
    torch.save(checkpoint, model_file)
    print(f"Checkpoint saved to: {model_file.resolve()}")
    return checkpoint


def load_checkpoint(model_file, device=None):
    """Load only the v5 log-N/raw-sigma checkpoint format."""

    model_file = Path(model_file)
    if not model_file.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {model_file}")
    device = _device(device)
    with torch.serialization.safe_globals(_weights_only_numpy_globals()):
        checkpoint = torch.load(model_file, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary")
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "This loader accepts only format version 5; retrain the emulator "
            "after defining the hidden layers in src/model.py"
        )
    if set(checkpoint) != _KEYS:
        missing, extra = sorted(_KEYS - set(checkpoint)), sorted(set(checkpoint) - _KEYS)
        raise ValueError(f"Invalid v5 checkpoint schema: missing={missing}, extra={extra}")
    if checkpoint["input_transform"] != INPUT_TRANSFORM:
        raise ValueError("Checkpoint input transform is not log")
    if checkpoint["target_transform"] != TARGET_TRANSFORM:
        raise ValueError("Checkpoint target transform is not identity")
    if checkpoint["output_constraint"] != OUTPUT_CONSTRAINT:
        raise ValueError("Checkpoint does not use the positive Softplus output")

    input_size = int(checkpoint["input_size"])
    output_size = int(checkpoint["output_size"])
    hidden_sizes = tuple(int(size) for size in checkpoint["hidden_sizes"])
    if not hidden_sizes or min(input_size, output_size, *hidden_sizes) <= 0:
        raise ValueError("Checkpoint model dimensions must be positive")
    model = MLPEmulator(input_size, output_size)
    if hidden_sizes != model.hidden_sizes:
        raise ValueError(
            "Checkpoint hidden_sizes do not match the layer definitions in "
            "src/model.py"
        )
    if set(model.state_dict()) != set(checkpoint["model_state"]):
        raise ValueError("Checkpoint model_state does not match MLPEmulator")
    parameter_dtypes = {value.dtype for value in checkpoint["model_state"].values()}
    if len(parameter_dtypes) != 1 or not parameter_dtypes.issubset({torch.float32, torch.float64}):
        raise ValueError("Checkpoint model weights must share float32 or float64 dtype")
    # load_state_dict copies into the destination dtype; select it before loading.
    model = model.to(dtype=next(iter(parameter_dtypes)))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device).eval()
    q2_labels = [str(label) for label in checkpoint["q2_labels"]]
    metadata = {
        "r_grid": _numpy(checkpoint["r_grid"]),
        "x_grids": {str(label): _numpy(grid) for label, grid in checkpoint["x_grids"].items()},
        "q2_labels": q2_labels,
        "output_slices": {
            str(label): {"start": int(item["start"]), "stop": int(item["stop"])}
            for label, item in checkpoint["output_slices"].items()
        },
    }
    _metadata(metadata, q2_labels, input_size, output_size)
    bundle = {
        "model": model,
        "metadata": metadata,
        "q2_labels": q2_labels,
        "checkpoint": checkpoint,
        "device": device,
        "input_transform": INPUT_TRANSFORM,
        "target_transform": TARGET_TRANSFORM,
        "output_constraint": OUTPUT_CONSTRAINT,
        "history": checkpoint["history"],
        "train_ids": np.asarray(checkpoint["train_ids"], dtype=np.int64),
        "validation_ids": np.asarray(checkpoint["validation_ids"], dtype=np.int64),
        "sample_ids": np.asarray(checkpoint["sample_ids"], dtype=np.int64),
        "training_config": dict(checkpoint["training_config"]),
        "input_size": input_size,
        "hidden_sizes": list(hidden_sizes),
        "output_size": output_size,
        "model_file": model_file.resolve(),
    }
    print(f"Checkpoint loaded from: {model_file.resolve()}")
    print(f"Device: {device}")
    return bundle


__all__ = [
    "CHECKPOINT_FORMAT_VERSION", "INPUT_TRANSFORM", "TARGET_TRANSFORM",
    "OUTPUT_CONSTRAINT",
    "save_checkpoint", "load_checkpoint",
]
