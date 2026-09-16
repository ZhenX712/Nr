"""Data loading for the standalone log-N to raw-sigma emulator."""

from pathlib import Path
from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .r_grid import interpolate_amplitudes


def _read_table(path, sample_id, q2_label=None):
    path = Path(path)
    context = f"sample={sample_id:04d}, file={path}, Q2={q2_label or 'N/A'}"
    if not path.is_file():
        raise FileNotFoundError(f"Required data file does not exist ({context})")
    try:
        table = np.loadtxt(path, usecols=(0, 1), ndmin=2)
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"Could not read two-column data ({context}): {error}") from error
    if table.ndim != 2 or table.shape[0] == 0 or table.shape[1] != 2:
        raise ValueError(f"Expected non-empty two-column data ({context})")
    grid = np.asarray(table[:, 0], dtype=np.float64)
    values = np.asarray(table[:, 1], dtype=np.float64)
    if not np.isfinite(grid).all() or not np.isfinite(values).all():
        raise ValueError(f"Data contain NaN or Inf ({context})")
    if np.any(grid <= 0.0) or np.any(values <= 0.0):
        raise ValueError(f"Grid and values must be positive ({context})")
    if grid.size > 1 and np.any(np.diff(grid) <= 0.0):
        raise ValueError(f"Grid must be strictly increasing ({context})")
    return grid, values


def _check_grid(grid, reference, name, context):
    if grid.shape != reference.shape or not np.allclose(
        grid, reference, rtol=1.0e-12, atol=0.0
    ):
        raise ValueError(f"{name} grid does not match the reference ({context})")


def load_dataset(Nr_dir, sigma_dir, q2_labels, num_samples, *, r_grid=None):
    """Load existing sample/target pairs, optionally resampling only N(r).

    ``r_grid=None`` keeps the file grid. A supplied grid interpolates existing
    amplitudes in log(N)-log(r), without regenerating samples or sigma labels.
    """

    Nr_dir = Path(Nr_dir)
    q2_labels = [str(label) for label in q2_labels]
    if not q2_labels or len(q2_labels) != len(set(q2_labels)):
        raise ValueError("q2_labels must be non-empty and unique")
    if isinstance(sigma_dir, Mapping):
        missing = set(q2_labels) - set(sigma_dir)
        if missing:
            raise ValueError(f"Missing sigma directories for Q2 labels: {sorted(missing)}")
        sigma_directories = {label: Path(sigma_dir[label]) for label in q2_labels}
    else:
        sigma_directories = {label: Path(sigma_dir) for label in q2_labels}
    if not Nr_dir.is_dir() or any(not p.is_dir() for p in sigma_directories.values()):
        raise FileNotFoundError("Nr_dir and all sigma directories must exist")
    if isinstance(num_samples, bool) or not isinstance(num_samples, (int, np.integer)):
        raise TypeError("num_samples must be an integer")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    X, Y = [], []
    sample_ids = np.arange(num_samples, dtype=np.int64)
    target_r = r_grid
    r_grid = None
    x_grids = {label: None for label in q2_labels}
    for sample_id in sample_ids:
        nr_path = Nr_dir / f"sample_{sample_id:04d}.dat"
        current_r, nr_values = _read_table(nr_path, sample_id)
        if r_grid is None:
            r_grid = current_r.copy()
        else:
            _check_grid(current_r, r_grid, "r", nr_path)

        sigma_values = []
        for label in q2_labels:
            path = sigma_directories[label] / f"sample_{sample_id:04d}_sigma_Q2_{label}.dat"
            current_x, values = _read_table(path, sample_id, label)
            if x_grids[label] is None:
                x_grids[label] = current_x.copy()
            else:
                _check_grid(current_x, x_grids[label], "xB", path)
            sigma_values.append(values)
        X.append(nr_values)
        Y.append(np.concatenate(sigma_values))

    output_slices, start = {}, 0
    for label in q2_labels:
        stop = start + x_grids[label].size
        output_slices[label] = {"start": start, "stop": stop}
        start = stop
    X = np.asarray(X, dtype=np.float64)
    if target_r is not None:
        X = interpolate_amplitudes(r_grid, X, target_r)
        r_grid = np.asarray(target_r, dtype=np.float64).copy()
    metadata = {
        "r_grid": r_grid,
        "x_grids": x_grids,
        "q2_labels": q2_labels,
        "output_slices": output_slices,
    }
    return (
        X,
        np.asarray(Y, dtype=np.float64),
        sample_ids,
        metadata,
    )


def split_dataset(X, Y, sample_ids, split_seed=22):
    """Create a reproducible 90/10 training-validation split."""

    X, Y, sample_ids = np.asarray(X), np.asarray(Y), np.asarray(sample_ids)
    if X.ndim != 2 or Y.ndim != 2 or sample_ids.ndim != 1:
        raise ValueError("X and Y must be 2D and sample_ids must be 1D")
    if len(X) < 2 or len(X) != len(Y) or len(X) != len(sample_ids):
        raise ValueError("X, Y, and sample_ids must contain the same samples")
    order = np.random.default_rng(int(split_seed)).permutation(len(X))
    train_end = 9 * len(X) // 10
    train_rows, validation_rows = order[:train_end], order[train_end:]
    return {
        "X_train": X[train_rows],
        "Y_train": Y[train_rows],
        "train_ids": sample_ids[train_rows],
        "X_validation": X[validation_rows],
        "Y_validation": Y[validation_rows],
        "validation_ids": sample_ids[validation_rows],
    }


def preprocess_dataset(dataset):
    """Apply only ``log`` to N(r); leave sigma exactly in physical units."""

    processed = {}
    for split in ("train", "validation"):
        required = (f"X_{split}", f"Y_{split}", f"{split}_ids")
        missing = [key for key in required if key not in dataset]
        if missing:
            raise KeyError(f"dataset is missing: {', '.join(missing)}")
        X = np.asarray(dataset[f"X_{split}"], dtype=np.float64)
        Y = np.asarray(dataset[f"Y_{split}"], dtype=np.float64)
        ids = np.asarray(dataset[f"{split}_ids"])
        if X.ndim != 2 or Y.ndim != 2 or ids.ndim != 1:
            raise ValueError(f"{split} arrays have invalid dimensions")
        if len(X) == 0 or len(X) != len(Y) or len(X) != len(ids):
            raise ValueError(f"{split} arrays must contain equal nonzero samples")
        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError(f"{split} data contain NaN or Inf")
        if np.any(X <= 0.0) or np.any(Y <= 0.0):
            raise ValueError(f"{split} N(r) and sigma must be positive")
        processed[f"X_{split}"] = np.log(X)
        processed[f"Y_{split}"] = Y.copy()
        processed[f"{split}_ids"] = ids.copy()
    return processed


def create_data_loaders(processed, batch_size=32, shuffle_seed=22, *, dtype=torch.float32):
    """Build log-N/raw-sigma loaders; FP64 preserves small paired responses."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")

    def make_dataset(split):
        X = torch.as_tensor(processed[f"X_{split}"], dtype=dtype)
        Y = torch.as_tensor(processed[f"Y_{split}"], dtype=dtype)
        if X.ndim != 2 or Y.ndim != 2 or len(X) == 0 or len(X) != len(Y):
            raise ValueError(f"processed {split} split is incomplete")
        return TensorDataset(X, Y)

    generator = torch.Generator().manual_seed(int(shuffle_seed))
    train_loader = DataLoader(
        make_dataset("train"), batch_size=int(batch_size), shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        make_dataset("validation"), batch_size=int(batch_size), shuffle=False,
    )
    return train_loader, validation_loader


__all__ = [
    "load_dataset", "split_dataset", "preprocess_dataset", "create_data_loaders"
]
