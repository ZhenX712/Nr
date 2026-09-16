"""The 500-point emulator grid and resampling of existing dipole curves."""

import numpy as np


def make_emulator_r_grid():
    """Return 500 uniformly log-spaced input points from 1e-5 to 100.

    Checkpoints retain their own training grid. Changing this function affects
    future input preparation, not an already trained emulator or the BK grid.
    """

    return np.logspace(-5, 2, 500)


def _positive_grid(values, name):
    grid = np.asarray(values, dtype=np.float64)
    if (
        grid.ndim != 1 or grid.size < 2
        or not np.isfinite(grid).all() or np.any(grid <= 0.0)
        or np.any(np.diff(grid) <= 0.0)
    ):
        raise ValueError(f"{name} must be finite, positive, and strictly increasing")
    return grid


def interpolate_amplitudes(source_r, N_values, target_r):
    """Interpolate existing N along its last axis, linearly in log(N)-log(r).

    Preserve sample ordering and positivity. Extrapolation is forbidden;
    endpoint roundoff of at most 1e-12 relative is tolerated.
    """

    source_r = _positive_grid(source_r, "source_r")
    target_r = _positive_grid(target_r, "target_r")
    values = np.asarray(N_values, dtype=np.float64)
    if (
        values.ndim not in (1, 2) or values.size == 0
        or values.shape[-1] != source_r.size
        or not np.isfinite(values).all() or np.any(values <= 0.0)
    ):
        raise ValueError("N_values must be finite, positive, and match source_r")
    if (
        target_r[0] < source_r[0] * (1.0 - 1.0e-12)
        or target_r[-1] > source_r[-1] * (1.0 + 1.0e-12)
    ):
        raise ValueError("source_r does not cover target_r; extrapolation is forbidden")
    if source_r.shape == target_r.shape and np.allclose(
        source_r, target_r, rtol=1.0e-12, atol=0.0
    ):
        return values.copy()
    log_target = np.log(np.clip(target_r, source_r[0], source_r[-1]))
    log_source = np.log(source_r)
    result = np.stack([
        np.exp(np.interp(log_target, log_source, np.log(row)))
        for row in np.atleast_2d(values)
    ])
    return result[0] if values.ndim == 1 else result


__all__ = ["make_emulator_r_grid", "interpolate_amplitudes"]
