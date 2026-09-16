"""Exact ciBK + LODIS validation for recovered initial amplitudes."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from .ciBK_numerical_solution import ciBKSolver, make_default_config
from .run_exact_lodis import build_N_interpolator, exact_lodis


_CACHE_SCHEMA = 4


def _positive_vector(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.isfinite(array).all() or np.any(array <= 0.0):
        raise ValueError(f"{name} must be finite and positive")
    return array


def _label_q2(label):
    try:
        q2 = float(str(label).removesuffix("_ccbar").replace("p", "."))
    except ValueError as error:
        raise ValueError(f"Cannot parse a Q2 value from label {label!r}") from error
    if not math.isfinite(q2) or q2 <= 0.0:
        raise ValueError(f"Q2 parsed from label {label!r} must be positive")
    return q2


def _integer_at_least(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _prediction_metrics(prediction, target, output_slices):
    relative = (prediction - target) / target
    group_losses = [
        float(np.mean(np.square(relative[item["start"] : item["stop"]])))
        for item in output_slices.values()
    ]
    group_equal_mse = float(np.mean(group_losses))
    return {
        "mean_absolute_relative_error": float(np.mean(np.abs(relative))),
        "relative_rmse": float(np.sqrt(np.mean(np.square(relative)))),
        "relative_bias": float(np.mean(relative)),
        "maximum_absolute_relative_error": float(np.max(np.abs(relative))),
        "group_equal_relative_mse": group_equal_mse,
        "group_equal_relative_rmse": float(math.sqrt(group_equal_mse)),
    }


def _per_label_metrics(prediction, target, output_slices):
    result = {}
    for label, item in output_slices.items():
        start, stop = item["start"], item["stop"]
        relative = (prediction[start:stop] - target[start:stop]) / target[start:stop]
        result[label] = {
            "number_points": int(stop - start),
            "mean_absolute_relative_error": float(np.mean(np.abs(relative))),
            "relative_rmse": float(np.sqrt(np.mean(np.square(relative)))),
            "relative_bias": float(np.mean(relative)),
            "maximum_absolute_relative_error": float(np.max(np.abs(relative))),
            "relative_mse": float(np.mean(np.square(relative))),
        }
    return result


def _channel_metrics(prediction, target, output_slices):
    """Return the historical aggregate NC/ccbar exact-vs-target metrics."""

    result = {}
    for channel, wants_label in (
        ("NC", lambda label: not label.endswith("_ccbar")),
        ("ccbar", lambda label: label.endswith("_ccbar")),
    ):
        selected = [
            np.arange(item["start"], item["stop"], dtype=np.int64)
            for label, item in output_slices.items()
            if wants_label(label)
        ]
        indices = (
            np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)
        )
        if indices.size == 0:
            continue
        relative = (prediction[indices] - target[indices]) / target[indices]
        result[channel] = {
            "number_points": int(indices.size),
            "mean_absolute_relative_error": float(np.mean(np.abs(relative))),
            "relative_rmse": float(np.sqrt(np.mean(np.square(relative)))),
            "relative_bias": float(np.mean(relative)),
            "maximum_absolute_relative_error": float(np.max(np.abs(relative))),
            "relative_mse": float(np.mean(np.square(relative))),
        }
    return result


def _relative_closure(emulator, exact, target, output_slices):
    """Build an additive exact/emulator decomposition with one denominator."""

    fit = (emulator - target) / target
    correction = (exact - emulator) / target
    physical = (exact - target) / target
    scale = np.empty_like(target)
    number_groups = len(output_slices)
    for item in output_slices.values():
        start, stop = item["start"], item["stop"]
        scale[start:stop] = 1.0 / math.sqrt(number_groups * (stop - start))
    fit_w = scale * fit
    correction_w = scale * correction
    physical_w = scale * physical
    physical_norm = float(np.linalg.norm(physical_w))
    correction_norm = float(np.linalg.norm(correction_w))
    norm_floor = 100.0 * np.finfo(float).eps
    correction_cosine = (
        float(np.dot(physical_w, correction_w) / (physical_norm * correction_norm))
        if physical_norm > norm_floor and correction_norm > norm_floor
        else None
    )
    return {
        "emulator_minus_target_over_target": fit,
        "exact_minus_emulator_over_target": correction,
        "exact_minus_target_over_target": physical,
        "whitened_emulator_minus_target": fit_w,
        "whitened_exact_minus_emulator": correction_w,
        "whitened_exact_minus_target": physical_w,
        "summary": {
            "closure_maximum_absolute_error": float(
                np.max(np.abs(physical - fit - correction))
            ),
            "emulator_minus_target_norm": float(np.linalg.norm(fit_w)),
            "exact_minus_emulator_norm": correction_norm,
            "exact_minus_target_norm": physical_norm,
            "exact_residual_vs_correction_cosine": correction_cosine,
            "energy_identity_error": float(
                abs(
                    np.dot(physical_w, physical_w)
                    - np.dot(fit_w, fit_w)
                    - np.dot(correction_w, correction_w)
                    - 2.0 * np.dot(fit_w, correction_w)
                )
            ),
        },
    }


def _print_metrics(name, metrics):
    print(
        f"{name}: mean |error|="
        f"{100.0 * metrics['mean_absolute_relative_error']:.4f}% | "
        f"rel-RMSE={100.0 * metrics['relative_rmse']:.4f}% | "
        f"bias={100.0 * metrics['relative_bias']:+.4f}% | "
        f"maximum={100.0 * metrics['maximum_absolute_relative_error']:.4f}% | "
        f"group-MSE={metrics['group_equal_relative_mse']:.6e}"
    )


def _source_digest(filename):
    path = Path(__file__).with_name(filename)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _jsonable_config(config):
    result = {}
    for key, value in sorted(config.items()):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, Path):
            value = str(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            result[key] = value
        else:
            result[key] = str(value)
    return result


def _update_array_hash(hasher, array):
    array = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
    hasher.update(str(array.shape).encode("ascii"))
    hasher.update(array.tobytes())


def _write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def _validate_evolved_file(path, config):
    data = np.loadtxt(path, comments="#", ndmin=2)
    nr = int(config["NR"])
    ny = int(config["NY"])
    if data.shape != (nr * ny, 4) or not np.isfinite(data).all():
        raise ValueError(f"Invalid evolved table shape/content: {path}")

    blocks = data.reshape(ny, nr, 4)
    expected_y = np.linspace(config["Y_MIN"], config["Y_MAX"], ny)
    expected_r = np.exp(
        np.linspace(math.log(config["R_MIN"]), math.log(config["R_MAX"]), nr)
    )
    expected_x = config["x0"] * np.exp(-expected_y)
    if (
        not np.allclose(blocks[:, :, 0], expected_y[:, None], rtol=1e-10, atol=1e-12)
        or not np.allclose(blocks[:, :, 1], expected_x[:, None], rtol=1e-10, atol=0.0)
        or not np.allclose(blocks[:, :, 2], expected_r[None, :], rtol=1e-10, atol=0.0)
        or np.any(blocks[:, :, 3] < -1e-12)
        or np.any(blocks[:, :, 3] > 1.0 + 1e-12)
    ):
        raise ValueError(f"Evolved table grid or amplitude is inconsistent: {path}")
    return data


def _kinematic_preflight(labels, x_grids, s, evolved_x_min, evolved_x_max):
    for label in labels:
        q2 = _label_q2(label)
        contribution = "charm" if label.endswith("_ccbar") else "total"
        x_values = x_grids[label]
        y = q2 / (s * x_values)
        if np.any(y > 1.0 + 1e-12):
            raise ValueError(f"Unphysical y > 1 for Q2 label {label}")
        masses = (1.4,) if contribution == "charm" else (0.14, 1.4)
        for mass in masses:
            shifted = x_values * (1.0 + 4.0 * mass**2 / q2)
            tolerance = 1e-12
            if (
                shifted.min() < evolved_x_min * (1.0 - tolerance)
                or shifted.max() > evolved_x_max * (1.0 + tolerance)
            ):
                raise ValueError(
                    f"Flavor-shifted x for {label} lies outside the ciBK domain"
                )


def run_exact_forward_validation(
    *,
    r_grid,
    N_values,
    q2_labels,
    x_grids,
    sigma_target,
    sigma_emulator=None,
    work_dir="exact_forward_validation",
    run_name="inverse",
    device=None,
    s=101124.0,
    nr=500,
    nz=80,
    solver_overrides=None,
    reuse_evolution=True,
):
    """Validate one ``N(r, x0)`` with exact ciBK evolution and LODIS."""

    r_grid = _positive_vector(r_grid, "r_grid")
    N_values = _positive_vector(N_values, "N_values")
    if r_grid.shape != N_values.shape:
        raise ValueError("r_grid and N_values must have the same shape")
    if np.any(np.diff(r_grid) <= 0.0):
        raise ValueError("r_grid must be strictly increasing")
    if np.any(N_values > 1.0):
        raise ValueError("N_values must satisfy 0 < N <= 1")

    labels = tuple(str(label) for label in q2_labels)
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("q2_labels must be non-empty and unique")
    if not isinstance(x_grids, dict) or set(x_grids) != set(labels):
        raise ValueError("x_grids must contain exactly all q2_labels")

    checked_x_grids = {}
    output_slices = {}
    start = 0
    for label in labels:
        current_x = _positive_vector(x_grids[label], f"x_grids[{label!r}]")
        if np.any(np.diff(current_x) <= 0.0):
            raise ValueError(f"x grid for {label} must be strictly increasing")
        checked_x_grids[label] = current_x
        stop = start + current_x.size
        output_slices[label] = {"start": start, "stop": stop}
        start = stop

    sigma_target = _positive_vector(sigma_target, "sigma_target")
    if sigma_target.shape != (start,):
        raise ValueError(
            f"sigma_target must contain {start} values, got {sigma_target.size}"
        )
    if sigma_emulator is not None:
        sigma_emulator = _positive_vector(sigma_emulator, "sigma_emulator")
        if sigma_emulator.shape != sigma_target.shape:
            raise ValueError("sigma_emulator must match sigma_target")

    s = float(s)
    nr = _integer_at_least(nr, "nr", 2)
    nz = _integer_at_least(nz, "nz", 2)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError("s must be finite and positive")
    if not isinstance(reuse_evolution, (bool, np.bool_)):
        raise TypeError("reuse_evolution must be boolean")
    if not isinstance(run_name, str) or re.fullmatch(
        r"[A-Za-z0-9_.-]+", run_name
    ) is None:
        raise ValueError(
            "run_name may contain only letters, numbers, dot, underscore, and hyphen"
        )

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    overrides = dict(solver_overrides or {})
    default_config = make_default_config()
    unknown = set(overrides).difference(default_config)
    if unknown:
        raise ValueError(
            "Unknown ciBK solver_overrides: " + ", ".join(sorted(unknown))
        )
    forbidden = {"device", "output_file", "ic_type", "input_file"}
    overlap = forbidden.intersection(overrides)
    if overlap:
        raise ValueError(
            "solver_overrides must not set: " + ", ".join(sorted(overlap))
        )

    resolved_device = str(
        torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    )
    config_identity = make_default_config(**overrides)
    config_identity.update({"ic_type": "tabular", "device": resolved_device})
    config_identity.pop("input_file", None)
    config_identity.pop("output_file", None)
    for key in ("NR", "NY", "N_TH", "N_XI"):
        config_identity[key] = _integer_at_least(config_identity[key], key, 2)
    if not (
        math.isfinite(float(config_identity["x0"]))
        and float(config_identity["x0"]) > 0.0
        and math.isfinite(float(config_identity["Y_MIN"]))
        and math.isfinite(float(config_identity["Y_MAX"]))
        and float(config_identity["Y_MAX"]) > float(config_identity["Y_MIN"])
        and math.isfinite(float(config_identity["R_MIN"]))
        and math.isfinite(float(config_identity["R_MAX"]))
        and 0.0 < float(config_identity["R_MIN"]) < float(config_identity["R_MAX"])
    ):
        raise ValueError("Invalid ciBK grid/domain configuration")
    if not math.isclose(
        float(config_identity["Y_MIN"]), 0.0, rel_tol=0.0, abs_tol=1e-14
    ):
        raise ValueError(
            "ciBK tabular evolution requires Y_MIN=0 because N_values are "
            "the x0 initial condition"
        )
    solver_r_min = float(config_identity["R_MIN"])
    solver_r_max = float(config_identity["R_MAX"])
    lower_missing = r_grid[0] > solver_r_min and not np.isclose(
        r_grid[0], solver_r_min, rtol=1e-6, atol=0.0
    )
    upper_missing = r_grid[-1] < solver_r_max and not np.isclose(
        r_grid[-1], solver_r_max, rtol=1e-6, atol=0.0
    )
    if lower_missing or upper_missing:
        raise ValueError(
            "r_grid must cover the complete ciBK solver interval "
            "[R_MIN, R_MAX]"
        )

    evolution_hasher = hashlib.sha256()
    evolution_hasher.update(f"schema={_CACHE_SCHEMA}".encode("ascii"))
    evolution_hasher.update(_source_digest("ciBK_numerical_solution.py").encode())
    evolution_hasher.update(
        json.dumps(
            _jsonable_config(config_identity), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )
    _update_array_hash(evolution_hasher, r_grid)
    _update_array_hash(evolution_hasher, N_values)
    evolution_fingerprint = evolution_hasher.hexdigest()
    evolution_stem = f"{run_name}_{evolution_fingerprint[:12]}"
    initial_file = work_dir / f"{evolution_stem}_initial.dat"
    evolved_file = work_dir / f"{evolution_stem}_evolved.dat"
    evolution_manifest_file = work_dir / f"{evolution_stem}_evolution.json"

    validation_hasher = hashlib.sha256()
    validation_hasher.update(f"schema={_CACHE_SCHEMA}".encode("ascii"))
    validation_hasher.update(evolution_fingerprint.encode("ascii"))
    validation_hasher.update(_source_digest("run_exact_lodis.py").encode())
    validation_hasher.update(json.dumps(labels).encode("utf-8"))
    for label in labels:
        _update_array_hash(validation_hasher, checked_x_grids[label])
    _update_array_hash(validation_hasher, sigma_target)
    if sigma_emulator is not None:
        _update_array_hash(validation_hasher, sigma_emulator)
    validation_hasher.update(f"s={s:.17g};nr={nr};nz={nz}".encode("ascii"))
    validation_fingerprint = validation_hasher.hexdigest()
    report_stem = (
        f"{run_name}_{evolution_fingerprint[:12]}_"
        f"{validation_fingerprint[:12]}"
    )
    point_file = work_dir / f"{report_stem}_points.csv"
    array_file = work_dir / f"{report_stem}_arrays.npz"
    summary_file = work_dir / f"{report_stem}_summary.json"

    can_reuse = False
    evolved_data = None
    if reuse_evolution and evolved_file.is_file() and evolution_manifest_file.is_file():
        try:
            manifest = json.loads(evolution_manifest_file.read_text(encoding="utf-8"))
            can_reuse = (
                manifest.get("evolution_fingerprint") == evolution_fingerprint
                and manifest.get("evolved_sha256") == _file_digest(evolved_file)
            )
            if can_reuse:
                evolved_data = _validate_evolved_file(evolved_file, config_identity)
        except (OSError, ValueError, json.JSONDecodeError):
            can_reuse = False
            evolved_data = None

    if can_reuse:
        print(f"Reusing exact ciBK evolution: {evolved_file.resolve()}")
    else:
        np.savetxt(
            initial_file,
            np.column_stack((r_grid, N_values)),
            fmt="%.15e",
            header="r[GeV^-1] N(r,x0)",
        )
        config = make_default_config(
            **overrides,
            ic_type="tabular",
            input_file=str(initial_file),
            output_file=str(evolved_file),
            device=resolved_device,
        )
        solver = ciBKSolver(config)
        solver.evolve()
        evolved_data = _validate_evolved_file(evolved_file, config_identity)
        _write_json(
            evolution_manifest_file,
            {
                "cache_schema": _CACHE_SCHEMA,
                "evolution_fingerprint": evolution_fingerprint,
                "evolved_sha256": _file_digest(evolved_file),
                "ciBK_source_sha256": _source_digest("ciBK_numerical_solution.py"),
                "ciBK_config": _jsonable_config(config_identity),
                "files": {
                    "initial": str(initial_file.resolve()),
                    "evolved": str(evolved_file.resolve()),
                },
            },
        )

    evolved_r, evolved_x, N_function = build_N_interpolator(evolved_data)
    _kinematic_preflight(
        labels,
        checked_x_grids,
        s,
        float(np.min(evolved_x)),
        float(np.max(evolved_x)),
    )

    exact_by_label = {}
    exact_parts = []
    for label in labels:
        q2 = _label_q2(label)
        contribution = "charm" if label.endswith("_ccbar") else "total"
        values = np.asarray(
            [
                exact_lodis(
                    float(x_b),
                    q2,
                    s,
                    evolved_r,
                    N_function,
                    nr,
                    nz,
                    contribution=contribution,
                )
                for x_b in checked_x_grids[label]
            ],
            dtype=np.float64,
        )
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise FloatingPointError(f"Invalid exact LODIS result for {label}")
        exact_by_label[label] = {
            "Q2": q2,
            "contribution": contribution,
            "xB": checked_x_grids[label].copy(),
            "sigma": values,
        }
        exact_parts.append(values)
    sigma_exact = np.concatenate(exact_parts)

    metrics = {
        "exact_vs_target": _prediction_metrics(
            sigma_exact, sigma_target, output_slices
        )
    }
    group_metrics = _channel_metrics(sigma_exact, sigma_target, output_slices)
    per_label_metrics = {
        "exact_vs_target": _per_label_metrics(
            sigma_exact, sigma_target, output_slices
        )
    }
    relative_closure = None
    if sigma_emulator is not None:
        metrics.update(
            {
                "emulator_vs_target": _prediction_metrics(
                    sigma_emulator, sigma_target, output_slices
                ),
                "emulator_vs_exact": _prediction_metrics(
                    sigma_emulator, sigma_exact, output_slices
                ),
                "exact_vs_emulator": _prediction_metrics(
                    sigma_exact, sigma_emulator, output_slices
                ),
            }
        )
        per_label_metrics.update(
            {
                "emulator_vs_target": _per_label_metrics(
                    sigma_emulator, sigma_target, output_slices
                ),
                "emulator_vs_exact": _per_label_metrics(
                    sigma_emulator, sigma_exact, output_slices
                ),
                "exact_vs_emulator": _per_label_metrics(
                    sigma_exact, sigma_emulator, output_slices
                ),
            }
        )
        relative_closure = _relative_closure(
            sigma_emulator, sigma_exact, sigma_target, output_slices
        )
    for name, current in metrics.items():
        _print_metrics(name, current)
    for channel, current in group_metrics.items():
        print(
            f"Exact {channel} vs target ({current['number_points']} points): "
            f"mean |error|={100.0 * current['mean_absolute_relative_error']:.4f}% | "
            f"rel-RMSE={100.0 * current['relative_rmse']:.4f}% | "
            f"bias={100.0 * current['relative_bias']:+.4f}%"
        )

    with point_file.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "label",
                "Q2",
                "contribution",
                "xB",
                "sigma_target",
                "sigma_emulator",
                "sigma_exact",
                "emulator_vs_target_percent",
                "exact_vs_target_percent",
                "emulator_vs_exact_percent",
                "exact_minus_emulator_over_target_percent",
            ]
        )
        for label in labels:
            section = output_slices[label]
            item = exact_by_label[label]
            for local_index, global_index in enumerate(
                range(section["start"], section["stop"])
            ):
                emulator_value = (
                    float(sigma_emulator[global_index])
                    if sigma_emulator is not None
                    else math.nan
                )
                writer.writerow(
                    [
                        label,
                        item["Q2"],
                        item["contribution"],
                        item["xB"][local_index],
                        sigma_target[global_index],
                        emulator_value,
                        sigma_exact[global_index],
                        100.0
                        * (emulator_value - sigma_target[global_index])
                        / sigma_target[global_index],
                        100.0
                        * (sigma_exact[global_index] - sigma_target[global_index])
                        / sigma_target[global_index],
                        100.0
                        * (emulator_value - sigma_exact[global_index])
                        / sigma_exact[global_index],
                        100.0
                        * (sigma_exact[global_index] - emulator_value)
                        / sigma_target[global_index],
                    ]
                )

    concatenated_x = np.concatenate([checked_x_grids[label] for label in labels])
    starts = np.asarray([output_slices[label]["start"] for label in labels])
    stops = np.asarray([output_slices[label]["stop"] for label in labels])
    np.savez_compressed(
        array_file,
        r_grid=r_grid,
        N_values=N_values,
        q2_labels=np.asarray(labels),
        x_values=concatenated_x,
        output_slice_starts=starts,
        output_slice_stops=stops,
        sigma_target=sigma_target,
        sigma_emulator=(
            sigma_emulator
            if sigma_emulator is not None
            else np.full_like(sigma_target, np.nan)
        ),
        sigma_exact=sigma_exact,
        exact_minus_emulator_over_target=(
            relative_closure["exact_minus_emulator_over_target"]
            if relative_closure is not None
            else np.full_like(sigma_target, np.nan)
        ),
    )

    files = {
        "initial": str(initial_file.resolve()),
        "evolved": str(evolved_file.resolve()),
        "evolution_manifest": str(evolution_manifest_file.resolve()),
        "points": str(point_file.resolve()),
        "arrays": str(array_file.resolve()),
        "summary": str(summary_file.resolve()),
    }
    summary = {
        "cache_schema": _CACHE_SCHEMA,
        "run_name": run_name,
        "evolution_fingerprint": evolution_fingerprint,
        "validation_fingerprint": validation_fingerprint,
        "number_outputs": int(sigma_target.size),
        "q2_labels": list(labels),
        "x_grids": {
            label: checked_x_grids[label].tolist() for label in labels
        },
        "output_slices": output_slices,
        "ciBK_config": _jsonable_config(config_identity),
        "LODIS_config": {"s": s, "nr": nr, "nz": nz},
        "metrics": metrics,
        "group_metrics": group_metrics,
        "channel_metrics": group_metrics,
        "per_label_metrics": per_label_metrics,
        "relative_closure": (
            relative_closure["summary"] if relative_closure is not None else None
        ),
        "files": files,
    }
    _write_json(summary_file, summary)
    print(f"Exact-forward summary: {summary_file.resolve()}")

    return {
        "sigma_exact": sigma_exact,
        "sigma_target": sigma_target,
        "sigma_emulator": sigma_emulator,
        "exact_by_label": exact_by_label,
        "output_slices": output_slices,
        "metrics": metrics,
        "group_metrics": group_metrics,
        "channel_metrics": group_metrics,
        "per_label_metrics": per_label_metrics,
        "relative_closure": relative_closure,
        "summary": summary,
        "files": files,
    }


__all__ = ["run_exact_forward_validation"]
