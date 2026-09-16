"""Small, reproducible central-difference datasets for the exact BK forward map.

Only perturbed initial amplitudes get new exact labels. Original base amplitudes,
ordinary sigma labels, and checkpoint files are read-only. The checkpoint owns
both grids and the original train/validation split.
"""
from __future__ import annotations

from collections.abc import Mapping
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .data import _check_grid, _read_table
from .r_grid import interpolate_amplitudes

_SCHEMA = 1
_FORWARD_SOURCES = (
    "directional_data.py", "r_grid.py", "exact_forward_validation.py",
    "ciBK_numerical_solution.py", "run_exact_lodis.py",
)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_hashes():
    return {name: _digest(Path(__file__).with_name(name)) for name in _FORWARD_SOURCES}


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _atomic_bytes(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        output.write(value)
    temporary.replace(path)


def _atomic_npz(path, **arrays):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        np.savez_compressed(output, **arrays)
    temporary.replace(path)


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


def _smooth_direction(r, N0, rng, r_min, r_max, basis_count):
    """Return additive phi with unit log-r weighted relative RMS in the band.

    Random sine coefficients are independent of emulator weights/SVD. A quartic
    endpoint taper makes the direction and its first derivative vanish at the
    band edges; (1-N0) gives zero perturbation on exactly saturated plateaus.
    """
    log_r = np.log(r)
    t = (log_r - np.log(r_min)) / np.log(r_max / r_min)
    inside = (t > 0.0) & (t < 1.0)
    local_t = t[inside]
    coefficients = rng.normal(size=basis_count) / np.arange(1, basis_count + 1)
    waves = np.sin(np.pi * local_t[:, None] * np.arange(1, basis_count + 1))
    relative = np.zeros_like(N0)
    relative[inside] = (
        16.0 * local_t**2 * (1.0 - local_t)**2
        * (1.0 - N0[inside]) * (waves @ coefficients)
    )
    # Integrate across the actual band, including exact zero endpoint values.
    band_t = np.concatenate(([0.0], local_t, [1.0]))
    band_v = np.concatenate(([0.0], relative[inside], [0.0]))
    norm = np.sqrt(np.trapezoid(band_v**2, band_t))
    if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
        return None
    return N0 * (relative / norm)


def _feasible_epsilon(N0, phi, requested):
    active = np.abs(phi) > 0.0
    if not active.any():
        raise ValueError("Direction has no nonzero support")
    magnitude = np.abs(phi[active])
    bound = np.min(np.minimum(N0[active], 1.0 - N0[active]) / magnitude)
    epsilon = min(requested, 0.5 * float(bound))
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("Cannot form a positive, bounded central pair for this base")
    plus, minus = N0 + epsilon * phi, N0 - epsilon * phi
    if np.any(plus <= 0) or np.any(minus <= 0) or np.any(plus > 1) or np.any(minus > 1):
        raise ValueError("Central pair violated amplitude bounds; no clipping applied")
    if np.array_equal(plus, minus):
        raise ValueError("Central pair is below float64 resolution")
    return epsilon


def prepare_directional_dataset(
    checkpoint_file, Nr_dir, sigma_dir, output_dir, *, num_bases=100,
    directions_per_base=5, epsilon=1e-3, seed=42, r_min=1.0, r_max=10.0,
    basis_count=6, lodis_nr=1000, lodis_nz=160, s=101124.0,
    solver_overrides=None, r_grid=None,
):
    """Freeze a small directional plan without running BK or generating labels.

    Uniformly sample without replacement within the checkpoint train/validation
    strata, in their original proportions. All directions from one base remain
    in its original split. Fully saturated selected bases are recorded explicitly
    as skipped, never replaced with easier bases. An existing identical plan is
    reusable; a different plan requires a new output directory.
    """
    num_bases = _integer(num_bases, "num_bases", 2)
    directions_per_base = _integer(directions_per_base, "directions_per_base")
    basis_count = _integer(basis_count, "basis_count")
    seed = _integer(seed, "seed", 0)
    lodis_nr = _integer(lodis_nr, "lodis_nr", 2)
    lodis_nz = _integer(lodis_nz, "lodis_nz", 2)
    epsilon, r_min, r_max, s = map(float, (epsilon, r_min, r_max, s))
    if not all(np.isfinite(x) for x in (epsilon, r_min, r_max, s)):
        raise ValueError("epsilon, band endpoints and s must be finite")
    if epsilon <= 0 or not 0 < r_min < r_max or s <= 0:
        raise ValueError("Require epsilon>0, 0<r_min<r_max, s>0")
    from .ciBK_numerical_solution import make_default_config
    overrides = dict(solver_overrides or {})
    forbidden = {"input_file", "output_file", "device", "ic_type"}
    default = make_default_config()
    if set(overrides) - set(default) or set(overrides) & forbidden:
        raise ValueError("Invalid solver_overrides keys")
    solver_config = make_default_config(**overrides)
    solver_config = {k: v for k, v in solver_config.items() if k not in forbidden}

    bundle = load_checkpoint(checkpoint_file, device="cpu")
    metadata = bundle["metadata"]
    checkpoint_r = np.asarray(metadata["r_grid"], dtype=np.float64)
    r = checkpoint_r.copy() if r_grid is None else np.asarray(r_grid, dtype=np.float64)
    if (r.shape != (500,) or not np.isfinite(r).all() or np.any(r <= 0)
            or np.any(np.diff(r) <= 0)):
        raise ValueError("Directional r_grid must contain 500 positive, finite, increasing points")
    if (r[0] > solver_config["R_MIN"] * (1 + 1e-6)
            or r[-1] < solver_config["R_MAX"] * (1 - 1e-6)):
        raise ValueError("Directional r_grid must cover the full BK solver interval")
    if r_min < r[0] or r_max > r[-1] or np.count_nonzero((r > r_min) & (r < r_max)) < 4:
        raise ValueError("Perturbation band has insufficient checkpoint grid coverage")
    populations = {name: np.asarray(bundle[key], dtype=np.int64) for name, key in (
        ("train", "train_ids"), ("validation", "validation_ids"))}
    all_ids = np.asarray(bundle["sample_ids"], dtype=np.int64)
    combined = np.concatenate(list(populations.values()))
    if (len(combined) != len(np.unique(combined)) or set(combined) != set(all_ids)
            or any(len(ids) == 0 for ids in populations.values())):
        raise ValueError("Checkpoint split IDs must form a disjoint, complete partition")
    if num_bases > len(all_ids):
        raise ValueError("num_bases exceeds the existing base distribution")
    validation_count = max(1, round(num_bases * len(populations["validation"]) / len(all_ids)))
    validation_count = min(validation_count, len(populations["validation"]), num_bases - 1)
    train_count = num_bases - validation_count
    if train_count > len(populations["train"]):
        train_count = len(populations["train"])
        validation_count = num_bases - train_count
    rng = np.random.default_rng(seed)
    selected = {split: rng.choice(np.sort(populations[split]), count, replace=False)
                for split, count in (("train", train_count), ("validation", validation_count))}
    Nr_dir = Path(Nr_dir).resolve()
    sigma_directories = (
        {str(k): Path(v).resolve() for k, v in sigma_dir.items()}
        if isinstance(sigma_dir, Mapping) else
        {label: Path(sigma_dir).resolve() for label in metadata["q2_labels"]}
    )
    if set(metadata["q2_labels"]) - set(sigma_directories):
        raise ValueError("sigma_dir must include all checkpoint Q2 labels")
    base_N, base_sigma, selected_ids, selected_split, source_files = [], [], [], [], {}
    for split, ids in selected.items():
        for sample_id in ids:
            source_path = Nr_dir / f"sample_{sample_id:04d}.dat"
            source_r, source_N = _read_table(source_path, sample_id)
            N0 = interpolate_amplitudes(source_r, source_N, r)
            if np.any(N0 > 1.0):
                raise ValueError(f"Base {sample_id} violates N<=1")
            source_files[str(source_path)] = _digest(source_path)
            sigma_parts = []
            for label in metadata["q2_labels"]:
                path = sigma_directories[label] / f"sample_{sample_id:04d}_sigma_Q2_{label}.dat"
                x, values = _read_table(path, sample_id, label)
                _check_grid(x, metadata["x_grids"][label], "xB", path)
                source_files[str(path)] = _digest(path)
                sigma_parts.append(values)
            base_N.append(N0)
            base_sigma.append(np.concatenate(sigma_parts))
            selected_ids.append(int(sample_id))
            selected_split.append(split)
    pair_base_rows, directions, steps, skipped = [], [], [], []
    for row, N0 in enumerate(base_N):
        for direction in range(directions_per_base):
            phi = _smooth_direction(r, N0, rng, r_min, r_max, basis_count)
            if phi is None:
                skipped.append({"base_id": selected_ids[row], "direction": direction,
                                "reason": "no unsaturated support in perturbation band"})
                continue
            effective = _feasible_epsilon(N0, phi, epsilon)
            pair_base_rows.append(row)
            directions.append(phi)
            steps.append(effective)
    rows = np.asarray(pair_base_rows, dtype=np.int64)
    if len(rows) == 0:
        raise ValueError("All selected bases are saturated in the band; no directions available")
    pair_split = np.asarray(selected_split)[rows]
    if set(pair_split) != {"train", "validation"}:
        raise ValueError("Selected bases provide no nonzero directions in one split; choose another band/seed")
    arrays = {
        "r_grid": r, "selected_base_ids": np.asarray(selected_ids, dtype=np.int64),
        "selected_split": np.asarray(selected_split), "base_N": np.asarray(base_N),
        "base_sigma": np.asarray(base_sigma), "pair_base_rows": rows,
        "phi": np.asarray(directions), "epsilon": np.asarray(steps),
        "base_ids": np.asarray(selected_ids, dtype=np.int64)[rows], "split": pair_split,
        "pair_ids": np.arange(len(rows), dtype=np.int64),
    }
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": _SCHEMA,
        "source_checkpoint": str(Path(checkpoint_file).resolve()),
        "source_checkpoint_sha256": _digest(checkpoint_file), "source_files": source_files,
        "source_checkpoint_r_grid": checkpoint_r.tolist(),
        "r_grid_overridden": r_grid is not None,
        "source_hashes": _source_hashes(), "selected_base_ids": selected_ids,
        "original_train_ids": populations["train"].tolist(),
        "original_validation_ids": populations["validation"].tolist(),
        "number_pairs": len(rows), "skipped_directions": skipped,
        "sampling": {"num_bases": num_bases, "directions_per_base": directions_per_base,
                     "seed": seed, "requested_epsilon": epsilon, "r_min": r_min,
                     "r_max": r_max, "basis_count": basis_count,
                     "selection": "uniform without replacement within original split proportions",
                     "direction": "N0 * normalized[taper * (1-N0) * random sine series]",
                     "normalization": "unit RMS(phi/N0) integrated over log(r) in band",
                     "bounds": "adaptive epsilon, half distance to 0/1; no clipping",
                     "physics_scope": "bounds and locality only; no gamma-shape certification"},
        "forward": {"solver_overrides": solver_config, "nr": lodis_nr, "nz": lodis_nz, "s": s},
        "metadata": {"r_grid": r.tolist(), "q2_labels": list(metadata["q2_labels"]),
                     "x_grids": {k: np.asarray(v).tolist() for k, v in metadata["x_grids"].items()},
                     "output_slices": metadata["output_slices"]},
    }
    manifest_file, inputs_file = output_dir / "manifest.json", output_dir / "inputs.npz"
    if manifest_file.exists():
        existing = json.loads(manifest_file.read_text())
        input_hash = existing.pop("input_sha256", None)
        if existing != manifest or not inputs_file.exists() or _digest(inputs_file) != input_hash:
            raise ValueError("Existing directional plan differs or is corrupt; use a new output directory")
        print(f"Reusing directional plan: {output_dir}")
        return output_dir
    if any(output_dir.iterdir()):
        raise ValueError("New directional output directory must be empty")
    _atomic_npz(inputs_file, **arrays)
    manifest["input_sha256"] = _digest(inputs_file)
    _atomic_bytes(manifest_file, _json_bytes(manifest))
    print(f"Prepared {len(rows)} pairs from {len(selected_ids)} selected bases; skipped {len(skipped)} directions")
    return output_dir


def _read_plan(dataset_dir, *, check_sources=False):
    directory = Path(dataset_dir).resolve()
    manifest_file = directory / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    if manifest.get("schema_version") != _SCHEMA:
        raise ValueError("Unsupported directional dataset schema")
    inputs = directory / "inputs.npz"
    if _digest(inputs) != manifest["input_sha256"]:
        raise ValueError("Directional inputs hash mismatch")
    if check_sources and _source_hashes() != manifest["source_hashes"]:
        raise ValueError("Forward/data source changed since preparation; create a new dataset plan")
    with np.load(inputs, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = manifest["metadata"]
    if not np.array_equal(arrays["r_grid"], metadata["r_grid"]):
        raise ValueError("Directional manifest and input grids differ")
    return directory, manifest, arrays


def _execution_identity(directory, fingerprint, device=None, *, initialize=False):
    """Pin the exact numerical backend on first generation, not preparation."""
    path = directory / "execution.json"
    if initialize:
        resolved = torch.device(device if device is not None else
                                ("cuda" if torch.cuda.is_available() else "cpu"))
        if resolved.type == "cuda" and resolved.index is None:
            resolved = torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)
        requested = {"manifest_sha256": fingerprint, "device": str(resolved),
                     "torch_version": str(torch.__version__), "numpy_version": str(np.__version__)}
        # Avoid two concurrent first calls pinning different devices.
        with (directory / "execution.lock").open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if path.exists():
                if json.loads(path.read_text()) != requested:
                    raise ValueError("Directional execution device/runtime differs from existing labels; use the original device/runtime")
            else:
                _atomic_bytes(path, _json_bytes(requested))
    if not path.exists():
        return None, None
    execution = json.loads(path.read_text())
    if execution["manifest_sha256"] != fingerprint:
        raise ValueError("Directional execution metadata belongs to a different plan")
    return execution, _digest(path)


def _read_sign(directory, pair_id, sign, fingerprint, output_size, execution_hash):
    path = directory / "labels" / f"pair_{pair_id:06d}_{sign}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as cached:
        if str(cached["manifest_sha256"].item()) != fingerprint:
            raise ValueError(f"Stale directional label: {path}")
        if int(cached["pair_id"].item()) != pair_id or str(cached["sign"].item()) != sign:
            raise ValueError(f"Directional label identity mismatch: {path}")
        if execution_hash is None or str(cached["execution_sha256"].item()) != execution_hash:
            raise ValueError(f"Directional label execution mismatch: {path}")
        sigma = np.asarray(cached["sigma"], dtype=np.float64)
        sigma_hash = str(cached["sigma_sha256"].item())
        if hashlib.sha256(sigma.tobytes()).hexdigest() != sigma_hash:
            raise ValueError(f"Corrupt directional label: {path}")
    if sigma.shape != (output_size,) or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError(f"Invalid directional exact sigma: {path}")
    return sigma


def generate_directional_labels(dataset_dir, *, device=None, max_pairs=None, pair_ids=None, exact_runner=None):
    """Generate/resume selected exact +/- labels, atomically caching each sign.

    ``max_pairs`` limits selected pairs in this invocation, not BK grid sizes.
    ``pair_ids`` supports a pilot containing both original splits. ``exact_runner``
    is an injectable test seam; normal execution calls full ciBK+exact_lodis.
    Base labels are only comparison targets passed to that reporting API;
    cached training labels always come from its ``sigma_exact`` output.
    """
    directory, manifest, arrays = _read_plan(dataset_dir, check_sources=True)
    if exact_runner is None:
        from .exact_forward_validation import run_exact_forward_validation
        exact_runner = run_exact_forward_validation
    fingerprint = _digest(directory / "manifest.json")
    output_size = arrays["base_sigma"].shape[1]
    ids = arrays["pair_ids"] if pair_ids is None else np.asarray(pair_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
        raise ValueError("pair_ids must be unique integer IDs")
    if np.any(ids < 0) or np.any(ids >= manifest["number_pairs"]):
        raise ValueError("pair_ids out of range")
    if max_pairs is not None:
        ids = ids[:_integer(max_pairs, "max_pairs")]
    execution, execution_hash = _execution_identity(directory, fingerprint, device, initialize=True)
    (directory / "labels").mkdir(exist_ok=True)
    metadata = manifest["metadata"]
    for pair_id in ids:
        row = arrays["pair_base_rows"][pair_id]
        N0, phi, epsilon = arrays["base_N"][row], arrays["phi"][pair_id], arrays["epsilon"][pair_id]
        for sign, multiplier in (("plus", 1.0), ("minus", -1.0)):
            if _read_sign(directory, int(pair_id), sign, fingerprint, output_size, execution_hash) is not None:
                print(f"Reusing directional pair {pair_id} {sign}")
                continue
            result = exact_runner(
                r_grid=arrays["r_grid"], N_values=N0 + multiplier * epsilon * phi,
                q2_labels=metadata["q2_labels"], x_grids=metadata["x_grids"],
                sigma_target=arrays["base_sigma"][row], device=execution["device"],
                work_dir=directory / "exact_cache", run_name=f"pair_{pair_id:06d}_{sign}",
                reuse_evolution=True, **manifest["forward"],
            )
            sigma = np.asarray(result["sigma_exact"], dtype=np.float64)
            if sigma.shape != (output_size,) or not np.isfinite(sigma).all() or np.any(sigma <= 0):
                raise ValueError("Exact runner returned invalid sigma; label not committed")
            summary = result.get("summary", {})
            exact_provenance = {
                "files": {str(k): str(v) for k, v in result.get("files", {}).items()},
                **{key: summary.get(key) for key in (
                    "evolution_fingerprint", "validation_fingerprint", "ciBK_config", "LODIS_config")},
            }
            _atomic_npz(directory / "labels" / f"pair_{pair_id:06d}_{sign}.npz",
                        sigma=sigma, manifest_sha256=np.asarray(fingerprint),
                        pair_id=np.asarray(pair_id), sign=np.asarray(sign),
                        execution_sha256=np.asarray(execution_hash),
                        exact_provenance_json=np.asarray(_json_bytes(exact_provenance).decode()),
                        sigma_sha256=np.asarray(hashlib.sha256(sigma.tobytes()).hexdigest()))
            print(f"Saved directional pair {pair_id} {sign} (base {arrays['base_ids'][pair_id]})")
    return load_directional_dataset(directory, require_complete=False)


def load_directional_dataset(dataset_dir, *, require_complete=True):
    """Load validated complete pairs with metadata and provenance (no torch dtype conversion)."""
    directory, manifest, arrays = _read_plan(dataset_dir)
    fingerprint = _digest(directory / "manifest.json")
    execution, execution_hash = _execution_identity(directory, fingerprint)
    output_size = arrays["base_sigma"].shape[1]
    ready, sigma_plus, sigma_minus = [], [], []
    for pair_id in arrays["pair_ids"]:
        plus = _read_sign(directory, int(pair_id), "plus", fingerprint, output_size, execution_hash)
        minus = _read_sign(directory, int(pair_id), "minus", fingerprint, output_size, execution_hash)
        if plus is None or minus is None:
            if require_complete:
                raise ValueError(f"Directional dataset incomplete: pair {pair_id} lacks an exact +/- label")
            continue
        ready.append(pair_id)
        sigma_plus.append(plus)
        sigma_minus.append(minus)
    indices = np.asarray(ready, dtype=np.int64)
    N0 = arrays["base_N"][arrays["pair_base_rows"][indices]]
    phi, epsilon = arrays["phi"][indices], arrays["epsilon"][indices]
    plus, minus = N0 + epsilon[:, None] * phi, N0 - epsilon[:, None] * phi
    for values in (N0, plus, minus):
        if not np.isfinite(values).all() or np.any(values <= 0) or np.any(values > 1):
            raise ValueError("Loaded directional amplitudes violate 0<N<=1")
    metadata = dict(manifest["metadata"])
    metadata["r_grid"] = np.asarray(metadata["r_grid"], dtype=np.float64)
    metadata["x_grids"] = {k: np.asarray(v, dtype=np.float64) for k, v in metadata["x_grids"].items()}
    result = {
        "N0": N0, "phi": phi, "N_plus": plus, "N_minus": minus,
        "epsilon": epsilon, "base_ids": arrays["base_ids"][indices],
        "pair_ids": indices, "split": arrays["split"][indices],
        "sigma_plus": np.asarray(sigma_plus, dtype=np.float64).reshape(-1, output_size),
        "sigma_minus": np.asarray(sigma_minus, dtype=np.float64).reshape(-1, output_size),
        "metadata": metadata,
        "provenance": {"manifest_file": str(directory / "manifest.json"),
                       "manifest_sha256": fingerprint, "input_sha256": manifest["input_sha256"],
                       "source_checkpoint_sha256": manifest["source_checkpoint_sha256"],
                       "execution": execution, "execution_sha256": execution_hash,
                       "prepared_pairs": manifest["number_pairs"], "loaded_pairs": len(indices)},
    }
    return result


__all__ = ["prepare_directional_dataset", "generate_directional_labels", "load_directional_dataset"]
