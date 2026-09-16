"""Re-evaluate verified original random curves on the new emulator grid.

No BK evolution or sigma calculation is run. Before saving, the original
seed and sample count must reproduce every existing initial-amplitude file.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from .r_grid import make_emulator_r_grid
from .random_dipole import random_dipole


def prepare_regridded_samples(
    source_dir="data_random", output_dir="data_random_rgrid500",
):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("Keep the original samples in a separate source directory")
    files = sorted(source_dir.glob("sample_*.dat"))
    sample_count = 1000
    expected = [f"sample_{i:04d}.dat" for i in range(sample_count)]
    if [path.name for path in files] != expected:
        raise ValueError("Expected all original 1000 samples, numbered 0000 to 0999")
    tables = [np.loadtxt(path, usecols=(0, 1, 2), ndmin=2) for path in files]
    source_r = tables[0][:, 0]
    if any(
        table.shape != (source_r.size, 3)
        or not np.array_equal(table[:, 0], source_r)
        or not np.isfinite(table).all()
        for table in tables
    ):
        raise ValueError("Original sample tables must be finite and share one grid")
    original_N = np.stack([table[:, 1] for table in tables])
    original_gamma = np.stack([table[:, 2] for table in tables])
    parameters = dict(
        seed=42, sample_count=sample_count,
        r_reference_min=1.0e-5, r_saturation_max=50.0,
    )
    reproduced_N, reproduced_gamma = random_dipole(r=source_r, **parameters)
    if not np.allclose(reproduced_N, original_N, rtol=1.0e-12, atol=0.0):
        raise ValueError("Original N cannot be reproduced; do not reuse sigma labels")
    if not np.allclose(reproduced_gamma, original_gamma, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("Original gamma cannot be reproduced; do not reuse sigma labels")

    r_grid = make_emulator_r_grid()
    N, gamma = random_dipole(r=r_grid, **parameters)
    output_dir.mkdir(parents=True, exist_ok=True)
    for sample_id in range(sample_count):
        np.savetxt(
            output_dir / expected[sample_id],
            np.column_stack((r_grid, N[sample_id], gamma[sample_id])),
            fmt="%.15e",
            header="r[GeV^-1] N(r,x0) gamma(r); original curve on configured emulator grid",
        )
    manifest = {
        "method": "evaluate_original_random_dipole_functions",
        "source_dir": str(source_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "parameters": parameters,
        "r_grid_size": int(r_grid.size),
        "r_grid": r_grid.tolist(),
        "original_N_max_relative_error": float(np.max(
            np.abs(reproduced_N - original_N) / original_N
        )),
        "original_gamma_max_absolute_error": float(np.max(
            np.abs(reproduced_gamma - original_gamma)
        )),
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files
        },
        "bk_evolution_recomputed": False,
        "sigma_labels_recomputed": False,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Verified {sample_count} original curves; max N relative difference: "
        f"{manifest['original_N_max_relative_error']:.3e}"
    )
    print(f"Saved the same curves on the {r_grid.size}-point grid to {output_dir.resolve()}")
    return output_dir


if __name__ == "__main__":
    prepare_regridded_samples()
