"""Central directional-response supervision for the existing sigma emulator.

Inputs and targets stay in float64: converting paired exact sigma values to
float32 before subtraction can erase the very response being supervised.
"""

from dataclasses import dataclass

import numpy as np
import torch


def weighted_output_mean(values):
    """Average each row with the ordinary loss's NC/ccbar channel weights."""

    if values.ndim != 2:
        raise ValueError("Output values must be a two-dimensional tensor")
    if values.shape[1] == 197:
        return 0.3 * values[:, :163].mean(dim=1) + 0.7 * values[:, 163:].mean(dim=1)
    return values.mean(dim=1)


@dataclass(frozen=True)
class DirectionalPairs:
    """A validated, CPU float64 subset of exact plus/minus pairs."""

    log_N_plus: torch.Tensor
    log_N_minus: torch.Tensor
    target_response: torch.Tensor
    epsilon: torch.Tensor
    base_ids: np.ndarray

    def __len__(self):
        return len(self.base_ids)

    @classmethod
    def from_arrays(cls, N_plus, N_minus, sigma_plus, sigma_minus, epsilon, base_ids):
        arrays = [np.asarray(value) for value in (
            N_plus, N_minus, sigma_plus, sigma_minus, epsilon
        )]
        # Promoting already-rounded targets cannot recover their small response.
        if any(value.dtype != np.float64 for value in arrays):
            raise ValueError("Directional inputs and labels must be stored in float64")
        plus, minus, sigma_p, sigma_m, eps = arrays
        ids = np.asarray(base_ids)
        count = len(ids)
        if (
            count == 0 or ids.ndim != 1 or ids.dtype.kind not in "iu"
            or plus.ndim != 2 or plus.shape != minus.shape
            or sigma_p.ndim != 2 or sigma_p.shape != sigma_m.shape
            or len(plus) != count or len(sigma_p) != count or eps.shape != (count,)
        ):
            raise ValueError("Directional arrays must have matching, nonempty pair dimensions")
        if any(not np.isfinite(value).all() or np.any(value <= 0) for value in arrays):
            raise ValueError("Directional N, sigma and epsilon must be finite and positive")
        if np.any(plus > 1) or np.any(minus > 1):
            raise ValueError("Directional amplitudes must not exceed one")
        response = (np.log(sigma_p) - np.log(sigma_m)) / (2 * eps[:, None])
        if not np.isfinite(response).all():
            raise ValueError("Directional exact response must be finite")
        return cls(
            log_N_plus=torch.from_numpy(np.log(plus).copy()),
            log_N_minus=torch.from_numpy(np.log(minus).copy()),
            target_response=torch.from_numpy(response.copy()),
            epsilon=torch.from_numpy(eps.copy()),
            base_ids=ids.astype(np.int64, copy=True),
        )


def validate_directional_metadata(pair_metadata, ordinary_metadata):
    """Reject a changed input grid or sigma channel order before training."""

    labels = [str(value) for value in ordinary_metadata["q2_labels"]]
    if [str(value) for value in pair_metadata["q2_labels"]] != labels:
        raise ValueError("Directional sigma Q2 labels/order differ from ordinary data")
    for name, actual, expected in [
        ("r_grid", pair_metadata["r_grid"], ordinary_metadata["r_grid"]),
        *[(f"x_grid[{label}]", pair_metadata["x_grids"][label],
           ordinary_metadata["x_grids"][label]) for label in labels],
    ]:
        actual, expected = np.asarray(actual), np.asarray(expected)
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-12, atol=0):
            raise ValueError(f"Directional {name} differs from ordinary data")
    if pair_metadata["output_slices"] != ordinary_metadata["output_slices"]:
        raise ValueError("Directional sigma output slices differ from ordinary data")


def validate_directional_bases(data, ordinary_N, sample_ids):
    """Verify that saved N0 still refers to the actual ordinary input sample.

    Matching IDs and grids alone cannot detect amplitudes regenerated or edited
    under the same filenames after an exact directional dataset was prepared.
    """

    ordinary_N, sample_ids = np.asarray(ordinary_N), np.asarray(sample_ids)
    if (
        ordinary_N.ndim != 2 or sample_ids.ndim != 1
        or len(ordinary_N) != len(sample_ids)
        or len(np.unique(sample_ids)) != len(sample_ids)
    ):
        raise ValueError("Ordinary amplitudes require one row per unique sample ID")
    base_ids, saved_N0 = np.asarray(data["base_ids"]), np.asarray(data["N0"])
    if base_ids.ndim != 1 or saved_N0.shape != (len(base_ids), ordinary_N.shape[1]):
        raise ValueError("Directional N0 shape differs from its base IDs or ordinary amplitudes")
    row_for_id = {int(sample_id): row for row, sample_id in enumerate(sample_ids)}
    unknown = set(map(int, base_ids)) - row_for_id.keys()
    if unknown:
        raise ValueError(f"Directional dataset contains unknown base IDs: {sorted(unknown)}")
    current_N0 = ordinary_N[[row_for_id[int(base_id)] for base_id in base_ids]]
    matches = np.isclose(saved_N0, current_N0, rtol=1e-12, atol=0).all(axis=1)
    if not np.all(matches):
        changed = np.unique(base_ids[~matches]).tolist()
        raise ValueError(
            f"Directional N0 differs from current ordinary amplitudes for base IDs {changed}; "
            "use the matching ordinary inputs or regenerate the affected directional labels"
        )


def split_directional_pairs(data, train_ids, validation_ids, ordinary_metadata):
    """Use the original base split, never a random split of individual pairs."""

    validate_directional_metadata(data["metadata"], ordinary_metadata)
    input_size = len(ordinary_metadata["r_grid"])
    output_size = sum(len(grid) for grid in ordinary_metadata["x_grids"].values())
    for name in ("N_plus", "N_minus", "sigma_plus", "sigma_minus"):
        array = np.asarray(data[name])
        expected = input_size if name.startswith("N_") else output_size
        if array.ndim != 2 or array.shape[1] != expected:
            raise ValueError(f"Directional {name} shape differs from ordinary metadata")
    train_ids, validation_ids = np.asarray(train_ids), np.asarray(validation_ids)
    if np.intersect1d(train_ids, validation_ids).size:
        raise ValueError("Ordinary training and validation base IDs overlap")
    base_ids = np.asarray(data["base_ids"])
    train_mask, validation_mask = np.isin(base_ids, train_ids), np.isin(base_ids, validation_ids)
    if not np.all(train_mask | validation_mask):
        raise ValueError("Directional dataset contains unknown base IDs")
    declared_split = np.asarray(data["split"])
    expected_split = np.where(train_mask, "train", "validation")
    if declared_split.shape != expected_split.shape or np.any(declared_split != expected_split):
        raise ValueError("Directional base split differs from ordinary data; refusing validation leakage")
    if not np.any(train_mask) or not np.any(validation_mask):
        raise ValueError("Directional training and validation must each contain at least one base")

    def subset(mask):
        return DirectionalPairs.from_arrays(**{
            key: np.asarray(data[key])[mask] for key in (
                "N_plus", "N_minus", "sigma_plus", "sigma_minus", "epsilon", "base_ids"
            )
        })

    return subset(train_mask), subset(validation_mask)


class DirectionalPairSampler:
    """Reproducible sampling with replacement, independent of global RNG state."""

    def __init__(self, pair_count, seed=22):
        if isinstance(pair_count, bool) or int(pair_count) != pair_count or pair_count < 1:
            raise ValueError("pair_count must be a positive integer")
        self.pair_count = int(pair_count)
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))

    def sample(self, batch_size):
        if isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("directional_batch_size must be a positive integer")
        return torch.randint(self.pair_count, (int(batch_size),), generator=self.generator)


def directional_batch_loss(model, pairs, indices=None, response_floor=1e-4):
    """Relative weighted MSE of the signed central log-sigma response.

    Each pair is normalized by its exact weighted derivative power, floored at
    ``response_floor**2``; weak responses never cause division by zero.
    """

    if not np.isfinite(response_floor) or response_floor <= 0:
        raise ValueError("directional_response_floor must be finite and positive")
    parameter = next(model.parameters())
    if parameter.dtype != torch.float64:
        raise ValueError("Directional training requires a float64 model")
    selection = slice(None) if indices is None else indices
    plus = pairs.log_N_plus[selection].to(parameter.device)
    minus = pairs.log_N_minus[selection].to(parameter.device)
    target = pairs.target_response[selection].to(parameter.device)
    eps = pairs.epsilon[selection].to(parameter.device)
    prediction = model(torch.cat((plus, minus), dim=0))
    if prediction.shape != (2 * len(plus), target.shape[1]):
        raise ValueError("Directional prediction shape differs from exact sigma labels")
    if not torch.isfinite(prediction).all() or torch.any(prediction <= 0):
        raise RuntimeError("Directional sigma predictions must be finite and positive")
    pred_plus, pred_minus = prediction.split(len(plus), dim=0)
    predicted_response = (pred_plus.log() - pred_minus.log()) / (2 * eps[:, None])
    error = weighted_output_mean((predicted_response - target).square())
    scale = weighted_output_mean(target.square()).clamp_min(float(response_floor) ** 2)
    loss = (error / scale).mean()
    if not torch.isfinite(loss):
        raise RuntimeError("Directional training produced a non-finite loss")
    return loss


def evaluate_directional_loss(model, pairs, batch_size=16, response_floor=1e-4):
    """Evaluate every held-out pair once without changing the sampler state."""

    total = 0.0
    with torch.no_grad():
        for start in range(0, len(pairs), int(batch_size)):
            stop = min(start + int(batch_size), len(pairs))
            loss = directional_batch_loss(model, pairs, slice(start, stop), response_floor)
            total += float(loss.item()) * (stop - start)
    return total / len(pairs)


__all__ = [
    "DirectionalPairs", "DirectionalPairSampler", "directional_batch_loss",
    "evaluate_directional_loss", "split_directional_pairs", "validate_directional_metadata",
    "validate_directional_bases",
]
