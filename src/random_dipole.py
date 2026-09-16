"""Generate physics-constrained random dipole amplitudes with a 3D LHS.

The public function returns ``(N, gamma)``.  The three high-level latent
variables are Latin-hypercube sampled, while every sample receives its own
deterministic frozen monotone neural network derived from ``(seed, index)``.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn


_RNG_PREFIX = b"RANDOM_DIPOLE_V2\x00"
_OPEN_SCALE = 2.0**-52
_UINT64_LIMIT = 1 << 64

_HIDDEN_WIDTH = 64
_MONOTONICITY_SLOPE_FLOOR = 1.0e-6
_MIN_TRANSITION_LOG_SPAN = 1.0e-6
_R_SATURATION_MIN = 10.0

_AMPLITUDE_LOG10_MIN = -2.0
_AMPLITUDE_LOG10_MAX = 2.0
_SHARPNESS_LOG10_MIN = -0.5
_SHARPNESS_LOG10_MAX = 1.5

_QUADRATURE_CELLS = 64
_SAMPLE_CHUNK = 16
_RADIUS_CHUNK = 4096

_GL16_NODES = tuple(
    float.fromhex(value)
    for value in (
        "-0x1.fa92c264d787ep-1",
        "-0x1.e39f56616f9b0p-1",
        "-0x1.bb3403514e483p-1",
        "-0x1.82c45dda4726bp-1",
        "-0x1.3c5a466d5e8b8p-1",
        "-0x1.d50259a43a772p-2",
        "-0x1.205cae642337cp-2",
        "-0x1.852bd6676a9f9p-4",
        "0x1.852bd6676a9f9p-4",
        "0x1.205cae642337cp-2",
        "0x1.d50259a43a772p-2",
        "0x1.3c5a466d5e8b8p-1",
        "0x1.82c45dda4726bp-1",
        "0x1.bb3403514e483p-1",
        "0x1.e39f56616f9b0p-1",
        "0x1.fa92c264d787ep-1",
    )
)

_GL16_WEIGHTS = tuple(
    float.fromhex(value)
    for value in (
        "0x1.bcddab4b7c228p-6",
        "0x1.fdfb1a2c1261ep-5",
        "0x1.85c4ee79cc24bp-4",
        "0x1.fe7af2bad3878p-4",
        "0x1.325f61bca3cbep-3",
        "0x1.5a6ebbb5a7600p-3",
        "0x1.75f8c77e0c011p-3",
        "0x1.83feae80e4e01p-3",
        "0x1.83feae80e4e01p-3",
        "0x1.75f8c77e0c011p-3",
        "0x1.5a6ebbb5a7600p-3",
        "0x1.325f61bca3cbep-3",
        "0x1.fe7af2bad3878p-4",
        "0x1.85c4ee79cc24bp-4",
        "0x1.fdfb1a2c1261ep-5",
        "0x1.bcddab4b7c228p-6",
    )
)


def _counter_uint64(seed: int, sample_index: int, tag: str, counter: int) -> int:
    encoded_tag = tag.encode("ascii")
    message = b"".join(
        (
            _RNG_PREFIX,
            int(seed).to_bytes(8, "little"),
            int(sample_index).to_bytes(8, "little"),
            len(encoded_tag).to_bytes(2, "little"),
            encoded_tag,
            int(counter).to_bytes(8, "little"),
        )
    )
    return int.from_bytes(hashlib.sha256(message).digest()[:8], "little")


class _CounterStream:
    def __init__(self, seed: int, sample_index: int, tag: str) -> None:
        self.seed = int(seed)
        self.sample_index = int(sample_index)
        self.tag = tag
        self.counter = 0

    def raw(self) -> int:
        value = _counter_uint64(
            self.seed, self.sample_index, self.tag, self.counter
        )
        self.counter += 1
        return value

    def open_uniform(self) -> float:
        while True:
            code = self.raw() >> 12
            if code:
                return code * _OPEN_SCALE

    def unbiased_integer(self, modulus: int) -> int:
        limit = (_UINT64_LIMIT // modulus) * modulus
        while True:
            value = self.raw()
            if value < limit:
                return value % modulus


def _lhs_axis(
    seed: int,
    sample_count: int,
    permutation_tag: str,
    jitter_tag: str,
) -> np.ndarray:
    bins = np.arange(sample_count, dtype=np.int64)
    permutation_stream = _CounterStream(seed, 0, permutation_tag)
    for index in range(sample_count - 1, 0, -1):
        target = permutation_stream.unbiased_integer(index + 1)
        bins[index], bins[target] = bins[target], bins[index]

    jitter_stream = _CounterStream(seed, 0, jitter_tag)
    jitter = np.array(
        [jitter_stream.open_uniform() for _ in range(sample_count)],
        dtype=np.float64,
    )
    coordinate = (bins.astype(np.float64) + jitter) / float(sample_count)
    return np.clip(coordinate, _OPEN_SCALE, 1.0 - _OPEN_SCALE)


def _latin_hypercube(seed: int, sample_count: int) -> tuple[np.ndarray, ...]:
    u_gamma = _lhs_axis(
        seed,
        sample_count,
        "lhs_gamma_permutation",
        "lhs_gamma_jitter",
    )
    u_saturation = _lhs_axis(
        seed,
        sample_count,
        "lhs_saturation_permutation",
        "lhs_saturation_jitter",
    )
    u_plateau = _lhs_axis(
        seed,
        sample_count,
        "lhs_plateau_permutation",
        "lhs_plateau_jitter",
    )
    return u_gamma, u_saturation, u_plateau


def _open_array(seed: int, sample_index: int, tag: str) -> np.ndarray:
    stream = _CounterStream(seed, sample_index, tag)
    return np.array(
        [stream.open_uniform() for _ in range(_HIDDEN_WIDTH)],
        dtype=np.float64,
    )


def _sample_parameters(
    seed: int,
    sample_count: int,
    r_reference_min: float,
    r_saturation_max: float,
) -> tuple[np.ndarray, ...]:
    u_gamma, u_saturation, u_plateau = _latin_hypercube(seed, sample_count)

    gamma_plateau = 0.5 + 0.5 * u_gamma
    r_saturation = _R_SATURATION_MIN * np.exp(
        u_saturation
        * math.log(float(r_saturation_max) / _R_SATURATION_MIN)
    )
    available_plateau_span = (
        np.log(r_saturation / float(r_reference_min))
        - _MIN_TRANSITION_LOG_SPAN
    )
    r_plateau_end = float(r_reference_min) * np.exp(
        u_plateau * available_plateau_span
    )

    amplitude = np.empty((sample_count, _HIDDEN_WIDTH), dtype=np.float64)
    sharpness = np.empty_like(amplitude)
    center = np.empty_like(amplitude)
    for sample_index in range(sample_count):
        u_amplitude = _open_array(
            seed, sample_index, "network_amplitude"
        )
        u_sharpness = _open_array(
            seed, sample_index, "network_sharpness"
        )
        center[sample_index] = _open_array(
            seed, sample_index, "network_center"
        )
        amplitude[sample_index] = 10.0 ** (
            _AMPLITUDE_LOG10_MIN
            + u_amplitude
            * (_AMPLITUDE_LOG10_MAX - _AMPLITUDE_LOG10_MIN)
        )
        sharpness[sample_index] = 10.0 ** (
            _SHARPNESS_LOG10_MIN
            + u_sharpness
            * (_SHARPNESS_LOG10_MAX - _SHARPNESS_LOG10_MIN)
        )

    return (
        gamma_plateau,
        r_plateau_end,
        r_saturation,
        amplitude,
        sharpness,
        center,
    )


class _MonotoneGammaNetwork(nn.Module):
    """Frozen one-hidden-layer monotone network for a batch of curves."""

    def __init__(
        self,
        amplitude: Tensor,
        sharpness: Tensor,
        center: Tensor,
        gamma_plateau: Tensor,
    ) -> None:
        super().__init__()
        self.register_buffer("amplitude", amplitude)
        self.register_buffer("sharpness", sharpness)
        self.register_buffer("center", center)
        self.register_buffer("gamma_plateau", gamma_plateau)

        right_activation = torch.tanh(sharpness * (1.0 - center))
        denominator = torch.full_like(
            gamma_plateau, _MONOTONICITY_SLOPE_FLOOR
        )
        for unit in range(_HIDDEN_WIDTH):
            left_activation = torch.tanh(
                -sharpness[:, unit] * center[:, unit]
            )
            denominator = denominator + amplitude[:, unit] * (
                right_activation[:, unit] - left_activation
            )
        self.register_buffer("right_activation", right_activation)
        self.register_buffer("denominator", denominator)

    def forward(self, t: Tensor) -> Tensor:
        view_shape = (t.shape[0],) + (1,) * (t.ndim - 1)
        numerator = _MONOTONICITY_SLOPE_FLOOR * (1.0 - t)
        for unit in range(_HIDDEN_WIDTH):
            amplitude = self.amplitude[:, unit].view(view_shape)
            sharpness = self.sharpness[:, unit].view(view_shape)
            center = self.center[:, unit].view(view_shape)
            right = self.right_activation[:, unit].view(view_shape)
            numerator = numerator + amplitude * (
                right - torch.tanh(sharpness * (t - center))
            )
        return (
            self.gamma_plateau.view(view_shape)
            * numerator
            / self.denominator.view(view_shape)
        )


def _kahan_sum_last(values: Tensor) -> Tensor:
    total = torch.zeros_like(values[..., 0])
    compensation = torch.zeros_like(total)
    for index in range(values.shape[-1]):
        corrected = values[..., index] - compensation
        updated = total + corrected
        compensation = (updated - total) - corrected
        total = updated
    return total


def _quadrature_constants(device: torch.device) -> tuple[Tensor, Tensor]:
    nodes = torch.tensor(_GL16_NODES, dtype=torch.float64, device=device)
    weights = torch.tensor(_GL16_WEIGHTS, dtype=torch.float64, device=device)
    return 0.5 * (nodes + 1.0), weights


def _build_tail_cache(
    network: _MonotoneGammaNetwork,
    unit_nodes: Tensor,
    weights: Tensor,
) -> Tensor:
    batch_size = network.gamma_plateau.shape[0]
    width = 1.0 / float(_QUADRATURE_CELLS)
    left = torch.arange(
        _QUADRATURE_CELLS,
        dtype=torch.float64,
        device=unit_nodes.device,
    ) / float(_QUADRATURE_CELLS)
    mapped = left[None, :, None] + width * unit_nodes[None, None, :]
    mapped = mapped.expand(batch_size, -1, -1)
    values = network(mapped)
    cell_integrals = 0.5 * width * _kahan_sum_last(
        values * weights[None, None, :]
    )

    tails: list[Tensor | None] = [None] * (_QUADRATURE_CELLS + 1)
    total = torch.zeros(
        batch_size, dtype=torch.float64, device=unit_nodes.device
    )
    compensation = torch.zeros_like(total)
    tails[_QUADRATURE_CELLS] = total
    for cell in range(_QUADRATURE_CELLS - 1, -1, -1):
        corrected = cell_integrals[:, cell] - compensation
        updated = total + corrected
        compensation = (updated - total) - corrected
        total = updated
        tails[cell] = total
    return torch.stack([value for value in tails if value is not None], dim=1)


def _integral_to_one(
    network: _MonotoneGammaNetwork,
    t: Tensor,
    tails: Tensor,
    unit_nodes: Tensor,
    weights: Tensor,
) -> Tensor:
    scaled = t * float(_QUADRATURE_CELLS)
    cell = torch.floor(scaled).to(torch.int64).clamp(
        min=0, max=_QUADRATURE_CELLS - 1
    )
    right = (cell.to(torch.float64) + 1.0) / float(_QUADRATURE_CELLS)
    interval = right - t
    mapped = t[..., None] + interval[..., None] * unit_nodes[None, None, :]
    local = 0.5 * interval * _kahan_sum_last(
        network(mapped) * weights[None, None, :]
    )
    return local + tails.gather(1, cell + 1)


def _prepare_r(r: Any) -> tuple[Tensor, str, tuple[int, ...]]:
    if isinstance(r, Tensor):
        tensor = r.to(dtype=torch.float64)
        return tensor, "torch", tuple(r.shape)

    array = np.asarray(r, dtype=np.float64)
    tensor = torch.as_tensor(array, dtype=torch.float64)
    if array.ndim == 0:
        kind = "numpy_scalar" if isinstance(r, np.generic) else "python_scalar"
    else:
        kind = "numpy"
    return tensor, kind, tuple(array.shape)


def _restore(value: Tensor, kind: str) -> Any:
    if kind == "torch":
        return value
    array = value.detach().cpu().numpy()
    if kind == "python_scalar" and array.ndim == 0:
        return float(array)
    if kind == "numpy_scalar" and array.ndim == 0:
        return np.float64(array)
    return np.asarray(array, dtype=np.float64)


def random_dipole(
    r: Any,
    seed: int,
    sample_count: int = 1,
    r_reference_min: float = 1.0e-5,
    r_saturation_max: float = 50.0,
) -> tuple[Any, Any]:
    """Return ``(N, gamma)`` for a reproducible 3D-LHS dipole batch.

    With ``sample_count=1``, each output has the same shape and container type
    as ``r``.  With ``sample_count>1``, a leading sample dimension is added.
    ``r_reference_min`` and ``r_saturation_max`` are exposed for sensitivity
    studies; the lower saturation boundary remains fixed at 10 GeV^-1.
    """

    r_tensor, kind, r_shape = _prepare_r(r)
    device = r_tensor.device
    r_flat = r_tensor.reshape(-1)
    count = int(sample_count)

    parameters = _sample_parameters(
        int(seed),
        count,
        float(r_reference_min),
        float(r_saturation_max),
    )
    gamma_plateau_np, r_plateau_end_np, r_saturation_np = parameters[:3]
    amplitude_np, sharpness_np, center_np = parameters[3:]

    N_batches: list[Tensor] = []
    gamma_batches: list[Tensor] = []

    for sample_start in range(0, count, _SAMPLE_CHUNK):
        sample_stop = min(sample_start + _SAMPLE_CHUNK, count)
        section = slice(sample_start, sample_stop)

        gamma_plateau = torch.as_tensor(
            gamma_plateau_np[section], dtype=torch.float64, device=device
        )
        r_plateau_end = torch.as_tensor(
            r_plateau_end_np[section], dtype=torch.float64, device=device
        )
        r_saturation = torch.as_tensor(
            r_saturation_np[section], dtype=torch.float64, device=device
        )
        transition_log_span = torch.log(r_saturation / r_plateau_end)

        network = _MonotoneGammaNetwork(
            torch.as_tensor(
                amplitude_np[section], dtype=torch.float64, device=device
            ),
            torch.as_tensor(
                sharpness_np[section], dtype=torch.float64, device=device
            ),
            torch.as_tensor(
                center_np[section], dtype=torch.float64, device=device
            ),
            gamma_plateau,
        )
        unit_nodes, weights = _quadrature_constants(device)
        tails = _build_tail_cache(network, unit_nodes, weights)
        log_N_at_plateau_end = -2.0 * transition_log_span * tails[:, 0]

        N_sections: list[Tensor] = []
        gamma_sections: list[Tensor] = []
        for radius_start in range(0, r_flat.numel(), _RADIUS_CHUNK):
            radius_stop = min(radius_start + _RADIUS_CHUNK, r_flat.numel())
            radius = r_flat[radius_start:radius_stop][None, :]

            plateau_end = r_plateau_end[:, None]
            saturation = r_saturation[:, None]
            plateau_mask = radius <= plateau_end
            saturation_mask = radius >= saturation
            log_radius = torch.log(radius)

            t_transition = (
                log_radius - torch.log(plateau_end)
            ) / transition_log_span[:, None]
            t = torch.where(
                plateau_mask,
                torch.zeros_like(t_transition),
                torch.where(
                    saturation_mask,
                    torch.ones_like(t_transition),
                    t_transition,
                ),
            )

            gamma_transition = network(t)
            gamma = torch.where(
                plateau_mask,
                gamma_plateau[:, None],
                torch.where(
                    saturation_mask,
                    torch.zeros_like(gamma_transition),
                    gamma_transition,
                ),
            )

            integral = _integral_to_one(
                network, t, tails, unit_nodes, weights
            )
            log_N_platform = (
                log_N_at_plateau_end[:, None]
                + 2.0
                * gamma_plateau[:, None]
                * (log_radius - torch.log(plateau_end))
            )
            log_N_transition = (
                -2.0 * transition_log_span[:, None] * integral
            )
            log_N = torch.where(
                plateau_mask,
                log_N_platform,
                torch.where(
                    saturation_mask,
                    torch.zeros_like(log_N_transition),
                    log_N_transition,
                ),
            )
            N = torch.where(
                saturation_mask,
                torch.ones_like(log_N),
                torch.exp(log_N),
            )
            N_sections.append(N)
            gamma_sections.append(gamma)

        N_batches.append(torch.cat(N_sections, dim=1))
        gamma_batches.append(torch.cat(gamma_sections, dim=1))

    N_result = torch.cat(N_batches, dim=0).reshape((count,) + r_shape)
    gamma_result = torch.cat(gamma_batches, dim=0).reshape((count,) + r_shape)

    if count == 1:
        N_result = N_result[0]
        gamma_result = gamma_result[0]
    return _restore(N_result, kind), _restore(gamma_result, kind)


__all__ = ["random_dipole"]
