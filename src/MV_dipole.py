"""McLerran--Venugopalan dipole initial condition."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def MV_dipole(
    Q_sq: float,
    r: Any,
    gamma: float = 1.0,
    Lambda_QCD: float = 0.2,
    infrared_regulator: float = math.e,
) -> Any:
    r"""Evaluate the MV\ :sup:`gamma` dipole amplitude.

    The implemented initial condition is

    .. math::

       N(r) = 1 - \exp\left[-\frac{(r^2 Q_s^2)^\gamma}{4}
       \log\left(\frac{1}{r\Lambda_{\rm QCD}} + e_c\right)\right].

    Parameters
    ----------
    Q_sq:
        Squared saturation momentum :math:`Q_s^2` in GeV\ :sup:`2`.
    r:
        Dipole size in GeV\ :sup:`-1`. It may be a positive scalar, a NumPy
        array, or a PyTorch tensor.
    gamma:
        Anomalous dimension. ``gamma=1`` gives the ordinary MV model.
    Lambda_QCD:
        Infrared scale in GeV.
    infrared_regulator:
        Constant added directly inside the logarithm.  In the common
        literature notation it equals ``math.e * e_c``.  The default
        ``math.e`` therefore corresponds to ``e_c=1`` and agrees with the
        initial condition used in ``ciBK_numerical_solution.ipynb``.

    Returns
    -------
    Same container type and shape as ``r``. Values lie in ``[0, 1]`` up to
    floating-point roundoff.
    """

    Q_sq = float(Q_sq)
    gamma = float(gamma)
    Lambda_QCD = float(Lambda_QCD)
    infrared_regulator = float(infrared_regulator)

    if not math.isfinite(Q_sq) or Q_sq <= 0.0:
        raise ValueError("Q_sq must be a finite positive number")
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be a finite positive number")
    if not math.isfinite(Lambda_QCD) or Lambda_QCD <= 0.0:
        raise ValueError("Lambda_QCD must be a finite positive number")
    if not math.isfinite(infrared_regulator) or infrared_regulator < 1.0:
        raise ValueError("infrared_regulator must be finite and at least 1")

    if isinstance(r, torch.Tensor):
        if not (r.is_floating_point() or r.is_complex()):
            r = r.to(dtype=torch.get_default_dtype())
        if torch.any(~torch.isfinite(r)) or torch.any(r <= 0):
            raise ValueError("all r values must be finite and positive")

        exponent = (
            torch.pow(r.square() * Q_sq, gamma)
            * torch.log(1.0 / (r * Lambda_QCD) + infrared_regulator)
            / 4.0
        )
        return -torch.expm1(-exponent)

    r_array = np.asarray(r, dtype=np.float64)
    if np.any(~np.isfinite(r_array)) or np.any(r_array <= 0.0):
        raise ValueError("all r values must be finite and positive")

    exponent = (
        np.power(r_array**2 * Q_sq, gamma)
        * np.log(1.0 / (r_array * Lambda_QCD) + infrared_regulator)
        / 4.0
    )
    result = -np.expm1(-exponent)
    if np.ndim(r_array) == 0:
        return float(result)
    return result


def _validate_range(
    name: str,
    bounds: tuple[float, float],
) -> tuple[float, float]:
    """Return a validated closed parameter interval."""

    if len(bounds) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    lower, upper = map(float, bounds)
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError(f"{name} limits must be finite")
    if lower <= 0.0 or upper < lower:
        raise ValueError(
            f"{name} must satisfy 0 < lower <= upper"
        )
    return lower, upper


def random_MV_dipole(
    r: Any,
    sample_count: int = 1,
    seed: int | None = None,
    Q_sq_range: tuple[float, float] = (0.060, 0.165),
    gamma_range: tuple[float, float] = (1.0, 1.135),
    e_c_range: tuple[float, float] = (1.0, 1.0),
    Lambda_QCD: float = 0.241,
) -> tuple[Any, dict[str, np.ndarray]]:
    r"""Randomly generate a reproducible batch of MV dipole amplitudes.

    ``Q_sq``, ``gamma`` and ``e_c`` are independently sampled from uniform
    distributions over the requested intervals.  Equal lower and upper
    limits keep a parameter fixed.  The literature convention

    .. math::

       \log\left(1/(r\Lambda_{\rm QCD}) + e_c e\right)

    is used, so the sampled ``e_c`` is converted to the additive constant
    expected by :func:`MV_dipole`.

    The default ranges span the commonly used proton MV and MV\ :sup:`gamma`
    HERA-fit parameters at :math:`x_0=0.01`, while keeping ``e_c=1``.  These
    defaults describe a generalized random MV\ :sup:`gamma` family; they are
    not a new fit to data.

    Parameters
    ----------
    r:
        Positive dipole-size grid in GeV\ :sup:`-1`.
    sample_count:
        Number of independent curves to generate.
    seed:
        NumPy random seed.  Reusing the same seed and arguments reproduces
        exactly the same sampled parameters and curves.
    Q_sq_range, gamma_range, e_c_range:
        Inclusive parameter ranges ``(lower, upper)``.  Sampling from a
        continuous distribution makes inclusion of the upper endpoint
        immaterial.
    Lambda_QCD:
        Fixed QCD scale in GeV shared by all samples.

    Returns
    -------
    N_samples:
        Dipole amplitudes with shape ``(sample_count, *r.shape)``.  A Torch
        input produces a Torch output on the same device; other inputs
        produce a NumPy array.
    parameters:
        Dictionary containing the sampled ``Q_sq``, ``gamma`` and ``e_c``
        arrays, plus one ``Lambda_QCD`` value per sample.
    """

    if isinstance(sample_count, bool):
        raise ValueError("sample_count must be a positive integer")
    count = int(sample_count)
    if count != sample_count or count <= 0:
        raise ValueError("sample_count must be a positive integer")

    q_lower, q_upper = _validate_range("Q_sq_range", Q_sq_range)
    gamma_lower, gamma_upper = _validate_range(
        "gamma_range", gamma_range
    )
    ec_lower, ec_upper = _validate_range("e_c_range", e_c_range)

    Lambda_QCD = float(Lambda_QCD)
    if not math.isfinite(Lambda_QCD) or Lambda_QCD <= 0.0:
        raise ValueError("Lambda_QCD must be a finite positive number")

    rng = np.random.default_rng(seed)
    Q_sq = rng.uniform(q_lower, q_upper, size=count)
    gamma = rng.uniform(gamma_lower, gamma_upper, size=count)
    e_c = rng.uniform(ec_lower, ec_upper, size=count)

    curves = [
        MV_dipole(
            Q_sq=Q_sq[index],
            r=r,
            gamma=gamma[index],
            Lambda_QCD=Lambda_QCD,
            infrared_regulator=math.e * e_c[index],
        )
        for index in range(count)
    ]
    if isinstance(r, torch.Tensor):
        N_samples = torch.stack(curves, dim=0)
    else:
        N_samples = np.stack(curves, axis=0)

    parameters = {
        "Q_sq": Q_sq,
        "gamma": gamma,
        "e_c": e_c,
        "Lambda_QCD": np.full(count, Lambda_QCD, dtype=np.float64),
    }
    return N_samples, parameters


__all__ = ["MV_dipole", "random_MV_dipole"]
