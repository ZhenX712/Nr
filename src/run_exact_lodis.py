import numpy as np
from scipy.special import kv

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import RegularGridInterpolator
from functools import lru_cache

alpha_em = 1.0 / 137.036

Rp_fm = 0.870

fm_to_GeV_inv = 5.06773
Rp = Rp_fm * fm_to_GeV_inv

sigma0 = 2.0 * np.pi * Rp**2

# def Psi_L_sq(r,Q_sq,z,m_f,e_q,N_c):

#   epsilon = np.sqrt(z * (1 - z) * Q_sq + m_f**2)
#   x = epsilon * r
#   K_0 = kv(0, x)**2
#   z_term = z**2 * (1-z)**2
#   first_term = (8 * N_c * alpha_em * e_q**2)/(np.pi)

#   result_L = first_term * Q_sq * z_term * K_0

#   return result_L

# def Psi_T_sq(r,Q_sq,z,m_f,e_q,N_c):

#   epsilon = np.sqrt(z * (1 - z) * Q_sq + m_f**2)
#   x = epsilon * r
#   K_0 = kv(0, x)**2
#   K_1= kv(1, x)**2
#   z_term = z**2 + (1-z)**2
#   first_term = (2 * N_c * alpha_em * e_q**2)/(np.pi)

#   result_T = first_term * (z_term * epsilon**2 * K_1 + m_f**2 * K_0)

#   return result_T



def build_N_interpolator(data):

    r_data = data[:, 2]
    x_data = data[:, 1]
    N_data = data[:, 3]

    r_grid = np.unique(r_data)

    # 保留文件中 xB 的原始分块顺序
    nr = len(r_grid)
    x_grid = x_data[::nr]

    N_grid = N_data.reshape(len(x_grid), nr)

    # 检查 x_grid 与 N_grid 行顺序是否一致
    if not np.allclose(x_grid, x_data[::nr]):
        raise ValueError("x_grid 与 N_grid 顺序不一致")

    N_function = RegularGridInterpolator(
        (np.log(x_grid), np.log(r_grid)),
        N_grid,
        bounds_error=True
    )

    return r_grid, x_grid, N_function

def get_N(r, xB, N_function):
  r = np.atleast_1d(r)

  points = np.column_stack([
      np.full(r.size, np.log(xB)),
      np.log(r)
  ])

  return N_function(points)

@lru_cache(maxsize=None)
def gauss_legendre(n, a, b):
    """Generate and cache Gauss-Legendre nodes and weights."""

    t, w = leggauss(n)

    x = 0.5 * (b - a) * t + 0.5 * (a + b)
    wx = 0.5 * (b - a) * w

    return x, wx

@lru_cache(maxsize=None)
def build_photon_kernels(
    Q_sq,
    r_min,
    r_max,
    nr,
    nz,
    contribution="total",
):
    """Precompute total or charm photon kernels for fixed Q2 and r range."""

    if contribution not in {"total", "charm"}:
        raise ValueError(
            "contribution must be either 'total' or 'charm', "
            f"got {contribution!r}"
        )

    u, wu = gauss_legendre(
        nr,
        np.log(r_min),
        np.log(r_max),
    )

    r = np.exp(u)

    z, wz = gauss_legendre(
        nz,
        0.0,
        1.0,
    )

    R = r[:, None]
    Z = z[None, :]

    N_c = 3

    # Combine u, d, and s because their masses are equal.
    sectors = [
        {
            "name": "light",
            "mass": 0.14,
            "charge_squared": (
                (2.0 / 3.0) ** 2
                + (-1.0 / 3.0) ** 2
                + (-1.0 / 3.0) ** 2
            ),
        },
        {
            "name": "charm",
            "mass": 1.4,
            "charge_squared": (
                2.0 / 3.0
            ) ** 2,
        },
    ]

    if contribution == "charm":
        sectors = [
            sector
            for sector in sectors
            if sector["name"] == "charm"
        ]

    kernel_data = []

    for sector in sectors:
        mass = sector["mass"]
        charge_squared = sector[
            "charge_squared"
        ]

        epsilon_squared = (
            Z * (1.0 - Z) * Q_sq
            + mass**2
        )

        epsilon = np.sqrt(epsilon_squared)
        argument = epsilon * R

        K0_squared = kv(0, argument) ** 2
        K1_squared = kv(1, argument) ** 2

        longitudinal_factor = (
            8.0
            * N_c
            * alpha_em
            * charge_squared
            / np.pi
        )

        transverse_factor = (
            2.0
            * N_c
            * alpha_em
            * charge_squared
            / np.pi
        )

        psi_L_squared = (
            longitudinal_factor
            * Q_sq
            * Z**2
            * (1.0 - Z)**2
            * K0_squared
        )

        psi_T_squared = transverse_factor * (
            (
                Z**2
                + (1.0 - Z)**2
            )
            * epsilon_squared
            * K1_squared
            + mass**2 * K0_squared
        )

        radial_measure = 0.5 * R**2

        kernel_T = np.sum(
            wz[None, :]
            * radial_measure
            * psi_T_squared,
            axis=1,
        )

        kernel_L = np.sum(
            wz[None, :]
            * radial_measure
            * psi_L_squared,
            axis=1,
        )

        kernel_data.append(
            {
                "name": sector["name"],
                "mass": mass,
                "kernel_T": kernel_T,
                "kernel_L": kernel_L,
            }
        )

    return {
        "r": r,
        "wu": wu,
        "sectors": kernel_data,
    }

def struc_fun_cal(
    xB,
    Q_sq,
    r_grid,
    N_function,
    nr,
    nz,
    contribution="total",
):
    """Calculate total or charm F2 and FL using cached photon kernels."""

    precomputed = build_photon_kernels(
        Q_sq=float(Q_sq),
        r_min=float(r_grid[0]),
        r_max=float(r_grid[-1]),
        nr=nr,
        nz=nz,
        contribution=contribution,
    )

    r = precomputed["r"]
    wu = precomputed["wu"]

    sigma_integral_T = 0.0
    sigma_integral_L = 0.0

    for sector in precomputed["sectors"]:
        mass = sector["mass"]

        shifted_xB = xB * (
            1.0
            + 4.0 * mass**2 / Q_sq
        )

        N_values = get_N(
            r=r,
            xB=shifted_xB,
            N_function=N_function,
        )

        sigma_integral_T += np.dot(
            wu,
            sector["kernel_T"] * N_values,
        )

        sigma_integral_L += np.dot(
            wu,
            sector["kernel_L"] * N_values,
        )

    factor = (
        Q_sq
        / (4.0 * np.pi**2 * alpha_em)
    )

    structure_function_2 = (
        factor
        * sigma0
        * (
            sigma_integral_T
            + sigma_integral_L
        )
    )

    structure_function_L = (
        factor
        * sigma0
        * sigma_integral_L
    )

    return (
        structure_function_2,
        structure_function_L,
    )


def exact_lodis(
    xB,
    Q_sq,
    s,
    r_grid,
    N_function,
    nr,
    nz,
    contribution="total",
):
    """Calculate the total or charm reduced cross section."""

    y = Q_sq / (s * xB)

    fun_2, fun_L = struc_fun_cal(
        xB=xB,
        Q_sq=Q_sq,
        r_grid=r_grid,
        N_function=N_function,
        nr=nr,
        nz=nz,
        contribution=contribution,
    )

    result = fun_2 - y**2 / (1 + (1 - y)**2) * fun_L

    return result



# results = []

# for xB_value in x_grid:
    
#     value = exact_lodis(xB_value, Q_sq=2.7, s=318**2)

#     results.append(value) 

# results = np.array(results)

# print(results)   
# print(sigma0)   
