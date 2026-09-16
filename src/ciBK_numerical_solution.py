"""Numerical collinearly improved BK evolution.

The solver is importable from notebooks and reads its initial dipole
amplitude from a table.  A table may contain additional columns; only the
first two columns, ``r`` and ``N(r)``, are used.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import interp1d


_SOURCE_DIR = Path(__file__).resolve().parent

DEFAULT_CONFIG: dict[str, Any] = {
    "C2": 0.9551012516021729,
    "Lambda_QCD": 0.2,
    "x0": 0.03,
    "A1": 11.0 / 12.0,
    "INV_2PI": 1.0 / (2.0 * math.pi),
    "Y_MIN": 0.0,
    "Y_MAX": 10.0,
    "NY": 201,
    "R_MIN": 1.0e-5,
    "R_MAX": 50.0,
    "NR": 200,
    "N_TH": 256,
    "N_XI": 256,
    "XI_L": 17.0,
    "XI0": 0.5,
    "R1_MIN": 1.0e-5,
    "R1_MAX": 100.0,
    "R_MAX_AS": 4.0,
    "ALPHA_FR": 0.7,
    "TINY": 1.0e-30,
    "DELTA_EPS": 1.0e-12,
    "EXP_CLIP": 80.0,
    "LOG_MIN_AS": 1.0e-6,
    "ic_type": "tabular",
    "input_file": str(_SOURCE_DIR / "data_tables" / "initial_N_NN.dat"),
    "output_file": str(_SOURCE_DIR / "data_tables" / "results_py.dat"),
    "device": None,
}


def make_default_config(**overrides: Any) -> dict[str, Any]:
    """Return an independent solver configuration with optional overrides."""

    config = DEFAULT_CONFIG.copy()
    config.update(overrides)
    return config


class ciBKSolver:
    """Solve the collinearly improved BK equation for one input table."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.cfg = make_default_config()
        if config is not None:
            self.cfg.update(config)

        requested_device = self.cfg.get("device")
        self.device = torch.device(
            requested_device
            if requested_device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dt = torch.float64

        if int(self.cfg["NR"]) < 2:
            raise ValueError("NR must be at least 2")
        if int(self.cfg["NY"]) < 2:
            raise ValueError("NY must be at least 2")
        if self.cfg["R_MIN"] <= 0 or self.cfg["R_MAX"] <= self.cfg["R_MIN"]:
            raise ValueError("R grid must satisfy 0 < R_MIN < R_MAX")

        th_x, th_w = np.polynomial.legendre.leggauss(self.cfg["N_TH"])
        th = th_x * math.pi + math.pi
        wth = th_w * math.pi
        self.theta = torch.tensor(th, dtype=self.dt, device=self.device)
        self.w_theta = torch.tensor(wth, dtype=self.dt, device=self.device)
        self.cos_theta = torch.cos(self.theta)

        xi_x, xi_w = np.polynomial.legendre.leggauss(self.cfg["N_XI"])
        self.x_std = torch.tensor(
            xi_x, dtype=self.dt, device=self.device
        )
        self.w_std = torch.tensor(
            xi_w, dtype=self.dt, device=self.device
        )

        self.seg_a = torch.tensor(
            [-self.cfg["XI_L"], -self.cfg["XI0"], self.cfg["XI0"]],
            dtype=self.dt,
            device=self.device,
        ).view(1, 3)
        self.seg_b = torch.tensor(
            [-self.cfg["XI0"], self.cfg["XI0"], self.cfg["XI_L"]],
            dtype=self.dt,
            device=self.device,
        ).view(1, 3)

        self.dY = (
            self.cfg["Y_MAX"] - self.cfg["Y_MIN"]
        ) / (self.cfg["NY"] - 1)
        self.Y_grid = torch.linspace(
            self.cfg["Y_MIN"],
            self.cfg["Y_MAX"],
            self.cfg["NY"],
            dtype=self.dt,
            device=self.device,
        )

        self.log_r_min = math.log(self.cfg["R_MIN"])
        self.log_r_max = math.log(self.cfg["R_MAX"])
        self.log_r_grid = torch.linspace(
            self.log_r_min,
            self.log_r_max,
            self.cfg["NR"],
            dtype=self.dt,
            device=self.device,
        )
        self.r_grid = torch.exp(self.log_r_grid)

        self.N_hist = torch.zeros(
            (1, 1, self.cfg["NY"], self.cfg["NR"]),
            dtype=self.dt,
            device=self.device,
        )

    def smooth_relu(
        self, x: torch.Tensor | float, eps: float = 1.0e-5
    ) -> torch.Tensor:
        return 0.5 * (x + torch.sqrt(x * x + eps))

    def alpha_s_run(
        self,
        r2: torch.Tensor,
        nf: int,
        lambda_nf: float,
        C2: float,
    ) -> torch.Tensor:
        Nc = 3
        mu0 = 7.349718419944326
        b_nf = (11 * Nc - 2 * nf) / (12 * math.pi)
        log_arg = 4.0 * C2 / (r2 * lambda_nf**2) + mu0
        log_val = torch.log(log_arg)
        log_val = torch.clamp(log_val, min=self.cfg["LOG_MIN_AS"])
        return 1.0 / (b_nf * log_val)

    def alpha_s_bar(self, r2: torch.Tensor) -> torch.Tensor:
        C2 = self.cfg["C2"]
        Nc = 3
        mc2 = 1.4**2
        mb2 = 4.18**2
        lambda3 = 0.14579305993907798
        lambda4 = 0.11982520378140203
        lambda5 = 0.08783932261469095
        Q2 = 4 * C2 / r2

        alpha3 = self.alpha_s_run(r2, nf=3, lambda_nf=lambda3, C2=C2)
        alpha4 = self.alpha_s_run(r2, nf=4, lambda_nf=lambda4, C2=C2)
        alpha5 = self.alpha_s_run(r2, nf=5, lambda_nf=lambda5, C2=C2)
        alpha_s = torch.where(
            Q2 < mc2,
            alpha3,
            torch.where(Q2 < mb2, alpha4, alpha5),
        )
        return alpha_s * Nc / math.pi

    def alpha_BLM(
        self,
        r_sq: torch.Tensor,
        r1_sq: torch.Tensor,
        r2_sq: torch.Tensor,
    ) -> torch.Tensor:
        eps = self.cfg["TINY"]
        term = 1.0 / (self.alpha_s_bar(r_sq) + eps)
        geom_factor = (r1_sq - r2_sq) / (r_sq + eps)
        a1 = self.alpha_s_bar(r1_sq)
        a2 = self.alpha_s_bar(r2_sq)
        coupling_diff = (a1 - a2) / (a1 * a2)
        inv_alpha = term + geom_factor * coupling_diff
        return 1.0 / (inv_alpha + eps)

    def build_xi_and_wxi(
        self, r_batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = r_batch.shape[0]
        r1_min = torch.tensor(
            self.cfg["R1_MIN"], dtype=self.dt, device=self.device
        )
        r1_max = torch.tensor(
            self.cfg["R1_MAX"], dtype=self.dt, device=self.device
        )

        xi_min = torch.log(r1_min / (r_batch + self.cfg["TINY"]))
        xi_max = torch.log(r1_max / (r_batch + self.cfg["TINY"]))
        xi_min = torch.clamp(
            xi_min, min=-self.cfg["XI_L"], max=self.cfg["XI_L"]
        )
        xi_max = torch.clamp(
            xi_max, min=-self.cfg["XI_L"], max=self.cfg["XI_L"]
        )

        lo = torch.maximum(xi_min, self.seg_a)
        hi = torch.minimum(xi_max, self.seg_b)
        length = torch.clamp(hi - lo, min=0.0)

        x = self.x_std.view(1, 1, self.cfg["N_XI"])
        w = self.w_std.view(1, 1, self.cfg["N_XI"])
        length_3d = length.view(batch_size, 3, 1)
        midpoint = (hi + lo).view(batch_size, 3, 1)

        xi_segment = 0.5 * length_3d * x + 0.5 * midpoint
        wxi_segment = 0.5 * length_3d * w
        xi = xi_segment.reshape(batch_size, 3 * self.cfg["N_XI"])
        wxi = wxi_segment.reshape(batch_size, 3 * self.cfg["N_XI"])
        return xi, wxi

    def interp_history(
        self,
        r_target: torch.Tensor,
        Y_target: torch.Tensor,
        current_iY: int,
    ) -> torch.Tensor:
        Y_max_valid = current_iY * self.dY
        Y_target_clamped = torch.clamp(
            Y_target, min=0.0, max=Y_max_valid
        )

        log_r_target = torch.log(
            r_target.clamp_min(self.cfg["TINY"])
        )
        x_norm = (
            2.0
            * (log_r_target - self.log_r_min)
            / (self.log_r_max - self.log_r_min)
            - 1.0
        )
        y_norm = 2.0 * (Y_target_clamped / self.cfg["Y_MAX"]) - 1.0

        original_shape = r_target.shape
        grid = torch.stack(
            [x_norm.reshape(-1), y_norm.reshape(-1)], dim=-1
        ).view(1, 1, r_target.numel(), 2)
        sampled = F.grid_sample(
            self.N_hist,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.view(original_shape)

    def interp1d_r(
        self, r_target: torch.Tensor, N_1d: torch.Tensor
    ) -> torch.Tensor:
        log_r_target = torch.log(
            r_target.clamp_min(self.cfg["TINY"])
        )
        x_norm = (
            2.0
            * (log_r_target - self.log_r_min)
            / (self.log_r_max - self.log_r_min)
            - 1.0
        )
        y_norm = torch.zeros_like(x_norm)

        grid = torch.stack(
            [x_norm.reshape(-1), y_norm.reshape(-1)], dim=-1
        ).view(1, 1, r_target.numel(), 2)
        N_image = N_1d.view(1, 1, 1, -1)
        sampled = F.grid_sample(
            N_image,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.view(r_target.shape)

    def get_N_stage(
        self,
        r_target: torch.Tensor,
        Y_target: torch.Tensor,
        Y_eval: float,
        current_iY: int,
        N_local: torch.Tensor,
    ) -> torch.Tensor:
        Y_n = current_iY * self.dY
        N_hist_value = self.interp_history(
            r_target, Y_target, current_iY
        )
        N_local_value = self.interp1d_r(r_target, N_local)

        if Y_eval > Y_n:
            alpha = (Y_target - Y_n) / (Y_eval - Y_n)
            alpha = torch.clamp(alpha, min=0.0, max=1.0)
        else:
            alpha = torch.zeros_like(Y_target)
        return (1.0 - alpha) * N_hist_value + alpha * N_local_value

    def calc_rhs(
        self,
        r_batch: torch.Tensor,
        Y_eval: float,
        N_local: torch.Tensor,
        current_iY: int,
    ) -> torch.Tensor:
        batch_size = r_batch.shape[0]
        theta_count = self.cfg["N_TH"]
        xi_count = 3 * self.cfg["N_XI"]

        xi, wxi = self.build_xi_and_wxi(r_batch)
        r1 = r_batch * torch.exp(xi)
        r1_sq = r1 * r1

        r_3d = r_batch.view(batch_size, 1, 1)
        r_sq_3d = r_3d * r_3d
        r1_3d = r1.view(batch_size, xi_count, 1)
        r1_sq_3d = r1_sq.view(batch_size, xi_count, 1)
        cos_theta = self.cos_theta.view(1, 1, theta_count)

        r2_sq = torch.clamp(
            r_sq_3d
            + r1_sq_3d
            - 2.0 * r_3d * r1_3d * cos_theta,
            min=1.0e-12,
        )
        r2 = torch.sqrt(r2_sq)

        log_r = torch.log(
            r_batch.clamp_min(self.cfg["DELTA_EPS"])
        )
        log_r1 = torch.log(r1.clamp_min(self.cfg["DELTA_EPS"]))
        delta1_bn = torch.relu(2.0 * (log_r - log_r1))
        delta2 = torch.relu(
            2.0
            * (
                log_r.view(batch_size, 1, 1)
                - torch.log(r2.clamp_min(self.cfg["DELTA_EPS"]))
            )
        )

        Y1 = self.smooth_relu(Y_eval - delta1_bn)
        Y2 = self.smooth_relu(Y_eval - delta2)

        N1 = self.get_N_stage(r1, Y1, Y_eval, current_iY, N_local)
        N1 = N1.view(batch_size, xi_count, 1).expand(
            batch_size, xi_count, theta_count
        )
        N2 = self.get_N_stage(r2, Y2, Y_eval, current_iY, N_local)
        N0 = N_local.view(batch_size, 1, 1).expand(
            batch_size, xi_count, theta_count
        )

        kernel_conformal = r_sq_3d / (r1_sq_3d * r2_sq)
        min_daughter = torch.min(r1_sq_3d, r2_sq)
        ratio = r_sq_3d / min_daughter

        alpha_blm = self.alpha_BLM(r_sq_3d, r1_sq_3d, r2_sq)
        exponent = alpha_blm * self.cfg["A1"]
        log_ratio = torch.log(ratio)
        sign = torch.where(
            ratio > 1.0,
            -torch.ones_like(ratio),
            torch.ones_like(ratio),
        )
        ci_factor = torch.exp(
            torch.clamp(
                sign * exponent * log_ratio,
                -self.cfg["EXP_CLIP"],
                self.cfg["EXP_CLIP"],
            )
        )
        kernel = (
            alpha_blm
            * kernel_conformal
            * ci_factor
            * self.cfg["INV_2PI"]
        )

        measure = (
            r1_sq_3d
            * wxi.view(batch_size, xi_count, 1)
            * self.w_theta.view(1, 1, theta_count)
        )
        integrand = kernel * (N1 + N2 - N0 - N1 * N2) * measure
        return integrand.sum(dim=(1, 2)).view(batch_size, 1)

    def _load_tabular_initial_condition(self) -> np.ndarray:
        """Read and interpolate columns ``r`` and ``N(r)`` from a table."""

        file_path = Path(self.cfg["input_file"]).expanduser()
        if not file_path.is_file():
            raise FileNotFoundError(
                f"找不到初始条件文件: {file_path.resolve()}"
            )

        try:
            data = np.loadtxt(file_path, comments="#", ndmin=2)
        except ValueError as error:
            raise ValueError(
                f"无法读取初始条件表格 {file_path}: {error}"
            ) from error
        if data.shape[0] < 2 or data.shape[1] < 2:
            raise ValueError(
                f"初始条件表格至少需要两行、两列 (r, N)，实际形状为 "
                f"{data.shape}"
            )

        r_data = np.asarray(data[:, 0], dtype=np.float64)
        N_data = np.asarray(data[:, 1], dtype=np.float64)
        if np.any(~np.isfinite(r_data)) or np.any(r_data <= 0.0):
            raise ValueError("初始条件表格第一列 r 必须全部有限且大于 0")
        if np.any(~np.isfinite(N_data)):
            raise ValueError("初始条件表格第二列 N(r) 必须全部有限")

        order = np.argsort(r_data)
        r_data = r_data[order]
        N_data = N_data[order]
        if np.any(np.diff(r_data) <= 0.0):
            raise ValueError("初始条件表格中的 r 不能重复")

        r_grid = self.r_grid.detach().cpu().numpy()
        interpolator = interp1d(
            np.log(r_data),
            N_data,
            kind="linear",
            bounds_error=False,
            fill_value=(N_data[0], N_data[-1]),
        )
        print(f">>> 读取初始条件表格: {file_path.resolve()}")
        print(
            f">>> 使用第 1 列 r 和第 2 列 N(r)，共 {r_data.size} 个输入点"
        )
        return np.asarray(interpolator(np.log(r_grid)), dtype=np.float64)

    def set_initial_condition(self) -> torch.Tensor:
        """Load the configured initial condition onto the solver grid."""

        initial_condition_type = self.cfg["ic_type"]
        print(f">>> 加载初始条件: {initial_condition_type}")

        if initial_condition_type == "tabular":
            N_initial = self._load_tabular_initial_condition()
        elif initial_condition_type == "analytical":
            r_grid = self.r_grid.detach().cpu().numpy()
            Q_sq = float(self.cfg.get("Q_sq", 0.60768))
            gamma = float(self.cfg.get("gamma", 1.0))
            e_c = float(self.cfg.get("e_c", 1.0))
            log_argument = (
                1.0
                / (r_grid * self.cfg["Lambda_QCD"] + self.cfg["TINY"])
                + math.e * e_c
            )
            exponent = (
                -np.power(r_grid**2 * Q_sq, gamma)
                * np.log(log_argument)
                / 4.0
            )
            N_initial = 1.0 - np.exp(exponent)
        else:
            raise ValueError(
                "ic_type must be either 'tabular' or 'analytical'"
            )

        N_initial_tensor = torch.as_tensor(
            N_initial, dtype=self.dt, device=self.device
        ).clamp_(min=0.0, max=1.0)
        self.N_hist[0, 0, 0, :] = N_initial_tensor
        return N_initial_tensor

    def evolve(self) -> torch.Tensor:
        """Run the RK4 evolution and write a four-column output table."""

        N_current = self.set_initial_condition().view(-1, 1)
        r_batch = self.r_grid.view(-1, 1)
        output_path = Path(self.cfg["output_file"]).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(
            f">>> 启动 RK4 并行演化引擎 (FP64, device={self.device})..."
        )
        start_time = time.time()

        with output_path.open("w", encoding="utf-8") as output:
            output.write("# Y\txB\tr[GeV^-1]\tN(r,Y)\n")

            x_initial = self.cfg["x0"]
            for radius_index in range(self.cfg["NR"]):
                output.write(
                    f"0.0000\t{x_initial:.15e}\t"
                    f"{r_batch[radius_index].item():.15e}\t"
                    f"{N_current[radius_index].item():.15e}\n"
                )

            for rapidity_index in range(1, self.cfg["NY"]):
                Y_current = self.Y_grid[rapidity_index - 1].item()
                history_index = rapidity_index - 1

                k1 = self.calc_rhs(
                    r_batch,
                    Y_current,
                    N_current,
                    current_iY=history_index,
                )
                N_k2 = N_current + 0.5 * self.dY * k1
                k2 = self.calc_rhs(
                    r_batch,
                    Y_current + 0.5 * self.dY,
                    N_k2,
                    current_iY=history_index,
                )
                N_k3 = N_current + 0.5 * self.dY * k2
                k3 = self.calc_rhs(
                    r_batch,
                    Y_current + 0.5 * self.dY,
                    N_k3,
                    current_iY=history_index,
                )
                N_k4 = N_current + self.dY * k3
                k4 = self.calc_rhs(
                    r_batch,
                    Y_current + self.dY,
                    N_k4,
                    current_iY=history_index,
                )

                N_next = N_current + (self.dY / 6.0) * (
                    k1 + 2.0 * k2 + 2.0 * k3 + k4
                )
                N_next = torch.clamp(N_next, min=0.0, max=1.0)
                self.N_hist[0, 0, rapidity_index, :] = N_next.view(-1)
                N_current = N_next

                Y_new = self.Y_grid[rapidity_index].item()
                x_new = self.cfg["x0"] * math.exp(-Y_new)
                for radius_index in range(self.cfg["NR"]):
                    output.write(
                        f"{Y_new:.15e}\t{x_new:.15e}\t"
                        f"{r_batch[radius_index].item():.15e}\t"
                        f"{N_current[radius_index].item():.15e}\n"
                    )

                if (
                    rapidity_index % 10 == 0
                    or rapidity_index == self.cfg["NY"] - 1
                ):
                    elapsed = time.time() - start_time
                    print(
                        f"[{elapsed:.2f}s] 已演化至 Y = {Y_new:.2f} / "
                        f"{self.cfg['Y_MAX']}"
                    )

        print(f">>> 演化完成，结果已保存至 {output_path.resolve()}")
        return self.N_hist


__all__ = ["DEFAULT_CONFIG", "make_default_config", "ciBKSolver"]


if __name__ == "__main__":
    solver = ciBKSolver()
    print(f">>> 检测到设备: {solver.device}, 浮点精度: {solver.dt}")
    solver.evolve()
