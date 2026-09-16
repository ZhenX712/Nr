"""Direct-N residual inverse: log-sigma MSE and soft physics constraints."""

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .inverse_interpolation import EmulatorInterpolation


GAMMA_MIN = 0.5
GAMMA_MAX = 1.0
SMALL_R_MAX = 0.01
INVERSE_CHECKPOINT_FORMAT_VERSION = 1
MONOTONIC_LOSS_DEFINITION = "mean_relu_dgamma_dlogr_squared"


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.l1 = nn.Linear(channels, channels)
        self.l2 = nn.Linear(channels, channels)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, values):
        return values + self.alpha * self.l2(F.softplus(self.l1(values)))


class DipoleAmplitudeNetwork(nn.Module):
    """Map log(r) directly to 0 < N(r) < 1."""

    def __init__(
        self,
        *,
        small_r_max=SMALL_R_MAX,
        saturation_radius=50.0,
    ):
        super().__init__()
        self.input_layer1 = nn.Linear(1, 16)
        self.hidden_layers0 = nn.Linear(16, 32)
        self.hidden_layers1 = ResidualBlock(32)
        self.hidden_layers2 = ResidualBlock(32)
        self.hidden_layers3 = ResidualBlock(32)
        self.hidden_layers4 = ResidualBlock(32)
        self.hidden_layers5 = ResidualBlock(32)
        self.hidden_layers6 = ResidualBlock(32)
        self.hidden_layers7 = ResidualBlock(32)
        self.hidden_layers8 = nn.Linear(32, 16)
        self.output_layer = nn.Linear(16, 1)

        self.small_r_max = float(small_r_max)
        self.saturation_radius = float(saturation_radius)

        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        for layer in self.modules():
            if isinstance(layer, ResidualBlock):
                nn.init.zeros_(layer.l2.weight)
                nn.init.zeros_(layer.l2.bias)
                with torch.no_grad():
                    layer.alpha.fill_(0.05)
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=1.0e-3)
        nn.init.constant_(self.output_layer.bias, -2.0)

    def _check_grid(self, r_grid, minimum_points=1):
        parameter = next(self.parameters())
        r_grid = torch.as_tensor(
            r_grid, dtype=parameter.dtype, device=parameter.device
        )
        valid = (
            r_grid.ndim == 1
            and r_grid.numel() >= minimum_points
            and bool(torch.isfinite(r_grid).all())
            and bool((r_grid > 0.0).all())
        )
        if valid and r_grid.numel() > 1:
            valid = bool((torch.diff(r_grid) > 0.0).all())
        if not valid:
            raise ValueError("r_grid must be finite, positive, and increasing")
        return r_grid

    def _amplitude(self, r_grid):
        values = F.softplus(self.input_layer1(torch.log(r_grid)[:, None]))
        values = F.softplus(self.hidden_layers0(values))
        values = F.softplus(self.hidden_layers1(values))
        values = F.softplus(self.hidden_layers2(values))
        values = F.softplus(self.hidden_layers3(values))
        values = F.softplus(self.hidden_layers4(values))
        values = F.softplus(self.hidden_layers5(values))
        values = F.softplus(self.hidden_layers6(values))
        values = F.softplus(self.hidden_layers7(values))
        values = F.softplus(self.hidden_layers8(values))
        amplitude = torch.sigmoid(self.output_layer(values))
        return amplitude.clamp_min(torch.finfo(amplitude.dtype).tiny).T

    def forward(self, r_grid):
        return self._amplitude(self._check_grid(r_grid))

    def _gamma_faces(self, r_grid, amplitude):
        gamma = torch.diff(torch.log(amplitude[0])) / torch.diff(
            2.0 * torch.log(r_grid)
        )
        r_faces = torch.sqrt(r_grid[:-1] * r_grid[1:])
        return r_faces, gamma

    def gamma_faces(self, r_grid, amplitude=None):
        r_grid = self._check_grid(r_grid, minimum_points=2)
        amplitude = self._amplitude(r_grid) if amplitude is None else amplitude
        return self._gamma_faces(r_grid, amplitude)

    def _physics_terms(self, r_grid, amplitude, boundary_amplitude):
        r_faces, gamma = self._gamma_faces(r_grid, amplitude)
        if gamma.numel() < 2:
            raise ValueError("At least three r points are required for physics loss")
        small_r_gamma = gamma[r_faces < self.small_r_max]
        if small_r_gamma.numel() == 0:
            raise ValueError("No gamma faces in the small-r region")

        lower_violation = F.relu(GAMMA_MIN - small_r_gamma)
        upper_violation = F.relu(gamma - GAMMA_MAX)
        # Penalize the upward slope, not a grid-spacing-dependent increment.
        monotonic_violation = F.relu(
            torch.diff(gamma) / torch.diff(torch.log(r_faces))
        )

        # Squaring the one-sided violations makes their gradient continuous
        # when a constraint switches between active and inactive.  This avoids
        # repeatedly kicking the sigma fit away from a nearly converged point.
        return {
            "gamma_lower_small_r": lower_violation.square().mean(),
            "gamma_upper": upper_violation.square().mean(),
            "gamma_nonincreasing": monotonic_violation.square().mean(),
            "boundary": (boundary_amplitude - 1.0).square(),
        }


class FrozenEmulator(EmulatorInterpolation, nn.Module):
    """Frozen log(N) -> raw-sigma emulator."""

    def __init__(self, bundle):
        super().__init__()
        expected = ("log", "identity", "softplus_positive")
        actual = tuple(
            bundle.get(key)
            for key in ("input_transform", "target_transform", "output_constraint")
        )
        if actual != expected:
            raise ValueError("Checkpoint must map log(N) to positive raw sigma")

        self.emulator = bundle["model"].eval()
        self.emulator.requires_grad_(False)
        checkpoint = bundle["checkpoint"]
        reference = next(self.emulator.parameters())
        self.register_buffer(
            "r_grid",
            torch.as_tensor(
                checkpoint["r_grid"],
                dtype=reference.dtype,
                device=reference.device,
            ),
        )
        self.input_size = int(checkpoint["input_size"])
        self.output_size = int(checkpoint["output_size"])

        self._init_interpolation(bundle)

    def _predict(self, amplitude):
        return self.emulator(torch.log(amplitude))

    def forward(self, amplitude):
        amplitude = torch.as_tensor(
            amplitude, dtype=self.r_grid.dtype, device=self.r_grid.device
        )
        if amplitude.ndim == 1:
            amplitude = amplitude[None, :]
        if amplitude.ndim != 2 or amplitude.shape[1] != self.input_size:
            raise ValueError(f"amplitude must have {self.input_size} columns")
        return self._predict(amplitude)


    def train(self, mode=True):
        super().train(False)
        self.emulator.eval()
        return self


def prepare_target(sigma_target, device=None, *, dtype=torch.float32):
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Target dtype must be float32 or float64")
    target = torch.as_tensor(sigma_target, dtype=dtype, device=device)
    if (
        target.ndim != 1
        or target.numel() == 0
        or not bool(torch.isfinite(target).all() & (target > 0).all())
    ):
        raise ValueError("sigma_target must be a positive 1D array")
    return target[None, :]


def _learning_rate(step, total, peak, warmup, start_factor, minimum):
    if step >= total:
        return minimum
    if warmup and step <= warmup:
        fraction = 1.0 if warmup == 1 else (step - 1) / (warmup - 1)
        return peak * (start_factor + fraction * (1.0 - start_factor))
    if total == 1:
        return peak
    fraction = (step - warmup) / (total - warmup) if warmup else (step - 1) / (total - 1)
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * fraction))


def fit_inverse(
    model,
    frozen_emulator,
    target=None,
    *,
    interpolation_matrix=None,
    physics_points=None,
    training_phase="sigma+physics",
    learning_rate=1.0e-3,
    weight_decay=1.0e-4,
    lbfgs_final_steps=1000,
    lbfgs_learning_rate=0.1,
    lbfgs_history_size=100,
    lbfgs_max_iter=1,
    lbfgs_max_eval=4,
    lbfgs_line_search_fn="strong_wolfe",
    number_steps=4000,
    schedule_steps=None,
    warmup_steps=500,
    warmup_start_factor=0.1,
    minimum_learning_rate=1.0e-7,
    max_gradient_norm=1.0,
    print_every=500,
    gamma_weight=1.0,
    gamma_monotonic_weight=1.0,
    boundary_weight=1.0,
):
    """Run one physics-only or sigma+physics stage.

    The default schedule uses AdamW first, then switches to L-BFGS for the
    final ``lbfgs_final_steps`` outer iterations.
    ``physics_points`` optionally densifies only the log-r physics grid;
    None keeps the original grid. The emulator input grid never changes.

    ``number_steps=0`` is a supported no-op stage.  The returned result then
    describes the supplied model before optimization and contains empty trace
    arrays.  This makes it possible to disable physics pretraining without
    special-casing the following sigma+physics stage.
    """

    if training_phase not in {"physics", "sigma+physics"}:
        raise ValueError("training_phase must be 'physics' or 'sigma+physics'")
    use_emulator = training_phase == "sigma+physics"
    number_steps = int(number_steps)
    schedule_steps = max(number_steps, 1) if schedule_steps is None else int(schedule_steps)
    warmup_steps, print_every = int(warmup_steps), int(print_every)
    lbfgs_final_steps = int(lbfgs_final_steps)
    lbfgs_history_size = int(lbfgs_history_size)
    lbfgs_max_iter = int(lbfgs_max_iter)
    lbfgs_max_eval = int(lbfgs_max_eval)
    lbfgs_steps = min(max(lbfgs_final_steps, 0), number_steps)
    adam_steps = number_steps - lbfgs_steps
    if (
        number_steps < 0
        or schedule_steps < 1
        or (number_steps > 0 and not 0 <= warmup_steps < schedule_steps)
        or lbfgs_final_steps < 0
        or lbfgs_history_size <= 0
        or lbfgs_learning_rate <= 0.0
        or lbfgs_max_iter <= 0
        or lbfgs_max_eval <= 0
    ):
        raise ValueError("Invalid training steps or L-BFGS settings")

    r_grid = frozen_emulator.r_grid
    # Never silently downgrade an explicitly double-precision inverse model.
    if any(p.dtype == torch.float64 for p in model.parameters()) and r_grid.dtype != torch.float64:
        raise TypeError(
            f"FP64 inverse model received emulator r_grid dtype={r_grid.dtype}. "
            "Recreate the frozen emulator in float64 before starting training."
        )
    model = model.to(device=r_grid.device, dtype=r_grid.dtype)
    r_grid = model._check_grid(r_grid, minimum_points=3)
    frozen_emulator.eval()
    if use_emulator:
        if target is None:
            raise ValueError("target is required for sigma+physics training")
        if interpolation_matrix is not None:
            interpolation_matrix = (
                frozen_emulator._validated_interpolation_matrix(
                    interpolation_matrix
                )
            )
        target = torch.as_tensor(target, dtype=r_grid.dtype, device=r_grid.device)


    physics_r = r_grid
    if physics_points is not None:
        if int(physics_points) != physics_points or physics_points < 3:
            raise ValueError("physics_points must be an integer >= 3 or None")
        physics_r = torch.linspace(
            r_grid[0].log(), r_grid[-1].log(), int(physics_points),
            device=r_grid.device, dtype=r_grid.dtype,
        ).exp()

    boundary_r = r_grid.new_tensor([model.saturation_radius])
    if not bool((r_grid[0] < boundary_r[0]) & (boundary_r[0] < r_grid[-1])):
        raise ValueError("saturation_radius must lie inside r_grid")
    boundary_index = int(torch.searchsorted(physics_r, boundary_r).item())
    boundary_on_grid = bool(
        torch.isclose(physics_r[boundary_index], boundary_r[0], rtol=1.0e-6, atol=0.0)
    )
    if not boundary_on_grid:
        physics_r = torch.cat(
            (physics_r[:boundary_index], boundary_r, physics_r[boundary_index:])
        )
    physics_weights = {
        "gamma_lower_small_r": float(gamma_weight),
        "gamma_upper": float(gamma_weight),
        "gamma_nonincreasing": float(gamma_monotonic_weight),
        "boundary": float(boundary_weight),
    }

    def calculate():
        physics_N = model._amplitude(physics_r)
        boundary_N = physics_N[0, boundary_index]
        amplitude = model._amplitude(r_grid)  # Original emulator nodes only.
        terms = model._physics_terms(physics_r, physics_N, boundary_N)
        physics_loss = sum(physics_weights[name] * terms[name] for name in physics_weights)
        if use_emulator:
            full_prediction = frozen_emulator._predict(amplitude)
            prediction = (
                full_prediction
                if interpolation_matrix is None
                else torch.exp(torch.log(full_prediction) @ interpolation_matrix.T)
            )
        else:
            prediction = None
        sigma_loss = (
            ((torch.log(prediction) - torch.log(target))).square().mean()
            if use_emulator
            else physics_loss.new_zeros(())
        )
        return {
            "total": sigma_loss + physics_loss,
            "sigma": sigma_loss,
            "physics": physics_loss,
            "terms": terms,
            "amplitude": amplitude,
            "physics_N": physics_N,
            "boundary_N": boundary_N,
            "prediction": prediction,
        }

    adam_optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    lbfgs_optimizer = (
        torch.optim.LBFGS(
            model.parameters(),
            lr=float(lbfgs_learning_rate),
            history_size=lbfgs_history_size,
            max_iter=lbfgs_max_iter,
            max_eval=lbfgs_max_eval,
            line_search_fn=lbfgs_line_search_fn,
        )
        if lbfgs_steps
        else None
    )
    trace = {name: [] for name in ("total", "sigma", "physics", "gradient", "lr")}
    trace["optimizer"] = []

    model.eval()
    with torch.no_grad():
        current = calculate()

    for step in range(1, number_steps + 1):
        using_lbfgs = step > adam_steps

        if using_lbfgs:
            optimizer_name = "LBFGS"
            rate = float(lbfgs_learning_rate)
            last_gradient = None

            def closure():
                nonlocal last_gradient
                model.train()
                lbfgs_optimizer.zero_grad(set_to_none=True)

                loss = calculate()["total"]
                loss.backward()

                with torch.no_grad():
                    grad_sq = sum(
                        p.grad.detach().pow(2).sum()
                        for p in model.parameters()
                        if p.grad is not None
                    )
                    last_gradient = grad_sq.sqrt()

                return loss

            lbfgs_optimizer.step(closure)
            gradient = (
                torch.tensor(0.0, dtype=r_grid.dtype, device=r_grid.device)
                if last_gradient is None
                else last_gradient
            )
        else:
            optimizer_name = "AdamW"
            rate = _learning_rate(
                step,
                schedule_steps,
                float(learning_rate),
                warmup_steps,
                float(warmup_start_factor),
                float(minimum_learning_rate),
            )
            adam_optimizer.param_groups[0]["lr"] = rate
            model.train()
            adam_optimizer.zero_grad(set_to_none=True)
            calculate()["total"].backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_gradient_norm, error_if_nonfinite=True
            )
            adam_optimizer.step()

        model.eval()
        with torch.no_grad():
            current = calculate()
        if not bool(torch.isfinite(current["total"])):
            raise FloatingPointError("Non-finite inverse loss")
        for name in ("total", "sigma", "physics"):
            trace[name].append(float(current[name]))
        trace["gradient"].append(float(gradient))
        trace["lr"].append(rate)
        trace["optimizer"].append(optimizer_name)

        if print_every and (step == 1 or step == number_steps or step % print_every == 0):
            sigma_text = f"{float(current['sigma']):.6e}" if use_emulator else "off"
            print(
                f"Step {step:5d}/{number_steps} | phase={training_phase} | "
                f"optimizer={optimizer_name} | "
                f"total={float(current['total']):.6e} | "
                f"log-sigma-MSE={sigma_text} | "
                f"physics={float(current['physics']):.6e} | "
                f"LR={rate:.3e} | grad={float(gradient):.3e}"
            )

    final = current
    r_faces, gamma = model._gamma_faces(physics_r, final["physics_N"])
    small_gamma = gamma[r_faces < model.small_r_max]
    gamma_increase = torch.diff(gamma)
    final_terms = {name: float(value) for name, value in final["terms"].items()}
    prediction = final["prediction"]

    return {
        "model": model,
        "r_grid": r_grid.cpu().numpy(),
        "physics_r_grid": physics_r.cpu().numpy(),
        "N_values": final["amplitude"][0].cpu().numpy(),
        "sigma_prediction": None if prediction is None else prediction[0].cpu().numpy(),
        "gamma_face_r": r_faces.cpu().numpy(),
        "gamma_face_values": gamma.cpu().numpy(),
        "history": trace["total"],
        "sigma_loss_history": trace["sigma"],
        "physics_loss_history": trace["physics"],
        "preclip_gradient_norm_history": trace["gradient"],
        "learning_rate_history": trace["lr"],
        "optimizer_active_history": trace["optimizer"],
        "emulator_active_history": [use_emulator] * number_steps,
        "final_loss": float(final["total"]),
        "final_sigma_loss": float(final["sigma"]),
        "final_physics_loss": float(final["physics"]),
        "final_physics_terms": final_terms,
        "physics_weights": physics_weights,
        "monotonic_loss_definition": MONOTONIC_LOSS_DEFINITION,
        "gamma_min": float(gamma.min()),
        "gamma_max": float(gamma.max()),
        "small_r_gamma_min": float(small_gamma.min()),
        "small_r_gamma_max": float(small_gamma.max()),
        "small_r_gamma_below_half_fraction": float((small_gamma < GAMMA_MIN).float().mean()),
        "gamma_above_one_fraction": float((gamma > GAMMA_MAX).float().mean()),
        "gamma_increase_fraction": float((gamma_increase > 1.0e-6).float().mean()),
        "max_gamma_increase": float(F.relu(gamma_increase).max()),
        "boundary_amplitude": float(final["boundary_N"]),
        "training_phase": training_phase,
        "number_steps": number_steps,
        "schedule_steps": schedule_steps,
        "sigma_loss_name": "log_mse" if use_emulator else None,
        "optimizer_name": "AdamW+LBFGS" if lbfgs_steps else "AdamW",
        "adam_steps": int(adam_steps),
        "lbfgs_final_steps": int(lbfgs_steps),
        "lbfgs_learning_rate": float(lbfgs_learning_rate),
        "lbfgs_history_size": int(lbfgs_history_size),
        "lbfgs_max_iter": int(lbfgs_max_iter),
        "lbfgs_max_eval": int(lbfgs_max_eval),
        "lbfgs_line_search_fn": lbfgs_line_search_fn,
        "uses_coordinate_interpolation": bool(
            use_emulator and interpolation_matrix is not None
        ),
        "number_sigma_targets": (
            0 if not use_emulator else int(target.shape[1])
        ),
        "weight_decay": float(weight_decay),
        "gamma_constraint": (
            f"gamma >= 0.5 for r_face < {model.small_r_max:g}; "
            "gamma <= 1 and dgamma/dlog(r) <= 0 everywhere (mean squared soft penalty)"
        ),
    }


def fit_physics(model, frozen_emulator, **options):
    return fit_inverse(
        model,
        frozen_emulator,
        target=None,
        training_phase="physics",
        **options,
    )


def save_inverse_checkpoint(model_file, *, model, result, seed):
    if result.get("training_phase") != "physics" or result.get("model") is not model:
        raise ValueError("result must be the physics-stage result for model")
    path = Path(model_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": INVERSE_CHECKPOINT_FORMAT_VERSION,
        "stage": "physics",
        "seed": int(seed),
        "model_state": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
        "small_r_max": model.small_r_max,
        "saturation_radius": model.saturation_radius,
        "monotonic_loss_definition": result["monotonic_loss_definition"],
        "number_steps": result["number_steps"],
        "physics_r_grid": torch.as_tensor(result["physics_r_grid"]),
        "history": {
            "total": result["history"],
            "physics": result["physics_loss_history"],
            "gradient": result["preclip_gradient_norm_history"],
            "learning_rate": result["learning_rate_history"],
        },
        "final_physics_loss": result["final_physics_loss"],
        "final_physics_terms": result["final_physics_terms"],
        "physics_weights": result["physics_weights"],
        "gamma_constraint": result["gamma_constraint"],
    }
    torch.save(checkpoint, path)
    print(f"Inverse physics checkpoint saved to: {path.resolve()}")
    return checkpoint


def load_inverse_checkpoint(model_file, device=None):
    path = Path(model_file)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("format_version") != INVERSE_CHECKPOINT_FORMAT_VERSION
        or checkpoint.get("stage") != "physics"
    ):
        raise ValueError("Unsupported inverse physics checkpoint")
    state = checkpoint["model_state"]
    model = DipoleAmplitudeNetwork(
        small_r_max=checkpoint["small_r_max"],
        saturation_radius=checkpoint["saturation_radius"],
    ).to(dtype=next(iter(state.values())).dtype)
    model.load_state_dict(state, strict=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Inverse physics checkpoint loaded from: {path.resolve()}")
    return model, checkpoint


__all__ = [
    "DipoleAmplitudeNetwork",
    "FrozenEmulator",
    "GAMMA_MAX",
    "GAMMA_MIN",
    "INVERSE_CHECKPOINT_FORMAT_VERSION",
    "SMALL_R_MAX",
    "ResidualBlock",
    "fit_inverse",
    "fit_physics",
    "load_inverse_checkpoint",
    "prepare_target",
    "save_inverse_checkpoint",
]
