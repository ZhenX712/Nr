"""Optional in-domain Q2/xB interpolation for the frozen inverse emulator."""

import bisect
import math

import torch


class EmulatorInterpolation:
    """Keep coordinate interpolation separate from the inverse training loop."""

    def _init_interpolation(self, bundle):
        metadata = bundle.get("metadata")
        if metadata is None:
            raise ValueError("Checkpoint bundle has no interpolation metadata")
        self._interpolation_groups = {"NC": [], "ccbar": []}
        for label in bundle["q2_labels"]:
            label = str(label)
            channel = "ccbar" if label.endswith("_ccbar") else "NC"
            q2_text = label.removesuffix("_ccbar").replace("p", ".")
            try:
                q2 = float(q2_text)
            except ValueError as error:
                raise ValueError(
                    f"Cannot parse Q2 from checkpoint label {label!r}"
                ) from error
            section = metadata["output_slices"][label]
            start, stop = int(section["start"]), int(section["stop"])
            x_grid = tuple(
                float(value) for value in metadata["x_grids"][label]
            )
            if (
                not math.isfinite(q2)
                or q2 <= 0.0
                or stop - start != len(x_grid)
                or len(x_grid) < 1
                or any(not math.isfinite(value) or value <= 0.0 for value in x_grid)
                or any(right <= left for left, right in zip(x_grid, x_grid[1:]))
            ):
                raise ValueError(f"Invalid interpolation metadata for {label!r}")
            self._interpolation_groups[channel].append(
                {"label": label, "q2": q2, "x_grid": x_grid, "start": start}
            )
        for channel, groups in self._interpolation_groups.items():
            groups.sort(key=lambda item: item["q2"])
            if any(
                right["q2"] <= left["q2"]
                for left, right in zip(groups, groups[1:])
            ):
                raise ValueError(
                    f"Checkpoint has invalid or missing {channel} Q2 groups"
                )

    @staticmethod
    def _query_values(values, name):
        tensor = torch.as_tensor(values, dtype=torch.float64).detach().cpu()
        if tensor.ndim == 0:
            tensor = tensor.reshape(1)
        elif tensor.ndim != 1:
            raise ValueError(f"{name} must be a scalar or 1D sequence")
        if not bool(torch.isfinite(tensor).all() & (tensor > 0.0).all()):
            raise ValueError(f"{name} must contain finite positive values")
        return [float(value) for value in tensor]

    @staticmethod
    def _x_interpolation_weights(group, x_b):
        """Return output-column weights for log(xB) interpolation."""

        grid = group["x_grid"]
        tolerance = 1.0e-12
        if (
            x_b < grid[0] * (1.0 - tolerance)
            or x_b > grid[-1] * (1.0 + tolerance)
        ):
            raise ValueError(
                f"xB={x_b:g} is outside the trained range "
                f"[{grid[0]:g}, {grid[-1]:g}] for Q2={group['q2']:g} "
                f"({group['label']}); extrapolation is disabled"
            )

        upper = bisect.bisect_left(grid, x_b)
        if upper == 0:
            return ((group["start"], 1.0),)
        if upper == len(grid):
            return ((group["start"] + len(grid) - 1, 1.0),)
        if math.isclose(grid[upper], x_b, rel_tol=1.0e-12, abs_tol=1.0e-15):
            return ((group["start"] + upper, 1.0),)

        lower = upper - 1
        fraction = (
            (math.log(x_b) - math.log(grid[lower]))
            / (math.log(grid[upper]) - math.log(grid[lower]))
        )
        return (
            (group["start"] + lower, 1.0 - fraction),
            (group["start"] + upper, fraction),
        )

    def make_interpolation_matrix(self, q2, x_b, channel="NC"):
        """Build a no-extrapolation projection for arbitrary trained-domain points.

        The returned matrix has shape ``(number_queries, output_size)``.  It
        performs bilinear interpolation in ``log(Q2)`` and ``log(xB)`` on
        ``log(sigma)``.  Query coordinates are constants; gradients with
        respect to the amplitude are preserved when the matrix is used by
        :meth:`predict_at`.
        """

        q2_values = self._query_values(q2, "q2")
        x_values = self._query_values(x_b, "x_b")
        if len(q2_values) == 1 and len(x_values) > 1:
            q2_values *= len(x_values)
        elif len(x_values) == 1 and len(q2_values) > 1:
            x_values *= len(q2_values)
        elif len(q2_values) != len(x_values):
            raise ValueError("q2 and x_b must have equal lengths or be broadcastable")

        if isinstance(channel, str):
            channels = [channel] * len(q2_values)
        else:
            channels = [str(value) for value in channel]
            if len(channels) == 1 and len(q2_values) > 1:
                channels *= len(q2_values)
            elif len(channels) != len(q2_values):
                raise ValueError("channel must be scalar or match the query length")

        matrix = torch.zeros(
            (len(q2_values), self.output_size),
            dtype=self.r_grid.dtype,
            device=self.r_grid.device,
        )
        tolerance = 1.0e-12
        for row, (query_q2, query_x, query_channel) in enumerate(
            zip(q2_values, x_values, channels)
        ):
            normalized_channel = (
                "ccbar" if query_channel.lower() == "ccbar" else "NC"
                if query_channel.lower() == "nc"
                else None
            )
            if normalized_channel is None:
                raise ValueError("channel must be 'NC' or 'ccbar'")
            groups = self._interpolation_groups[normalized_channel]
            if not groups:
                raise ValueError(
                    f"Checkpoint has no trained {normalized_channel} channel"
                )
            q2_grid = [group["q2"] for group in groups]
            if (
                query_q2 < q2_grid[0] * (1.0 - tolerance)
                or query_q2 > q2_grid[-1] * (1.0 + tolerance)
            ):
                raise ValueError(
                    f"Q2={query_q2:g} is outside the trained {normalized_channel} "
                    f"range [{q2_grid[0]:g}, {q2_grid[-1]:g}]; "
                    "extrapolation is disabled"
                )

            upper = bisect.bisect_left(q2_grid, query_q2)
            if upper == 0:
                q2_groups = ((groups[0], 1.0),)
            elif upper == len(groups):
                q2_groups = ((groups[-1], 1.0),)
            elif math.isclose(
                q2_grid[upper], query_q2, rel_tol=1.0e-12, abs_tol=1.0e-14
            ):
                q2_groups = ((groups[upper], 1.0),)
            else:
                lower = upper - 1
                fraction = (
                    (math.log(query_q2) - math.log(q2_grid[lower]))
                    / (math.log(q2_grid[upper]) - math.log(q2_grid[lower]))
                )
                q2_groups = (
                    (groups[lower], 1.0 - fraction),
                    (groups[upper], fraction),
                )

            # Requiring xB to be supported by every bracketing Q2 slice makes
            # the valid domain their intersection and prevents hidden xB
            # extrapolation during the Q2 interpolation.
            for group, q2_weight in q2_groups:
                for column, x_weight in self._x_interpolation_weights(group, query_x):
                    matrix[row, column] += q2_weight * x_weight

        return matrix

    def predict_at(
        self, amplitude, q2=None, x_b=None, channel="NC", matrix=None
    ):
        """Predict sigma at arbitrary in-domain ``(Q2, xB)`` query points."""

        if matrix is None:
            if q2 is None or x_b is None:
                raise ValueError("q2 and x_b are required when matrix is not supplied")
            matrix = self.make_interpolation_matrix(q2, x_b, channel)
        else:
            matrix = self._validated_interpolation_matrix(matrix)
        prediction = self.forward(amplitude)
        return torch.exp(torch.log(prediction) @ matrix.T)

    def _validated_interpolation_matrix(self, matrix):
        matrix = torch.as_tensor(
            matrix, dtype=self.r_grid.dtype, device=self.r_grid.device
        )
        valid_matrix = (
            matrix.ndim == 2
            and matrix.shape[0] >= 1
            and matrix.shape[1] == self.output_size
            and bool(torch.isfinite(matrix).all())
            and bool((matrix >= 0.0).all())
            and bool(
                torch.allclose(
                    matrix.sum(-1),
                    torch.ones(
                        matrix.shape[0],
                        dtype=matrix.dtype,
                        device=matrix.device,
                    ),
                    rtol=1.0e-6,
                    atol=1.0e-7,
                )
            )
        )
        if not valid_matrix:
            raise ValueError(
                f"matrix must be a finite, non-negative interpolation matrix "
                f"with shape (number_queries, {self.output_size}) and row sums 1"
            )
        return matrix
