"""Neural network used by the standalone v5 emulator."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPEmulator(nn.Module):
    """Map unstandardized ``log(N(r))`` to raw physical ``sigma``."""

    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        if min(self.input_size, self.output_size) <= 0:
            raise ValueError("Model dimensions must be positive")

        # Change the widths directly here, one layer at a time.
        self.input_layer1 = nn.Linear(self.input_size,256) 
        self.hidden_layers0 = nn.Linear(256, 256)
        self.hidden_layers1 = nn.Linear(256, 128)
        self.hidden_layers2 = nn.Linear(128, 128)
        self.hidden_layers3 = nn.Linear(128, 256)
        self.hidden_layers4 = nn.Linear(256, 256)
        self.output_layer = nn.Linear(256, self.output_size)

    @property
    def hidden_sizes(self):
        """Return layer widths for checkpoint architecture validation."""

        return (
            self.input_layer1.out_features,
            self.hidden_layers0.out_features,
            self.hidden_layers1.out_features,
            self.hidden_layers2.out_features,
            self.hidden_layers3.out_features,
            self.hidden_layers4.out_features,
        )

    def forward(self, log_N):
        output = self.act(self.input_layer1(log_N))
        output = self.act(self.hidden_layers0(output))
        output = self.act(self.hidden_layers1(output))
        output = self.act(self.hidden_layers2(output))
        output = self.act(self.hidden_layers3(output))
        output = self.act(self.hidden_layers4(output))
        sigma = self.act(self.output_layer(output))
        return sigma.clamp_min(torch.finfo(sigma.dtype).tiny)

    def act(self, values):
        return F.softplus(values)


__all__ = ["MLPEmulator"]
