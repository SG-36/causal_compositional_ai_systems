from typing import Tuple

import torch
import torch.nn as nn


class MonolithicModel(nn.Module):
    """
    Single MLP mapping A (4-dim) directly to D (3-dim).
    """

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, A: torch.Tensor) -> torch.Tensor:
        """
        A: (batch, 4)
        returns D_hat: (batch, 3)
        """
        return self.net(A)
