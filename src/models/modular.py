from typing import Tuple

import torch
import torch.nn as nn


class FAB(nn.Module):
    """
    Module for A -> B. Input dim 4, output dim 3.
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, A: torch.Tensor) -> torch.Tensor:
        return self.net(A)


class FBC(nn.Module):
    """
    Module for B -> C. Input dim 3, output dim 3.
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, B: torch.Tensor) -> torch.Tensor:
        return self.net(B)
    
class FCD(nn.Module):
    """
    Module for C -> D. Input dim 3, output dim 3.
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, C: torch.Tensor) -> torch.Tensor:
        return self.net(C)


class ModularModel(nn.Module):
    """
    Composes f_AB, f_BC, and f_CD to model A -> B -> C -> D.
    """

    def __init__(
        self,
        hidden_dim_ab: int = 64,
        hidden_dim_bc: int = 64,
        hidden_dim_cd: int = 64,
    ):
        super().__init__()
        self.f_ab = FAB(hidden_dim_ab)
        self.f_bc = FBC(hidden_dim_bc)
        self.f_cd = FCD(hidden_dim_cd)

    def forward(self, A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        A: (batch, 4)
        Returns:
          B_hat: (batch, 3)
          C_hat: (batch, 3)
          D_hat: (batch, 3)
        """
        B_hat = self.f_ab(A)
        C_hat = self.f_bc(B_hat)
        D_hat = self.f_cd(C_hat)
        return B_hat, C_hat, D_hat

