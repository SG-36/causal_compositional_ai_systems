from typing import Dict

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F


def eval_monolithic_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Evaluate monolithic model on A -> D mapping.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            A = batch["A"].to(device)
            D = batch["D"].to(device)          # <-- target is D now
            D_hat = model(A)                   # <-- model predicts D_hat
            loss = F.mse_loss(D_hat, D)
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def eval_modular_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Evaluate modular model on final output D_hat.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            A = batch["A"].to(device)
            D = batch["D"].to(device)          # <-- new target
            _, _, D_hat = model(A)             # <-- get B_hat, C_hat, D_hat
            loss = F.mse_loss(D_hat, D)
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)
