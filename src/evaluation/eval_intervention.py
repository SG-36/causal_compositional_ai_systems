from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def eval_monolithic_on_interventional(
    model: nn.Module,
    interv: Dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 256,
) -> float:
    """
    Evaluate monolithic model on interventional data (A -> D).
    """
    model.eval()
    A = interv["A"].to(device)
    D = interv["D"].to(device)   # <-- use D now

    total_loss = 0.0
    n_batches = 0

    N = A.shape[0]
    for i in range(0, N, batch_size):
        Ai = A[i:i + batch_size]
        Di = D[i:i + batch_size]
        with torch.no_grad():
            Di_hat = model(Ai)              # <-- A -> D_hat
            loss = F.mse_loss(Di_hat, Di)
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def eval_modular_on_interventional(
    model: nn.Module,
    interv: Dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 256,
) -> float:
    """
    Evaluate modular model on interventional data using final output D_hat.
    """
    model.eval()
    A = interv["A"].to(device)
    D = interv["D"].to(device)   # <-- use D now

    total_loss = 0.0
    n_batches = 0

    N = A.shape[0]
    for i in range(0, N, batch_size):
        Ai = A[i:i + batch_size]
        Di = D[i:i + batch_size]
        with torch.no_grad():
            _, _, Di_hat = model(Ai)        # <-- B_hat, C_hat, D_hat
            loss = F.mse_loss(Di_hat, Di)
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)
