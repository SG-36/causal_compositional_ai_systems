from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .losses import mse_loss


def _run_epoch_monolithic(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train: bool = True,
) -> float:
    model.train(train)
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        A = batch["A"].to(device)
        D = batch["D"].to(device)  # <-- target is now D

        if train:
            optimizer.zero_grad()

        D_hat = model(A)           # <-- model maps A -> D_hat
        loss = mse_loss(D_hat, D)


        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def train_monolithic(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 1e-3,
    epochs: int = 50,
) -> Dict[str, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch_monolithic(model, train_loader, optimizer, device, train=True)
        val_loss = _run_epoch_monolithic(model, val_loader, optimizer, device, train=False)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss

        print(f"[Monolithic] Epoch {epoch:03d} | train={train_loss:.4f} | val={val_loss:.4f}")

    return history


def _run_epoch_modular(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train: bool = True,
) -> float:
    model.train(train)
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        A = batch["A"].to(device)
        B = batch["B"].to(device)
        C = batch["C"].to(device)
        D = batch["D"].to(device)   # <-- new target

        if train:
            optimizer.zero_grad()

        B_hat, C_hat, D_hat = model(A)   # <-- new forward signature
        loss_B = mse_loss(B_hat, B)
        loss_C = mse_loss(C_hat, C)
        loss_D = mse_loss(D_hat, D)      # <-- new loss term
        loss = loss_B + loss_C + loss_D  # <-- total loss

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def train_modular(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 1e-3,
    epochs: int = 50,
) -> Dict[str, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch_modular(model, train_loader, optimizer, device, train=True)
        val_loss = _run_epoch_modular(model, val_loader, optimizer, device, train=False)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss

        print(f"[Modular] Epoch {epoch:03d} | train={train_loss:.4f} | val={val_loss:.4f}")

    return history
