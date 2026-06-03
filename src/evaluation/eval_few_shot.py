from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


def _make_few_shot_loader(
    few_shot: Dict[str, torch.Tensor],
    batch_size: int = 128,
    shuffle: bool = True,
) -> DataLoader:
    """
    Build a few-shot DataLoader from interventional samples.

    few_shot dict must contain:
      "A": (N, 4)
      "B": (N, 3)
      "C": (N, 3)
      "D": (N, 3)
    """
    A = few_shot["A"]
    B = few_shot["B"]
    C = few_shot["C"]
    D = few_shot["D"]

    ds = TensorDataset(A, B, C, D)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def few_shot_adapt_monolithic(
    model: nn.Module,
    interv_test: Dict[str, torch.Tensor],
    few_shot: Dict[str, torch.Tensor],
    device: torch.device,
    lr: float = 1e-3,
    steps: int = 1000,
    eval_every: int = 100,
) -> Tuple[List[int], List[float]]:
    """
    Fine-tune monolithic model on few-shot interventional data (A -> D).
    Returns (steps_list, mse_list), where mse_list contains MSE on D in the
    interventional test environment.
    """
    model = model.to(device)
    model.train(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loader = _make_few_shot_loader(few_shot, batch_size=128, shuffle=True)

    A_test = interv_test["A"].to(device)
    D_test = interv_test["D"].to(device)

    steps_list: List[int] = []
    mse_list: List[float] = []

    step = 0
    loader_iter = iter(loader)

    while step < steps:
        try:
            A_batch, B_batch, C_batch, D_batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            A_batch, B_batch, C_batch, D_batch = next(loader_iter)

        A_batch = A_batch.to(device)
        D_batch = D_batch.to(device)

        optimizer.zero_grad()
        D_hat = model(A_batch)        # monolithic: A -> D_hat
        loss = F.mse_loss(D_hat, D_batch)
        loss.backward()
        optimizer.step()

        step += 1

        if step % eval_every == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                D_test_hat = model(A_test)
                mse = F.mse_loss(D_test_hat, D_test).item()
            model.train(True)
            steps_list.append(step)
            mse_list.append(mse)
            print(f"[Mono few-shot] step={step} mse={mse:.4f}")

    return steps_list, mse_list


def few_shot_adapt_modular(
    model: nn.Module,
    interv_test: Dict[str, torch.Tensor],
    few_shot: Dict[str, torch.Tensor],
    device: torch.device,
    lr: float = 1e-3,
    steps: int = 1000,
    eval_every: int = 100,
) -> Tuple[List[int], List[float]]:
    """
    Fine-tune ONLY f_ab using few-shot interventional data.
    f_bc and f_cd are frozen.
    Returns (steps_list, mse_list), where mse_list contains MSE on D in the
    interventional test environment.
    """
    model = model.to(device)
    model.train(True)

    # freeze downstream modules
    for p in model.f_bc.parameters():
        p.requires_grad = False
    for p in model.f_cd.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(
        [p for p in model.f_ab.parameters() if p.requires_grad],
        lr=lr,
    )

    loader = _make_few_shot_loader(few_shot, batch_size=128, shuffle=True)

    A_test = interv_test["A"].to(device)
    D_test = interv_test["D"].to(device)

    steps_list: List[int] = []
    mse_list: List[float] = []

    step = 0
    loader_iter = iter(loader)

    while step < steps:
        try:
            A_batch, B_batch, C_batch, D_batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            A_batch, B_batch, C_batch, D_batch = next(loader_iter)

        A_batch = A_batch.to(device)
        D_batch = D_batch.to(device)

        optimizer.zero_grad()
        _, _, D_hat = model(A_batch)   # modular: A -> B_hat -> C_hat -> D_hat
        loss = F.mse_loss(D_hat, D_batch)
        loss.backward()
        optimizer.step()

        step += 1

        if step % eval_every == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                _, _, D_test_hat = model(A_test)
                mse = F.mse_loss(D_test_hat, D_test).item()
            model.train(True)
            steps_list.append(step)
            mse_list.append(mse)
            print(f"[Mod few-shot] step={step} mse={mse:.4f}")

    return steps_list, mse_list
