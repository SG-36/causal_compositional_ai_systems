from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import data_gen  # this imports the file at repo root


class ABCDataset(Dataset):
    """
    Wraps numpy arrays (A, B, C, D) into a PyTorch Dataset.
    Each item is a dict with keys "A", "B", "C", "D".
    """

    def __init__(self, A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray):
        assert A.shape[0] == B.shape[0] == C.shape[0] == D.shape[0]
        self.A = torch.from_numpy(A).float()
        self.B = torch.from_numpy(B).float()
        self.C = torch.from_numpy(C).float()
        self.D = torch.from_numpy(D).float()

    def __len__(self) -> int:
        return self.A.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "A": self.A[idx],
            "B": self.B[idx],
            "C": self.C[idx],
            "D": self.D[idx],
        }


def build_dataloaders(
    batch_size: int = 128,
    shuffle_train: bool = True,
    n_few_shot: int = 1000,
) -> Tuple[Dict[str, DataLoader], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Uses data_gen.package_all_datasets to build:
      - train/val/test loaders for observational data
      - interventional test set (A, B', C')
      - few-shot interventional set (optional)

    Args:
      n_few_shot: Number of few-shot examples to generate

    Returns:
      loaders: {"train": ..., "val": ..., "test": ...}
      interv: {"A": tensor, "B": tensor, "C": tensor}
      few_shot: {"A": tensor, "B": tensor, "C": tensor}
    """
    data = data_gen.package_all_datasets(N_few_shot=n_few_shot)

    obs = data["observational"]
    train = obs["train"]
    val = obs["val"]
    test = obs["test"]

    train_ds = ABCDataset(train["A"], train["B"], train["C"], train["D"])
    val_ds   = ABCDataset(val["A"],   val["B"],   val["C"],   val["D"])
    test_ds  = ABCDataset(test["A"],  test["B"],  test["C"],  test["D"])

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle_train),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    }

    # interventional full test set
    interv_np = data["interventional_test"]
    interv = {
        "A": torch.from_numpy(interv_np["A"]).float(),
        "B": torch.from_numpy(interv_np["B"]).float(),
        "C": torch.from_numpy(interv_np["C"]).float(),
        "D": torch.from_numpy(interv_np["D"]).float(),
    }

    few_shot_np = data["few_shot"]
    few_shot = {
        "A": torch.from_numpy(few_shot_np["A"]).float(),
        "B": torch.from_numpy(few_shot_np["B"]).float(),
        "C": torch.from_numpy(few_shot_np["C"]).float(),
        "D": torch.from_numpy(few_shot_np["D"]).float(),
    }

    return loaders, interv, few_shot
