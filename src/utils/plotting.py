from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


def plot_training_curves(history: Dict[str, List[float]], out_path: str, title: str = "") -> None:
    """
    history: {"train_loss": [...], "val_loss": [...]}
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    if title:
        plt.title(title)
    plt.legend()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close()


def plot_zero_shot_bar(results: Dict[str, float], out_path: str) -> None:
    """
    results: e.g. {
      "mono_base": ...,
      "mono_interv": ...,
      "mod_base": ...,
      "mod_interv": ...
    }
    """
    labels = ["Monolithic", "Modular"]
    base = [results["mono_base"], results["mod_base"]]
    interv = [results["mono_interv"], results["mod_interv"]]

    x = range(len(labels))
    width = 0.35

    plt.figure()
    plt.bar([i - width / 2 for i in x], base, width, label="Base")
    plt.bar([i + width / 2 for i in x], interv, width, label="Intervention")
    plt.xticks(list(x), labels)
    plt.yscale("log")
    plt.ylabel("MSE")
    plt.title("Zero-shot performance")
    plt.legend()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close()


def plot_few_shot_curves(steps, mono_mse, mod_mse, out_path: str, n_samples: int = None) -> None:
    plt.figure()
    plt.plot(steps, mono_mse, label="Monolithic")
    plt.plot(steps, mod_mse, label="Modular")
    plt.xlabel("Gradient steps")
    plt.ylabel("MSE on interventional test")
    if n_samples is not None:
        plt.title(f"Few-shot adaptation (n={n_samples} samples)")
    else:
        plt.title("Few-shot adaptation")
    plt.yscale("log")
    plt.legend()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close()
