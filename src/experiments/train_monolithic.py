import argparse
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import yaml

from src.datasets import build_dataloaders
from src.models.monolithic import MonolithicModel
from src.training.trainer import train_monolithic
from src.evaluation.eval_baseline import eval_monolithic_on_loader
from src.utils.seed import set_seed
from src.utils.logging import save_json
from src.utils.plotting import plot_training_curves


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="src/config/monolithic.yaml")
    return ap.parse_args()


def main():
    args = parse_args()

    # Load config
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Reproducibility
    set_seed(cfg.get("seed", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    loaders, interv, few_shot = build_dataloaders(batch_size=cfg.get("batch_size", 128))

    # Create model
    model = MonolithicModel(hidden_dim=cfg.get("hidden_dim", 128)).to(device)

    # Train
    history = train_monolithic(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        device=device,
        lr=cfg.get("lr", 1e-3),
        epochs=cfg.get("epochs", 50),
    )

    # Evaluate on test set
    test_mse = eval_monolithic_on_loader(model, loaders["test"], device)
    print(f"[Monolithic] Test MSE: {test_mse:.4f}")

    # Save outputs
    out_dir = Path("results/monolithic")
    out_dir.mkdir(parents=True, exist_ok=True)

    save_json({"config": cfg, "test_mse": test_mse, "history": history},
              out_dir / "train_results.json")

    plot_training_curves(history,
                         out_dir / "train_curves.png",
                         title="Monolithic Model Training")

    # === Save trained checkpoint ===
    ckpt_path = out_dir / "monolithic.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
