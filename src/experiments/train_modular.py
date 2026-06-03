import argparse
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import yaml

from src.datasets import build_dataloaders
from src.models.modular import ModularModel
from src.training.trainer import train_modular
from src.evaluation.eval_baseline import eval_modular_on_loader
from src.utils.seed import set_seed
from src.utils.logging import save_json
from src.utils.plotting import plot_training_curves


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="src/config/modular.yaml")
    return ap.parse_args()


def main():
    args = parse_args()

    # Load config
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Seed + device
    set_seed(cfg.get("seed", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    loaders, interv, few_shot = build_dataloaders(batch_size=cfg.get("batch_size", 128))

    # Model: two modules f_AB and f_BC
    model = ModularModel(
        hidden_dim_ab=cfg.get("hidden_dim_ab", 64),
        hidden_dim_bc=cfg.get("hidden_dim_bc", 64),
        hidden_dim_cd=cfg.get("hidden_dim_cd", 64),
    ).to(device)

    # Train
    history = train_modular(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        device=device,
        lr=cfg.get("lr", 1e-3),
        epochs=cfg.get("epochs", 50),
    )

    # Test evaluation
    test_mse = eval_modular_on_loader(model, loaders["test"], device)
    print(f"[Modular] Test MSE: {test_mse:.4f}")

    # Save results + plots
    out_dir = Path("results/modular")
    out_dir.mkdir(parents=True, exist_ok=True)

    save_json({"config": cfg, "test_mse": test_mse, "history": history},
              out_dir / "train_results.json")

    plot_training_curves(history,
                         out_dir / "train_curves.png",
                         title="Modular Model Training")

    # === Save trained checkpoint ===
    ckpt_path = out_dir / "modular.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
