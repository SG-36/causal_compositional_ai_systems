import argparse
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch

from src.datasets import build_dataloaders
from src.models.monolithic import MonolithicModel
from src.models.modular import ModularModel
from src.evaluation.eval_intervention import (
    eval_monolithic_on_interventional,
    eval_modular_on_interventional,
)
from src.evaluation.eval_few_shot import (
    few_shot_adapt_monolithic,
    few_shot_adapt_modular,
)
from src.utils.seed import set_seed
from src.utils.logging import save_json
from src.utils.plotting import plot_few_shot_curves


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--lr_mono", type=float, default=1e-3, help="Learning rate for monolithic model")
    ap.add_argument("--lr_mod", type=float, default=2e-3, help="Learning rate for modular model")
    ap.add_argument("--n_few_shot", type=int, default=1000, help="Number of few-shot examples")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, interv, few_shot = build_dataloaders(batch_size=256, n_few_shot=args.n_few_shot)

    # fresh models; in principle you could load checkpoints instead
    mono = MonolithicModel().to(device)
    mod = ModularModel().to(device)

    # === LOAD TRAINED CHECKPOINTS ===
    mono.load_state_dict(torch.load("results/monolithic/monolithic.pt", map_location=device))
    mod.load_state_dict(torch.load("results/modular/modular.pt", map_location=device))

    # baseline interventional performance (before adaptation)
    mono_base_int = eval_monolithic_on_interventional(mono, interv, device)
    mod_base_int = eval_modular_on_interventional(mod, interv, device)

    print(f"[Few-shot] Monolithic initial interventional MSE: {mono_base_int:.4f}")
    print(f"[Few-shot] Modular   initial interventional MSE: {mod_base_int:.4f}")

    # adapt
    mono_steps, mono_mse = few_shot_adapt_monolithic(
        mono, interv, few_shot, device,
        steps=args.steps, 
        eval_every=args.eval_every,
        lr=args.lr_mono,  # <-- Add this
    )
    mod_steps, mod_mse = few_shot_adapt_modular(
        mod, interv, few_shot, device,
        steps=args.steps, 
        eval_every=args.eval_every,
        lr=args.lr_mod,  # <-- Add this
    )
    results = {
        "mono_steps": mono_steps,
        "mono_mse": mono_mse,
        "mod_steps": mod_steps,
        "mod_mse": mod_mse,
        "mono_init": mono_base_int,
        "mod_init": mod_base_int,
        "lr_mono": args.lr_mono,
        "lr_mod": args.lr_mod,
        "n_few_shot": args.n_few_shot,
    }

    # Create unique filename based on learning rates and few-shot size
    lr_suffix = f"mono{args.lr_mono:.0e}_mod{args.lr_mod:.0e}".replace("-", "neg")
    results_file = f"results/few_shot/results_{lr_suffix}_n{args.n_few_shot}.json"
    plot_file = f"results/few_shot/few_shot_curves_{lr_suffix}_n{args.n_few_shot}.png"

    save_json(results, results_file)
    plot_few_shot_curves(mono_steps, mono_mse, mod_mse, plot_file, n_samples=args.n_few_shot)


if __name__ == "__main__":
    main()
