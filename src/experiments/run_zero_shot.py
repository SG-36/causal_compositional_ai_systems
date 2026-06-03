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
from src.evaluation.eval_baseline import (
    eval_monolithic_on_loader,
    eval_modular_on_loader,
)
from src.evaluation.eval_intervention import (
    eval_monolithic_on_interventional,
    eval_modular_on_interventional,
)
from src.utils.seed import set_seed
from src.utils.logging import save_json
from src.utils.plotting import plot_zero_shot_bar


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mono_ckpt", type=str, default=None,
                    help="optional path to monolithic checkpoint (.pt)")
    ap.add_argument("--mod_ckpt", type=str, default=None,
                    help="optional path to modular checkpoint (.pt)")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, interv, few_shot = build_dataloaders(batch_size=256)

    mono = MonolithicModel().to(device)
    mod = ModularModel().to(device)

    # optionally load saved weights (if you save them later)
    if args.mono_ckpt:
        mono.load_state_dict(torch.load(args.mono_ckpt, map_location=device))
    if args.mod_ckpt:
        mod.load_state_dict(torch.load(args.mod_ckpt, map_location=device))

    mono_base = eval_monolithic_on_loader(mono, loaders["test"], device)
    mod_base = eval_modular_on_loader(mod, loaders["test"], device)

    mono_interv = eval_monolithic_on_interventional(mono, interv, device)
    mod_interv = eval_modular_on_interventional(mod, interv, device)

    print(f"[Zero-shot] Monolithic base={mono_base:.4f}, interv={mono_interv:.4f}")
    print(f"[Zero-shot] Modular   base={mod_base:.4f}, interv={mod_interv:.4f}")

    results = {
        "mono_base": mono_base,
        "mono_interv": mono_interv,
        "mod_base": mod_base,
        "mod_interv": mod_interv,
    }

    save_json(results, "results/zero_shot/results.json")
    plot_zero_shot_bar(results, "results/zero_shot/zero_shot_bar.png")


if __name__ == "__main__":
    main()
