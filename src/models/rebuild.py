"""Rebuild the step-3d / 3f MLP members from scratch (one seed per process).

The original pipeline took each seed's CV OOF from the step-3d/3e grid runs, which are not in git.
This refits them directly with RecipeWindow (deterministic on CPU, so the result must match the
logged CV of a3_mlp_3d_avg10 = 0.65623 and mlp_ens_3d_dd = 0.65923).

    python -m src.models.rebuild seed <recipe> <seed>
    python -m src.models.rebuild average            # the 10-seed averages + the 3f ensemble
"""

import json
import sys
import time

import numpy as np
import torch

from src import cv
from src.models.mlp_recipe import RecipeWindow

WINDOW = (51, 60)
SEEDS = (8245, 1, 2, 3, 4, 5, 6, 7, 8, 9)
RECIPES = {
    "a3_mlp_3d": {"hidden": 1024, "weight_decay": 0.3},
    "a3_mlp_3e_dd": {"hidden": 1024, "weight_decay": 0.3, "donor_p": 0.3},
}


def run_seed(recipe, seed, threads=2):
    torch.set_num_threads(threads)
    opts = RECIPES[recipe]
    name = f"{recipe}/seed_{seed}"
    out = cv.PREDS_DIR / name
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()).get("test"):
        print(f"{name}: exists, skipped")
        return
    started = time.time()
    cv.run_model(name, lambda: RecipeWindow(seed, opts, WINDOW),
                 {"recipe": recipe, "seed": seed, "window": list(WINDOW), **opts},
                 notes="rebuild of the step-3d/3f member", log=False)
    print(f"{name}: {(time.time() - started) / 60:.1f} min", flush=True)


def averages():
    from src.models.a3_mlp import average_seeds
    for recipe in RECIPES:
        names = [f"{recipe}/seed_{s}" for s in SEEDS]
        average_seeds(names, f"{recipe}_avg10",
                      {"recipe": recipe, "seed": list(SEEDS), "window": list(WINDOW), **RECIPES[recipe],
                       "ensemble": "mean of row-standardised predictions"})
        cv.score(f"{recipe}_avg10")
    average_seeds(["a3_mlp_3d_avg10", "a3_mlp_3e_dd_avg10"], "mlp_ens_3d_dd",
                  {"members": ["a3_mlp_3d_avg10", "a3_mlp_3e_dd_avg10"], "weights": [0.5, 0.5],
                   "ensemble": "mean of row-standardised predictions"})
    cv.score("mlp_ens_3d_dd")


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif sys.argv[1] == "average":
        averages()
