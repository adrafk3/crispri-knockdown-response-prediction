"""Which two submissions to select, given that the better of them on the private half is graded.

The private half holds different knocked-down genes from the public one, so which half a model wins on is a
lottery over genes. That lottery is reproducible on our own OOF rows: draw a random half of the genes, score
each candidate on it, and repeat. This gives, per candidate, the spread of its private score around its CV,
the correlation between two candidates' private scores, and -- the quantity that is actually graded --
E[max] of a pair.

Earlier in this project the gain from picking a deliberately *decorrelated* second submission was estimated
by hand at about +0.002. This measures it instead.

    python final_pair.py NAME [NAME ...]      (first name is the incumbent)
"""

import itertools
import sys

import numpy as np

from src import cv
from src.models.stack import load_component, masks_for, prepared

NAMES = sys.argv[1:] or ["stack_v5", "stack_v4", "mlp_ens_3d_dd", "gkrr_corr"]
B = 4000


def main():
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    rows = folds["row"].to_numpy()
    genes = folds["target_gene"].to_numpy()
    Y = comp.train.Y[rows]
    mask = masks_for(genes, comp.train.scored_genes, Y)
    Yz = prepared(np.nan_to_num(Y, nan=0.0), mask)

    per_row = {}
    for name in NAMES:
        P = prepared(load_component(name, "oof"), mask)
        per_row[name] = np.einsum("ng,ng->n", P, Yz)

    codes, uniq = cv.pd.factorize(genes) if hasattr(cv, "pd") else (None, None)
    if codes is None:
        import pandas as pd
        codes, uniq = pd.factorize(genes)
    n_genes = len(uniq)
    sums = {k: np.bincount(codes, weights=v, minlength=n_genes) for k, v in per_row.items()}
    counts = np.bincount(codes, minlength=n_genes).astype(np.float64)

    rng = np.random.default_rng(0)
    half = np.zeros((B, n_genes), dtype=bool)
    for b in range(B):                      # an even split of the genes, as the two halves are
        pick = rng.permutation(n_genes)[: n_genes // 2]
        half[b, pick] = True

    draws = {}
    for name in NAMES:
        num = half @ sums[name]
        den = half @ counts
        draws[name] = num / den
    print(f"{n_genes} genes, {B} random half-splits\n")
    print(f"{'candidate':<18}{'CV':>9}{'private mean':>14}{'private sd':>12}")
    for name in NAMES:
        print(f"{name:<18}{np.mean(per_row[name]):>9.4f}{draws[name].mean():>14.4f}{draws[name].std():>12.4f}")

    print(f"\n{'pair':<40}{'rho':>7}{'E[max]':>10}{'vs best alone':>15}")
    best_alone = max(NAMES, key=lambda k: draws[k].mean())
    base = draws[best_alone].mean()
    for a, b in itertools.combinations(NAMES, 2):
        rho = np.corrcoef(draws[a], draws[b])[0, 1]
        emax = np.maximum(draws[a], draws[b]).mean()
        print(f"{a + ' + ' + b:<40}{rho:>7.3f}{emax:>10.4f}{emax - base:>+15.5f}")
    print(f"\n  best single candidate: {best_alone} at {base:.4f}")
    print("  'vs best alone' is what the second submission buys, since only the better of the two counts.")


if __name__ == "__main__":
    main()
