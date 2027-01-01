"""Paired comparison of two stacks on their *cross-fitted* per-row scores.

`stack.run` saves the in-sample combination as `oof.npy`, so `cv.compare` on two stack names compares two
in-sample numbers and overstates both. This recomputes each stack's cross-fitted row scores on the same
gene-grouped splits (the same splits for both, so the comparison is paired row by row) and bootstraps the
difference by gene, which is the test PROTOCOL.md rule 1 asks for.

    python cmp_xfit.py --a NAME --b NAME --components-a A B ... --components-b A B ...
"""

import argparse

import numpy as np

from src import cv
from src.models.stack import fit_weights, gram, load_component, masks_for, prepared


def crossfit_rows(components, folds, c_all, G_all, n_splits=5):
    idx = {k: i for i, k in enumerate(c_all["names"])}
    sel = np.array([idx[k] for k in components])
    c = c_all["c"][:, sel]
    G = G_all[np.ix_(np.arange(G_all.shape[0]), sel, sel)]
    w_all, _ = fit_weights(c, G)
    out = np.full(len(folds), np.nan)
    for train_idx, test_idx in cv.gene_splits(folds, n_splits):
        w, _ = fit_weights(c[train_idx], G[np.ix_(train_idx, np.arange(len(sel)), np.arange(len(sel)))])
        if w @ w_all < 0:
            w = -w
        a = c[test_idx] @ w
        b = np.sqrt(np.maximum(np.einsum("k,nkl,l->n", w, G[test_idx], w), 1e-12))
        out[test_idx] = a / b
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--components-a", nargs="+", required=True)
    parser.add_argument("--components-b", nargs="+", required=True)
    args = parser.parse_args()

    comp = cv.load_data()
    folds = cv.load_folds(comp)
    rows = folds["row"].to_numpy()
    Y = comp.train.Y[rows]
    mask = masks_for(folds["target_gene"].to_numpy(), comp.train.scored_genes, Y)
    Yz = prepared(np.nan_to_num(Y, nan=0.0), mask)

    names = sorted(set(args.components_a) | set(args.components_b))
    Ps = [prepared(load_component(k, "oof"), mask) for k in names]
    c, G = gram(Ps, Yz)
    bundle = {"names": names, "c": c}

    ra = crossfit_rows(args.components_a, folds, bundle, G)
    rb = crossfit_rows(args.components_b, folds, bundle, G)
    print(f"{args.a}: cross-fitted {np.nanmean(ra):.4f} ({len(args.components_a)} components)")
    print(f"{args.b}: cross-fitted {np.nanmean(rb):.4f} ({len(args.components_b)} components)")

    genes = folds["target_gene"].to_numpy()
    diff, se = cv.gene_bootstrap(ra - rb, genes)
    print(f"difference {diff:+.5f} +- {se:.5f}  ({diff / se:+.1f} SE)")
    for rep in sorted(folds["repeat"].unique()):
        s = folds["repeat"].to_numpy() == rep
        print(f"  rep{rep}: {np.nanmean(ra[s]):.4f} vs {np.nanmean(rb[s]):.4f}  "
              f"({np.nanmean(ra[s]) - np.nanmean(rb[s]):+.5f})")
    for line in cv.SCORED_LINES:
        s = folds["line"].to_numpy() == line
        print(f"  {line:<8}: {np.nanmean(ra[s]):.4f} vs {np.nanmean(rb[s]):.4f}  "
              f"({np.nanmean(ra[s]) - np.nanmean(rb[s]):+.5f})")


if __name__ == "__main__":
    main()
