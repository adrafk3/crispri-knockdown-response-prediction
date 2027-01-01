"""Direction-shrunk stacking weights, with the shrinkage chosen by a nested gene-grouped split.

`src/models/stack.py` passes `l2` on the raw weight vector, but `score_of` is invariant to the scale of w,
so that penalty only shrinks the norm and never the direction: it is inert. The honest regulariser is on the
*direction*. For a reference direction w0 we evaluate

    w(alpha) = normalise( (1 - alpha) * w_hat / ||w_hat||  +  alpha * w0 / ||w0|| )

where w_hat is the unconstrained fit. alpha is chosen on inner gene-grouped splits of the outer training
genes only, then applied to the outer held-out genes, so the reported score pays for the choice.

    python stack_reg.py --components A B C ...
"""

import argparse

import numpy as np

from src import cv
from src.models.stack import fit_weights, gram, load_component, masks_for, prepared, score_of

ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def blended(w_hat, w0, alpha):
    if w_hat @ w0 < 0:
        w_hat = -w_hat
    return unit((1 - alpha) * unit(w_hat) + alpha * unit(w0))


def references(c, G, K, names):
    """Candidate shrink targets, each fitted on the rows handed in (never on held-out genes)."""
    out = {"equal": np.ones(K)}
    # non-negative weights: project the unconstrained fit, refit on the kept components
    w_hat, _ = fit_weights(c, G)
    if w_hat @ np.ones(K) < 0:
        w_hat = -w_hat
    keep = w_hat > 0
    if keep.sum() >= 2:
        sub, _ = fit_weights(c[:, keep], G[np.ix_(np.arange(len(c)), keep, keep)])
        if sub @ np.ones(keep.sum()) < 0:
            sub = -sub
        w_nn = np.zeros(K)
        w_nn[keep] = np.maximum(sub, 0.0)
        out["nonneg"] = w_nn
    # the single best component
    best = np.zeros(K)
    best[int(np.argmax(c.mean(axis=0)))] = 1.0
    out["best_single"] = best
    return out, w_hat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--components", nargs="+", required=True)
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()

    comp = cv.load_data()
    folds = cv.load_folds(comp)
    rows = folds["row"].to_numpy()
    Y = comp.train.Y[rows]
    mask = masks_for(folds["target_gene"].to_numpy(), comp.train.scored_genes, Y)
    Yz = prepared(np.nan_to_num(Y, nan=0.0), mask)
    Ps = [prepared(load_component(k, "oof"), mask) for k in args.components]
    c, G = gram(Ps, Yz)
    K = len(args.components)

    def rows_score(w, idx):
        a = c[idx] @ w
        b = np.sqrt(np.maximum(np.einsum("k,nkl,l->n", w, G[idx], w), 1e-12))
        return a / b

    # --- the honest curve: alpha fixed in advance, cross-fitted on the outer splits -------------------
    print("cross-fitted score at a fixed alpha (outer splits only):")
    curves = {}
    for train_idx, test_idx in cv.gene_splits(folds, args.splits):
        refs, w_hat = references(c[train_idx], G[np.ix_(train_idx, np.arange(K), np.arange(K))],
                                 K, args.components)
        for ref_name, w0 in refs.items():
            for alpha in ALPHAS:
                w = blended(w_hat, w0, alpha)
                curves.setdefault((ref_name, alpha), np.full(len(folds), np.nan))[test_idx] = \
                    rows_score(w, test_idx)
    table = {}
    for ref_name in sorted({r for r, _ in curves}):
        line = []
        for alpha in ALPHAS:
            value = float(np.nanmean(curves[(ref_name, alpha)]))
            table[(ref_name, alpha)] = value
            line.append(f"{alpha:.2f}:{value:.4f}")
        print(f"  {ref_name:<12} " + "  ".join(line))
    best_ref, best_alpha = max(table, key=table.get)
    print(f"  best fixed setting: {best_ref} alpha {best_alpha:.2f} -> {table[(best_ref, best_alpha)]:.4f}"
          f"   (alpha 0 = plain stack {table[('equal', 0.0)]:.4f})")

    # --- nested: alpha and the reference chosen inside the training genes of each outer split ---------
    nested = np.full(len(folds), np.nan)
    picks = []
    outer = list(cv.gene_splits(folds, args.splits))
    for train_idx, test_idx in outer:
        inner_folds = folds.iloc[train_idx].reset_index(drop=True)
        inner_scores = {}
        for in_tr, in_te in cv.gene_splits(inner_folds, args.splits):
            a_idx, b_idx = train_idx[in_tr], train_idx[in_te]
            refs, w_hat = references(c[a_idx], G[np.ix_(a_idx, np.arange(K), np.arange(K))],
                                     K, args.components)
            for ref_name, w0 in refs.items():
                for alpha in ALPHAS:
                    w = blended(w_hat, w0, alpha)
                    inner_scores.setdefault((ref_name, alpha), []).append(
                        float(np.mean(rows_score(w, b_idx))))
        chosen = max(inner_scores, key=lambda k: float(np.mean(inner_scores[k])))
        picks.append(chosen)
        refs, w_hat = references(c[train_idx], G[np.ix_(train_idx, np.arange(K), np.arange(K))],
                                 K, args.components)
        nested[test_idx] = rows_score(blended(w_hat, refs[chosen[0]], chosen[1]), test_idx)
    print(f"nested (alpha chosen inside the training genes): {float(np.nanmean(nested)):.4f}")
    print("  picks per outer split: " + ", ".join(f"{r} {a:.2f}" for r, a in picks))


if __name__ == "__main__":
    main()
