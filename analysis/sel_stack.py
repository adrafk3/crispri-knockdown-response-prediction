"""Forward selection over every component in preds/, cross-fitted by gene (PROTOCOL.md rule 3).

Greedy: at each step add the component that raises the cross-fitted score most, stop when no component
adds more than `tol`.  The score reported is always the cross-fitted one, so the selection is measured
the same way the stack is.
"""
import sys
import numpy as np
from src import cv
from src.models.stack import fit_weights, gram, load_component, masks_for, prepared


def cross_fitted(c, G, folds, n_splits=5):
    oof = np.zeros(len(c))
    w_all, _ = fit_weights(c, G)
    for tr, te in cv.gene_splits(folds, n_splits):
        w, _ = fit_weights(c[tr], G[tr])
        if w @ w_all < 0:
            w = -w
        a = c[te] @ w
        b = np.sqrt(np.maximum(np.einsum("k,nkl,l->n", w, G[te], w), 1e-12))
        oof[te] = a / b
    return float(oof.mean()), oof


def main(candidates, start=(), tol=0.0004, max_k=30):
    comp = cv.load_data(); folds = cv.load_folds(comp)
    rows = folds["row"].to_numpy()
    Y = comp.train.Y[rows]
    mask = masks_for(folds["target_gene"].to_numpy(), comp.train.scored_genes, Y)
    Yz = prepared(np.nan_to_num(Y, nan=0.0), mask)
    P = {}
    for name in candidates:
        try:
            P[name] = prepared(load_component(name, "oof"), mask)
        except FileNotFoundError:
            print(f"  (skipped {name})")
    chosen = list(start)
    best = -1.0
    if chosen:
        c, G = gram([P[k] for k in chosen], Yz)
        best, _ = cross_fitted(c, G, folds)
        print(f"start {len(chosen)} components: {best:.4f}")
    while len(chosen) < max_k:
        gains = []
        for name in P:
            if name in chosen:
                continue
            c, G = gram([P[k] for k in chosen + [name]], Yz)
            s, _ = cross_fitted(c, G, folds)
            gains.append((s, name))
        gains.sort(reverse=True)
        if not gains or gains[0][0] < best + tol:
            print(f"stop: best addition {gains[0][1]} {gains[0][0]:.4f} (+{gains[0][0] - best:.4f})")
            break
        best, name = gains[0]
        chosen.append(name)
        print(f"  + {name:<24} -> {best:.4f}   (runners-up: "
              + ", ".join(f"{n} {s:.4f}" for s, n in gains[1:4]) + ")", flush=True)
    print("\nselected:", " ".join(chosen))
    print(f"cross-fitted CV {best:.4f}")
    return chosen


if __name__ == "__main__":
    import os
    cands = sorted(d.name for d in cv.PREDS_DIR.iterdir()
                   if d.is_dir() and (d / "oof.npy").exists() and not d.name.startswith("stack")
                   and not d.name.startswith("tmp"))
    print(f"{len(cands)} candidates")
    main(cands, tol=float(os.environ.get("TOL", 0.0004)))
