"""Probe 4: the rank of the response, and the calibration of the prediction inside the target line's
own principal-component basis.

If an entry's true response lives in a low-dimensional subspace of the 500 scored genes, then any part
of the prediction outside that subspace is noise and removing it is free.  And inside the subspace, the
prediction may be systematically too small or too large along each direction -- a per-component gain,
fitted with the *target line's own* basis (recomputed from the fold's pool, so the hidden entry never
enters it).
"""
import sys

import numpy as np

from src import cv


def zrows(Y):
    Y = np.nan_to_num(np.asarray(Y, dtype=np.float32), nan=0.0)
    Y = Y - Y.mean(axis=1, keepdims=True)
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


def main(repeat=0, fold=0, model="stack_v2"):
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    part = folds[(folds["repeat"] == repeat) & (folds["fold"] == fold)]
    hidden = part["row"].to_numpy()
    pool = comp.train.subset(np.setdiff1d(np.arange(len(comp.train)), hidden))
    train = comp.train
    si = train.scored_idx

    q_lines = train.meta["line"].to_numpy()[hidden]
    Ytrue = train.R[hidden][:, si]
    P = zrows(np.load(cv.PREDS_DIR / model / "oof.npy")[part.index.to_numpy()])
    base = cv.row_pearson(P, Ytrue).mean()
    print(f"repeat {repeat} fold {fold}: {len(hidden)} entries, {model} = {base:.4f}")

    basis = {}
    for line in cv.SCORED_LINES:
        rows = np.flatnonzero(pool.meta["line"].to_numpy() == line)
        n = pool.meta["n_cells"].to_numpy()[rows].astype(np.float32)
        B = zrows(pool.R[rows][:, si]) * np.sqrt(n / (n + 50.0))[:, None]
        _, S, Vt = np.linalg.svd(B - B.mean(axis=0, keepdims=True), full_matrices=False)
        basis[line] = (Vt.astype(np.float32), (S ** 2 / (S ** 2).sum()).astype(np.float32))
    ev = basis["K562"][1]
    print("\nK562 scored-gene response spectrum, cumulative variance:")
    print("  " + "  ".join(f"k={k}: {ev[:k].sum():.2f}" for k in (5, 10, 20, 50, 100, 200, 400)))

    Yz = zrows(Ytrue)
    print(f"\n{'k':>5}{'corr(truth, truth|k)':>22}{'score of P|k':>14}{'score of P|k, per-PC gain':>27}")
    for k in (5, 10, 20, 30, 50, 80, 120, 200, 350, 500):
        Pk = np.zeros_like(P)
        Tk = np.zeros_like(P)
        Pg = np.zeros_like(P)
        for line in cv.SCORED_LINES:
            q = np.flatnonzero(q_lines == line)
            if not len(q):
                continue
            V = basis[line][0][:k]
            a = P[q] @ V.T
            b = Yz[q] @ V.T
            Pk[q] = a @ V
            Tk[q] = b @ V
            # per-PC gain fitted on these entries themselves: an upper bound
            g = (a * b).sum(axis=0) / np.maximum((a * a).sum(axis=0), 1e-12)
            Pg[q] = (a * g) @ V
        print(f"{k:>5}{np.mean(cv.row_pearson(Tk, Ytrue)):>22.4f}"
              f"{np.mean(cv.row_pearson(Pk, Ytrue)):>14.4f}"
              f"{np.mean(cv.row_pearson(Pg, Ytrue)):>27.4f}")

    # how much of the prediction's norm is outside the top-k subspace
    print("\nshare of the prediction's energy inside the top-k subspace (and of the truth's):")
    for k in (20, 50, 120, 350):
        sp, st = [], []
        for line in cv.SCORED_LINES:
            q = np.flatnonzero(q_lines == line)
            V = basis[line][0][:k]
            sp.append(((P[q] @ V.T) ** 2).sum(axis=1) / (P[q] ** 2).sum(axis=1))
            st.append(((Yz[q] @ V.T) ** 2).sum(axis=1) / (Yz[q] ** 2).sum(axis=1))
        print(f"  k={k:>4}: prediction {np.concatenate(sp).mean():.3f}   truth {np.concatenate(st).mean():.3f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(int(args[0]) if args else 0, int(args[1]) if len(args) > 1 else 0,
         args[2] if len(args) > 2 else "stack_v2")
