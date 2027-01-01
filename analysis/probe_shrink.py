"""Probe 3: per-gene shrinkage, and the per-entry weight of the null pattern.

Two things no model in the stack can express, because a kernel ridge has one coefficient per reference
(shared by all 500 genes) and a network's output layer is the same for every entry:

 1. **Per-gene shrinkage.**  The posterior mean of gene j's response should be shrunk by how much the
    donors disagree *about gene j*.  Donor disagreement is per entry and per gene; every model averages
    the donors first and loses it.
 2. **Per-entry weight of the null pattern.**  A weak knockdown's centred response is close to minus the
    line mean.  How "null" an entry is varies, and the stack has one global weight for it.

Both are tested as an upper bound: the correction's parameters are fitted *on the held-out entries
themselves*.  If the in-sample gain is small, the idea is dead and no honest version can do better.
"""
import sys

import numpy as np
import pandas as pd

from src import cv
from src.models.feat import ALL_LINES, PoolIndex


def zrows(Y):
    Y = np.nan_to_num(np.asarray(Y, dtype=np.float32), nan=0.0)
    Y = Y - Y.mean(axis=1, keepdims=True)
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


def donor_stats(pool, entries, scored_idx, c=20.0):
    """Per (entry, gene): weighted mean, weighted sd and total weight of the donors' standardised
    responses; plus the number of donors."""
    idx = PoolIndex(pool)
    D = idx.donors(entries)
    Y = zrows(pool.R[:, scored_idx])                 # row-standardised donor responses
    n = idx.n_cells
    w = (n / (n + c)) ** 2
    nd = (D >= 0).sum(axis=1)
    W = np.zeros((len(D), len(scored_idx)), dtype=np.float64)
    S1 = np.zeros_like(W)
    S2 = np.zeros_like(W)
    for j in range(D.shape[1]):
        sel = np.flatnonzero(D[:, j] >= 0)
        if not len(sel):
            continue
        y = Y[D[sel, j]]
        ww = w[D[sel, j]][:, None]
        W[sel] += ww
        S1[sel] += ww * y
        S2[sel] += ww * y * y
    mean = S1 / np.maximum(W, 1e-9)
    var = np.maximum(S2 / np.maximum(W, 1e-9) - mean ** 2, 0.0)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32), W.astype(np.float32), nd


def main(repeat=0, fold=0, model="stack_v2"):
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    part = folds[(folds["repeat"] == repeat) & (folds["fold"] == fold)]
    hidden = part["row"].to_numpy()
    pool = comp.train.subset(np.setdiff1d(np.arange(len(comp.train)), hidden))
    train = comp.train
    scored_idx = train.scored_idx

    q_lines = train.meta["line"].to_numpy()[hidden]
    q_genes = train.meta["target_gene"].to_numpy()[hidden]
    Ytrue = train.R[hidden][:, scored_idx]
    P = zrows(np.load(cv.PREDS_DIR / model / "oof.npy")[part.index.to_numpy()])
    base = cv.row_pearson(P, Ytrue).mean()
    print(f"repeat {repeat} fold {fold}: {len(hidden)} entries, {model} = {base:.4f}\n")

    mean, sd, W, nd = donor_stats(pool, list(zip(q_lines, q_genes)), scored_idx)
    print(f"donors: 1/2/3+ = {np.mean(nd == 1):.0%}/{np.mean(nd == 2):.0%}/{np.mean(nd >= 3):.0%}")

    # ---------- 1. per-gene shrinkage by donor disagreement
    # snr[i,j] = |mean| / (sd / sqrt(effective donors)) : how much the donors agree about gene j
    eff = np.maximum((W / np.maximum(W.max(axis=1, keepdims=True), 1e-9)), 1e-3)
    multi = nd >= 2
    raw = np.abs(mean) / (sd + 1e-3)
    u = (raw - raw.mean(axis=1, keepdims=True)) / (raw.std(axis=1, keepdims=True) + 1e-9)
    print("\n1. per-gene shrinkage  p[j] *= 1 + a * u[j]   (u = standardised donor agreement)")
    best = (base, 0.0)
    for a in (-0.4, -0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6):
        Q = P.copy()
        Q[multi] = P[multi] * (1.0 + a * u[multi])
        s = cv.row_pearson(Q, Ytrue).mean()
        best = max(best, (s, a))
        print(f"   a {a:>5}: {s:.4f}  ({s - base:+.4f})")
    print(f"   best in-sample a = {best[1]} -> {best[0]:.4f} ({best[0] - base:+.4f})")

    # same, but applied to the donor mean itself (where the effect should be largest)
    M = zrows(mean)
    bm = cv.row_pearson(M, Ytrue).mean()
    print(f"\n   donor mean alone {bm:.4f}")
    for a in (-0.4, -0.2, 0.2, 0.4, 0.6, 0.8):
        Q = M.copy()
        Q[multi] = M[multi] * (1.0 + a * u[multi])
        print(f"   a {a:>5}: {cv.row_pearson(Q, Ytrue).mean():.4f}")

    # ---------- 2. per-entry weight of the null pattern
    lm = pd.read_csv(cv.DATA_DIR / "line_mean_response.csv", index_col=0)
    # recompute from the pool so the hidden entry never enters its own line mean
    null = {}
    for line in cv.SCORED_LINES:
        rows = np.flatnonzero(pool.meta["line"].to_numpy() == line)
        m = np.nanmean(pool.R[rows][:, scored_idx], axis=0)
        null[line] = -(m - m.mean()) / (m.std() + 1e-9)
    N = np.stack([null[l] for l in q_lines]).astype(np.float32)
    print(f"\n2. null pattern: corr(truth, null) mean {np.mean(cv.row_pearson(N, Ytrue)):.3f}, "
          f"share > 0.8: {np.mean(cv.row_pearson(N, Ytrue) > 0.8):.0%}")
    print("   p + c * null, one global c:")
    for c in (-0.1, -0.05, 0.0, 0.05, 0.1, 0.2):
        print(f"   c {c:>6}: {cv.row_pearson(P + c * N, Ytrue).mean():.4f}")
    # oracle per-entry c: the upper bound of any nullness predictor
    grid = np.linspace(-0.6, 0.6, 49)
    rows = np.stack([cv.row_pearson(P + c * N, Ytrue) for c in grid])
    print(f"   oracle per-entry c: {rows.max(axis=0).mean():.4f} "
          f"(+{rows.max(axis=0).mean() - base:.4f}); best c spread "
          f"{np.percentile(grid[rows.argmax(axis=0)], [10, 50, 90])}")

    # is the oracle c predictable from the donors' own nullness?
    c_star = grid[rows.argmax(axis=0)]
    dmean = zrows(mean)
    dnull = np.sum(dmean * N, axis=1) / (np.linalg.norm(dmean, axis=1) * np.linalg.norm(N, axis=1) + 1e-9)
    pnull = np.sum(P * N, axis=1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(N, axis=1) + 1e-9)
    print(f"   corr(oracle c, donors' nullness) {np.corrcoef(c_star, dnull)[0, 1]:+.2f}; "
          f"corr(oracle c, prediction's nullness) {np.corrcoef(c_star, pnull)[0, 1]:+.2f}")
    for a in (-0.2, -0.1, 0.1, 0.2):
        for b in (-0.2, -0.1, 0.0, 0.1):
            c = a * dnull + b
            s = cv.row_pearson(P + c[:, None] * N, Ytrue).mean()
            if s > base + 0.0005:
                print(f"   c = {a} * donor-nullness + {b}: {s:.4f} ({s - base:+.4f})")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(int(args[0]) if args else 0, int(args[1]) if len(args) > 1 else 0,
         args[2] if len(args) > 2 else "stack_v2")
