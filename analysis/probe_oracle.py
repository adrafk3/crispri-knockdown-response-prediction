"""Probe 6: where is the ceiling?

Our models predict a held-out entry as a weighted combination of pool entries.  Two oracles bound what
any such model could reach, by choosing the combination with the truth in hand:

 * **oracle in-line neighbours** -- the k entries of the *target line* whose true responses correlate
   best with the held-out truth, averaged.  Any model that works by finding similar knockdowns inside
   the line is bounded by this.  If it is far above us, the bottleneck is how we describe a gene; if it
   is close, the reference set itself is exhausted and no better descriptor can help.
 * **oracle donor** -- the single best of the query's own donors, and the best linear map of them.

Both are reported next to the real models on the same entries, split by the target's cell count (the
truth of a low-cell entry is noisy, so its ceiling is low for reasons no model can fix).
"""
import sys

import numpy as np

from src import cv


def zrows(Y):
    Y = np.nan_to_num(np.asarray(Y, dtype=np.float32), nan=0.0)
    Y = Y - Y.mean(axis=1, keepdims=True)
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


def main(repeat=0, fold=0):
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    part = folds[(folds["repeat"] == repeat) & (folds["fold"] == fold)]
    hidden = part["row"].to_numpy()
    pool = comp.train.subset(np.setdiff1d(np.arange(len(comp.train)), hidden))
    train = comp.train
    si = train.scored_idx

    q_lines = train.meta["line"].to_numpy()[hidden]
    q_genes = train.meta["target_gene"].to_numpy()[hidden]
    q_cells = train.meta["n_cells"].to_numpy()[hidden]
    Ytrue = train.R[hidden][:, si]
    Yz = zrows(Ytrue)
    P = zrows(np.load(cv.PREDS_DIR / "stack_v2" / "oof.npy")[part.index.to_numpy()])
    print(f"repeat {repeat} fold {fold}: {len(hidden)} entries, stack_v2 {cv.row_pearson(P, Ytrue).mean():.4f}")

    plines = pool.meta["line"].to_numpy()
    pgenes = pool.meta["target_gene"].to_numpy()
    Tz = zrows(pool.R[:, si])

    out = {}
    for k in (1, 3, 10, 30, 100):
        pred = np.zeros_like(P)
        for i in range(len(hidden)):
            sel = np.flatnonzero((plines == q_lines[i]) & (pgenes != q_genes[i]))
            r = Tz[sel] @ Yz[i]
            top = sel[np.argsort(-r)[:k]]
            w = np.maximum(Tz[top] @ Yz[i], 0.0)
            pred[i] = (w[:, None] * Tz[top]).sum(axis=0)
        out[f"oracle in-line top-{k}"] = cv.row_pearson(pred, Ytrue)

    # oracle over *all* lines' references (what gkrr's reference set could give at best)
    for k in (10, 30):
        pred = np.zeros_like(P)
        for i in range(len(hidden)):
            sel = np.flatnonzero(pgenes != q_genes[i])
            r = Tz[sel] @ Yz[i]
            top = sel[np.argsort(-r)[:k]]
            w = np.maximum(Tz[top] @ Yz[i], 0.0)
            pred[i] = (w[:, None] * Tz[top]).sum(axis=0)
        out[f"oracle any-line top-{k}"] = cv.row_pearson(pred, Ytrue)

    # the query's own donors
    lookup = {key: i for i, key in enumerate(zip(plines, pgenes))}
    best_d, mean_d = np.zeros_like(P), np.zeros_like(P)
    for i in range(len(hidden)):
        d = [lookup[(l, q_genes[i])] for l in cv.SCORED_LINES + cv.EXTRA_LINES
             if (l, q_genes[i]) in lookup and l != q_lines[i]]
        if not d:
            continue
        r = Tz[d] @ Yz[i]
        best_d[i] = Tz[d[int(np.argmax(r))]]
        mean_d[i] = Tz[d].mean(axis=0)
    out["oracle best single donor"] = cv.row_pearson(best_d, Ytrue)
    out["plain donor mean"] = cv.row_pearson(mean_d, Ytrue)
    out["stack_v2"] = cv.row_pearson(P, Ytrue)

    q = np.quantile(q_cells, [0.25, 0.5, 0.75])
    bucket = np.digitize(q_cells, q)
    print(f"\n{'':<26}{'all':>8}" + "".join(f"{f'n<{int(q[0])}':>9}" if b == 0 else
          (f"{f'n<{int(q[b])}':>9}" if b < 3 else f"{f'n>={int(q[2])}':>9}") for b in range(4)))
    for name, s in out.items():
        print(f"{name:<26}{s.mean():>8.4f}" + "".join(f"{s[bucket == b].mean():>9.4f}" for b in range(4)))


if __name__ == "__main__":
    main(*[int(x) for x in sys.argv[1:]])
