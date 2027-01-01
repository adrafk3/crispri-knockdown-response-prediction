"""Probe 11b: rescale the prediction's component along the null pattern.

The prediction's projection on -m_L is systematically larger than the truth's (0.31 vs 0.20 in K562) and
the regression slope of one on the other is 0.54-0.74.  So the operation to test is not "add a multiple
of the null pattern" but "shrink the component that is already there":

        p' = p - b * <p, n> n        (b = 0 keeps the prediction, b = 1 removes the null component)

fitted per line, both in-sample (an upper bound) and cross-fitted over the gene-grouped splits (honest).
"""
import sys
import numpy as np
import pandas as pd
from src import cv


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def run(model="stack_v2"):
    comp = cv.load_data(); folds = cv.load_folds(comp); train = comp.train; si = train.scored_idx
    lm = pd.read_csv(cv.DATA_DIR / "line_mean_response.csv", index_col=0).reindex(columns=train.genes)
    NULL = {l: unit(-lm.loc[l].to_numpy()[si]) for l in cv.SCORED_LINES}
    rows = folds["row"].to_numpy()
    Y = train.R[rows][:, si]
    lines = folds["line"].to_numpy()
    N = np.stack([NULL[l] for l in lines])
    P = unit(np.load(cv.PREDS_DIR / model / "oof.npy"))
    base = cv.row_pearson(P, Y)
    proj = np.sum(P * N, axis=1)[:, None]
    print(f"{model}: CV {base.mean():.4f}")

    grid = np.arange(-0.4, 0.81, 0.05)
    print(f"\n{'b':>6}" + "".join(f"{l:>10}" for l in cv.SCORED_LINES) + f"{'all':>10}")
    for b in grid:
        Q = P - b * proj * N
        s = cv.row_pearson(Q, Y)
        print(f"{b:>6.2f}" + "".join(f"{s[lines == l].mean():>10.4f}" for l in cv.SCORED_LINES)
              + f"{s.mean():>10.4f}")

    # per-line b, cross-fitted over the gene-grouped splits (rule 3)
    oof = np.zeros(len(rows))
    for tr, te in cv.gene_splits(folds):
        for l in cv.SCORED_LINES:
            mtr = tr[lines[tr] == l]
            sc = [cv.row_pearson(P[mtr] - b * proj[mtr] * N[mtr], Y[mtr]).mean() for b in grid]
            b = grid[int(np.argmax(sc))]
            mte = te[lines[te] == l]
            oof[mte] = cv.row_pearson(P[mte] - b * proj[mte] * N[mte], Y[mte])
    print(f"\ncross-fitted per-line b: {oof.mean():.4f} ({oof.mean() - base.mean():+.4f})")
    d = oof - base
    print(f"  paired difference {d.mean():+.5f}, gene-bootstrap SE "
          f"{np.std([d[np.random.default_rng(k).choice(len(d), len(d))].mean() for k in range(400)]):.5f}")


for m in sys.argv[1:] or ["stack_v2"]:
    run(m)
