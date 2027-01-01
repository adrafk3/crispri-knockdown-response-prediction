"""Is the gene latent space built from the wrong matrix?

`feat.latents` runs a truncated SVD on the pool's raw response matrix (NaN -> 0), with no row
normalisation and no reliability weighting. Two consequences, both of the same kind as the unweighted donor
average of step 5c:

  * the metric only ever sees a row's *pattern*, but the SVD's subspace is driven by row *magnitude*, so
    large-response entries decide the gene space;
  * an entry pooled from 20 cells is mostly noise and carries exactly the same weight as one pooled from
    3,789 cells.

Those latents feed every kernel and transfer model in the stack (`gkrr`, `mkrr`, `xfer`, `tensor`, `attn`),
and `gkrr_a` holds the largest stack weight. This screens three input matrices on one fold, scoring each by
how well a plain donor-latent KNN predicts the held-out entries -- the same yardstick `probe_nn.py` used.

    python probe_lat.py [rank] [repeat] [fold]
"""

import sys

import numpy as np
from sklearn.decomposition import TruncatedSVD

from src import cv
from src.models.feat import PoolIndex
from src.models.stack import masks_for, prepared

RANK = int(sys.argv[1]) if len(sys.argv) > 1 else 256
REPEAT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
FOLD = int(sys.argv[3]) if len(sys.argv) > 3 else 0


def build(R, cells, kind, c=20.0, p=1.0):
    """The matrix the SVD is run on."""
    M = np.nan_to_num(np.asarray(R, dtype=np.float64), nan=0.0)
    if kind == "raw":
        return M
    M = M - M.mean(axis=1, keepdims=True)
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    if kind == "unit":
        return M
    w = (cells / (cells + c)) ** p
    return M * w[:, None]


def main():
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    sel = (folds["repeat"].to_numpy() == REPEAT) & (folds["fold"].to_numpy() == FOLD)
    rows = folds["row"].to_numpy()[sel]
    q_lines = folds["line"].to_numpy()[sel]
    q_genes = folds["target_gene"].to_numpy()[sel]
    keep = np.ones(len(comp.train.meta), dtype=bool)
    keep[rows] = False
    pool = comp.train.subset(np.flatnonzero(keep))     # the held-out entries vanish completely

    truth = comp.train.Y[rows]
    mask = masks_for(q_genes, comp.train.scored_genes, truth)
    Yz = prepared(np.nan_to_num(truth, nan=0.0), mask)

    index = PoolIndex(pool)
    cells = index.n_cells.astype(np.float64)
    R = pool.R
    Yscored = np.asarray(pool.Y, dtype=np.float64)
    p_lines = pool.meta["line"].to_numpy()
    p_genes = pool.meta["target_gene"].to_numpy()
    where = {(l, g): i for i, (l, g) in enumerate(zip(p_lines, p_genes))}

    print(f"pool {R.shape}, {sel.sum()} held-out queries, rank {RANK}, repeat {REPEAT} fold {FOLD}")
    print(f"{'matrix':<16}{'top-10 KNN':>12}{'top-30':>10}{'top-100':>10}")
    for kind in ("raw", "unit", "unit+rel"):
        M = build(R, cells, kind)
        Z = TruncatedSVD(RANK, random_state=0, n_iter=4).fit_transform(M)
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        # a query's own representation: the mean latent of its donors, as every model builds it
        out = {}
        for k in (10, 30, 100):
            scores = []
            for i, (line, gene) in enumerate(zip(q_lines, q_genes)):
                donors = [where[(s, gene)] for s in cv.SCORED_LINES + cv.EXTRA_LINES
                          if s != line and (s, gene) in where]
                if not donors:
                    continue
                z = Z[donors].mean(axis=0)
                z /= np.linalg.norm(z) + 1e-12
                same = np.flatnonzero(p_lines == line)
                sim = Z[same] @ z
                top = same[np.argsort(-sim)[:k]]
                pred = Yscored[top].mean(axis=0)
                pred = np.nan_to_num(pred, nan=0.0)
                pred = np.where(mask[i], pred, 0.0)
                pred = pred - pred.sum() / mask[i].sum()
                pred = np.where(mask[i], pred, 0.0)
                n = np.linalg.norm(pred)
                if n > 1e-9:
                    scores.append(float(pred @ Yz[i] / n))
            out[k] = np.mean(scores)
        print(f"{kind:<16}{out[10]:>12.4f}{out[30]:>10.4f}{out[100]:>10.4f}")


if __name__ == "__main__":
    main()
