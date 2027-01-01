"""Probe: is the *column* of a knocked-down gene (how that gene responds to every other knockdown of
the target line) a useful description of it?

Every model so far describes a knockdown by its donors' responses (its rows in the other lines). The
column is orthogonal information available at prediction time: for a query (L, g), column g of the
pool's line-L block is fully observed (the query's own entry is not in the pool).

Questions
 1. Does column similarity between two knockdowns of a line predict their row similarity?
 2. Can a kernel smoother over the column similarity predict a held-out entry at all?
 3. Is what it predicts different from what the donor-based models already predict?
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
    pool_rows = np.setdiff1d(np.arange(len(comp.train)), hidden)
    pool = comp.train.subset(pool_rows)
    train = comp.train

    gene_pos = {g: i for i, g in enumerate(train.genes)}
    scored_idx = train.scored_idx
    print(f"repeat {repeat} fold {fold}: {len(hidden)} held-out, pool {len(pool)}")

    # ---- per line: column matrix (entries x genes) and row matrix
    lines = pool.meta["line"].to_numpy()
    kd = pool.meta["target_gene"].to_numpy()
    ncells = pool.meta["n_cells"].to_numpy().astype(np.float32)

    # row-standardise every pool entry so that strong knockdowns do not dominate the columns
    Rz = zrows(pool.R)

    q_lines = train.meta["line"].to_numpy()[hidden]
    q_genes = train.meta["target_gene"].to_numpy()[hidden]
    Ytrue = train.R[hidden][:, scored_idx]

    stats = []
    preds = np.zeros((len(hidden), len(scored_idx)), dtype=np.float32)
    for line in cv.SCORED_LINES:
        rows = np.flatnonzero(lines == line)
        if not len(rows):
            continue
        B = Rz[rows]                       # (n_L, 6546) row-standardised responses of this line
        w = (ncells[rows] / (ncells[rows] + 20.0))          # reliability of each entry
        # column of gene j = B[:, j], weighted-standardised over the entries of the line
        C = B * w[:, None]
        C = C - C.mean(axis=0, keepdims=True)
        C /= (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)   # (n_L, 6546) unit columns

        has = np.array([g in gene_pos for g in kd[rows]])
        rows = rows[has]
        B, C, w = B[has], C[has], w[has]
        C = C - C.mean(axis=0, keepdims=True)
        C /= (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
        ref_kd = kd[rows]
        ref_cols = np.array([gene_pos[g] for g in ref_kd])       # column of each reference's own gene
        # similarity between two knockdowns of this line, from their columns
        Cref = C[:, ref_cols]                                    # (n_L, n_refs)
        S_col = (Cref.T @ Cref).astype(np.float32)               # (n_refs, n_refs)
        np.fill_diagonal(S_col, 0.0)

        # row similarity of the same pairs (on all measured genes)
        Bz = B                                                   # already row-standardised
        S_row = (Bz @ Bz.T).astype(np.float32)
        np.fill_diagonal(S_row, 0.0)

        iu = np.triu_indices(len(rows), 1)
        a, b = S_col[iu], S_row[iu]
        r = float(np.corrcoef(a, b)[0, 1])
        k = max(1, int(0.001 * len(a)))
        top = np.argpartition(-a, k)[:k]
        stats.append((line, len(rows), r, float(b[top].mean()), float(b.mean()), float(np.std(b))))

        # ---- prediction of the held-out entries of this line from the column kernel
        q = np.flatnonzero((q_lines == line) & np.array([g in gene_pos for g in q_genes]))
        if not len(q):
            continue
        qcols = np.array([gene_pos[g] for g in q_genes[q]])
        Sq = (C[:, qcols].T @ Cref).astype(np.float32)           # (n_q, n_refs)
        same = q_genes[q][:, None] == ref_kd[None, :]
        Sq[same] = 0.0
        T = zrows(pool.R[rows][:, scored_idx])
        for tag, K in (("knn30", None),):
            kk = Sq.copy()
            kth = np.partition(kk, -30, axis=1)[:, -30][:, None]
            kk = np.where(kk >= kth, np.maximum(kk, 0.0) ** 2, 0.0)
            preds[q] = kk @ T

    print(f"\n{'line':<8}{'refs':>6}{'corr(col-sim,row-sim)':>24}{'row-sim of top 0.1% col pairs':>32}"
          f"{'mean':>8}{'sd':>8}")
    for line, n, r, top, mean, sd in stats:
        print(f"{line:<8}{n:>6}{r:>24.3f}{top:>32.3f}{mean:>8.3f}{sd:>8.3f}")

    score = cv.row_pearson(preds, Ytrue)
    print(f"\ncolumn-kernel KNN-30 prediction: mean Pearson {score.mean():.4f} "
          f"(non-zero rows {np.mean(np.ptp(preds, axis=1) > 0):.2f})")

    # reference points on the same rows
    oof_rows = part.index.to_numpy()
    for name in ("donor_mean", "gkrr_a", "stack_v2"):
        try:
            P = np.load(cv.PREDS_DIR / name / "oof.npy")[oof_rows]
        except FileNotFoundError:
            continue
        s = cv.row_pearson(P, Ytrue)
        both = cv.row_pearson(zrows(P) + 0.3 * zrows(preds), Ytrue)
        print(f"  {name:<12} {s.mean():.4f}   + 0.3 x column kernel: {both.mean():.4f}   "
              f"per-row corr of scores {np.corrcoef(s, score)[0, 1]:.2f}")


if __name__ == "__main__":
    main(*[int(x) for x in sys.argv[1:]])
