"""Probe 8: a per-gene noise model, and Wiener filtering of the donors.

Every entry is a pseudobulk of n cells, so gene j's measured response is signal + noise whose variance
falls like 1/n.  Across the ~1,200 entries of a line that is directly estimable: regress R[i,j]^2 on
(1, 1/n_i) and read off the signal variance s_j and the noise coefficient v_j.  (The responses are
centred per line, so E[R[i,j]] = 0 and the squared value is an unbiased estimate of the variance.)

With those, the optimal linear estimate of entry i's true response at gene j is the Wiener gain
    W[i,j] = s_j / (s_j + v_j / n_i)
times the measurement -- small for a lowly expressed gene in an entry pooled from few cells, close to 1
for a well-measured one.  Filtering the donors before they are compared should sharpen the similarity
exactly where our score collapses: the entries whose cell count, and whose donors' cell counts, are low.
"""
import sys
import numpy as np
from src import cv
from src.models.feat import PoolIndex, donor_latent, latents


def zrows(Y):
    Y = np.nan_to_num(np.asarray(Y, dtype=np.float32), nan=0.0)
    Y = Y - Y.mean(axis=1, keepdims=True)
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


def noise_model(pool):
    """s[line, gene] and v[line, gene] from the 1/n dependence of the squared response."""
    lines = pool.meta["line"].to_numpy()
    n = pool.meta["n_cells"].to_numpy().astype(np.float64)
    R = np.nan_to_num(np.asarray(pool.R), nan=0.0).astype(np.float64)
    s = {}
    v = {}
    for line in np.unique(lines):
        rows = np.flatnonzero(lines == line)
        x = 1.0 / n[rows]
        X = np.stack([np.ones(len(rows)), x], axis=1)
        Y = R[rows] ** 2
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        s[line] = np.maximum(coef[0], 1e-8)
        v[line] = np.maximum(coef[1], 0.0)
    return s, v


def main(repeat=0, fold=0, k=10):
    comp = cv.load_data(); folds = cv.load_folds(comp)
    part = folds[(folds["repeat"] == repeat) & (folds["fold"] == fold)]
    hidden = part["row"].to_numpy()
    pool = comp.train.subset(np.setdiff1d(np.arange(len(comp.train)), hidden))
    train = comp.train; si = train.scored_idx
    idx = PoolIndex(pool)
    s, v = noise_model(pool)
    line0 = "K562"
    frac = v[line0] / (s[line0] + v[line0] / 100.0)
    print(f"noise model: at n=100, median Wiener gain {np.median(s[line0] / (s[line0] + v[line0] / 100)):.2f}"
          f"  at n=20 {np.median(s[line0] / (s[line0] + v[line0] / 20)):.2f}"
          f"  at n=500 {np.median(s[line0] / (s[line0] + v[line0] / 500)):.2f}")

    q_lines = train.meta["line"].to_numpy()[hidden]
    q_genes = train.meta["target_gene"].to_numpy()[hidden]
    q_cells = train.meta["n_cells"].to_numpy()[hidden]
    Ytrue = train.R[hidden][:, si]; Yz = zrows(Ytrue)
    Tz = zrows(pool.R[:, si])
    n = idx.n_cells
    w_donor = ((n / (n + 20.0)) ** 2).astype(np.float32)
    Dp = idx.donors(list(zip(idx.lines, idx.genes)))
    Dq = idx.donors(list(zip(q_lines, q_genes)))
    qt = np.quantile(q_cells, [0.25, 0.5, 0.75]); bucket = np.digitize(q_cells, qt)

    def report(name, pred):
        sc = cv.row_pearson(pred, Ytrue)
        print(f"{name:<30}{sc.mean():>8.4f}" + "".join(f"{sc[bucket == b].mean():>9.4f}" for b in range(4)),
              flush=True)

    print(f"{'':<30}{'all':>8}" + "".join(f"{b:>9}" for b in
          (f"n<{int(qt[0])}", f"n<{int(qt[1])}", f"n<{int(qt[2])}", f"n>={int(qt[2])}")))
    P = zrows(np.load(cv.PREDS_DIR / "stack_v2" / "oof.npy")[part.index.to_numpy()])
    report("stack_v2", P)

    R = np.nan_to_num(np.asarray(pool.R), nan=0.0)
    for p in (0.0, 0.5, 1.0, 2.0):
        if p == 0.0:
            Rf = R
        else:
            G = np.empty_like(R)
            for line in np.unique(idx.lines):
                rows = np.flatnonzero(idx.lines == line)
                G[rows] = (s[line] / (s[line] + v[line] / n[rows][:, None])) ** p
            Rf = R * G
        Z = latents(pool, 512, use_cache=False, matrix=Rf, tag=f"_w{p}")
        zp, _, _ = donor_latent(Z, Dp, w_donor)
        zq, _, _ = donor_latent(Z, Dq, w_donor)
        pred = np.zeros((len(hidden), len(si)), dtype=np.float32)
        for i in range(len(hidden)):
            sel = np.flatnonzero((idx.lines == q_lines[i]) & (idx.genes != q_genes[i]))
            sim = zp[sel] @ zq[i]
            top = np.argsort(-sim)[:k]
            ww = np.maximum(sim[top], 0.0)
            pred[i] = (ww[:, None] * Tz[sel[top]]).sum(axis=0)
        report(f"knn-{k}, Wiener^{p} latents", pred)


main(*[int(x) for x in sys.argv[1:]])
