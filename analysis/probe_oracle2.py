"""Probe 6b: an honest oracle. Neighbours are chosen with the truth on one half of the scored genes
and the prediction is scored on the other half, so the selection cannot fit the noise it is scored on."""
import sys
import numpy as np
from src import cv
from src.models.feat import PoolIndex, donor_latent
from src.models.symkrr import svd_parts


def zrows(Y, mask=None):
    Y = np.nan_to_num(np.asarray(Y, dtype=np.float32), nan=0.0)
    if mask is not None:
        Y = Y[:, mask]
    Y = Y - Y.mean(axis=1, keepdims=True)
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


def main(repeat=0, fold=0):
    comp = cv.load_data(); folds = cv.load_folds(comp)
    part = folds[(folds["repeat"] == repeat) & (folds["fold"] == fold)]
    hidden = part["row"].to_numpy()
    pool = comp.train.subset(np.setdiff1d(np.arange(len(comp.train)), hidden))
    train = comp.train; si = train.scored_idx
    idx = PoolIndex(pool)
    rng = np.random.default_rng(0)
    half = rng.permutation(len(si))
    A, B = np.sort(half[:250]), np.sort(half[250:])

    q_lines = train.meta["line"].to_numpy()[hidden]; q_genes = train.meta["target_gene"].to_numpy()[hidden]
    q_cells = train.meta["n_cells"].to_numpy()[hidden]
    Y = train.R[hidden][:, si]
    YA, YB = zrows(Y, A), Y[:, B]
    T = np.asarray(pool.R[:, si]); TA, TB = zrows(T, A), zrows(T, B)
    Z, _ = svd_parts(pool, 512)
    n = idx.n_cells
    zp, _, _ = donor_latent(Z, idx.donors(list(zip(idx.lines, idx.genes))), ((n/(n+20))**2).astype(np.float32))
    zq, _, _ = donor_latent(Z, idx.donors(list(zip(q_lines, q_genes))), ((n/(n+20))**2).astype(np.float32))

    P = np.load(cv.PREDS_DIR / "stack_v2" / "oof.npy")[part.index.to_numpy()][:, B]
    base = cv.row_pearson(P, YB)
    rows = {"stack_v2": base}
    for k in (3, 10, 30):
        for name, sel_sim in (("oracle(half A)", None), ("donor latent", "z")):
            pred = np.zeros((len(hidden), len(B)), dtype=np.float32)
            for i in range(len(hidden)):
                sel = np.flatnonzero((idx.lines == q_lines[i]) & (idx.genes != q_genes[i]))
                s = (TA[sel] @ YA[i]) if sel_sim is None else (zp[sel] @ zq[i])
                top = np.argsort(-s)[:k]
                w = np.maximum(s[top], 0.0)
                pred[i] = (w[:, None] * TB[sel[top]]).sum(axis=0)
            rows[f"{name} top-{k}"] = cv.row_pearson(pred, YB)
    q = np.quantile(q_cells, [0.25, 0.5, 0.75]); bucket = np.digitize(q_cells, q)
    print(f"scored on 250 held-out genes only\n{'':<24}{'all':>8}" + "".join(f"{b:>9}" for b in
          (f"n<{int(q[0])}", f"n<{int(q[1])}", f"n<{int(q[2])}", f"n>={int(q[2])}")))
    for name, s in rows.items():
        print(f"{name:<24}{s.mean():>8.4f}" + "".join(f"{s[bucket == b].mean():>9.4f}" for b in range(4)))


main(*[int(x) for x in sys.argv[1:]])
