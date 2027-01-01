"""Probe 10: why is Jurkat so much worse than K562?"""
import numpy as np
from src import cv
from src.models.feat import PoolIndex, donor_latent, latents


def zrows(Y):
    Y = np.nan_to_num(np.asarray(Y, dtype=np.float32), nan=0.0)
    Y = Y - Y.mean(axis=1, keepdims=True)
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


comp = cv.load_data(); folds = cv.load_folds(comp); train = comp.train; si = train.scored_idx
meta = train.meta
print("cells per entry, by line (median / mean / share below 50):")
for line in cv.SCORED_LINES + cv.EXTRA_LINES:
    n = meta.loc[meta["line"] == line, "n_cells"].to_numpy()
    print(f"  {line:<9}{len(n):>6} entries   median {int(np.median(n)):>5}   mean {n.mean():>7.0f}"
          f"   below 50: {np.mean(n < 50):.0%}")
# per-line: signal fraction of the response (how much of a row's variance survives averaging)
R = np.nan_to_num(np.asarray(train.R), nan=0.0)
print("\nper line: total row variance and the part explained by the line's top-50 PCs")
for line in cv.SCORED_LINES:
    rows = np.flatnonzero(meta["line"].to_numpy() == line)
    B = R[rows][:, si]
    B = B - B.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(B, compute_uv=False)
    print(f"  {line:<9} rms {np.sqrt((B ** 2).mean()):.4f}   top-50 PCs hold "
          f"{(sv[:50] ** 2).sum() / (sv ** 2).sum():.2f} of the variance")

# honest oracle per line on repeat 0 fold 0 + model scores on all OOF rows
part = folds[(folds["repeat"] == 0) & (folds["fold"] == 0)]
hidden = part["row"].to_numpy()
pool = train.subset(np.setdiff1d(np.arange(len(train)), hidden))
idx = PoolIndex(pool)
rng = np.random.default_rng(0); half = rng.permutation(len(si))
A, B_ = np.sort(half[:250]), np.sort(half[250:])
Y = train.R[hidden][:, si]
YA = zrows(Y[:, A]); YB = Y[:, B_]
T = np.asarray(pool.R[:, si]); TA, TB = zrows(T[:, A]), zrows(T[:, B_])
q_lines = meta["line"].to_numpy()[hidden]; q_genes = meta["target_gene"].to_numpy()[hidden]
orc = np.zeros((len(hidden), len(B_)), dtype=np.float32)
for i in range(len(hidden)):
    sel = np.flatnonzero((idx.lines == q_lines[i]) & (idx.genes != q_genes[i]))
    s = TA[sel] @ YA[i]; top = np.argsort(-s)[:10]
    orc[i] = (np.maximum(s[top], 0)[:, None] * TB[sel[top]]).sum(axis=0)
so = cv.row_pearson(orc, YB)
P = np.load(cv.PREDS_DIR / "stack_v2" / "oof.npy")[part.index.to_numpy()][:, B_]
sp = cv.row_pearson(P, YB)
print("\nhonest oracle (select on 250 genes, score on the other 250), fold 0:")
for line in cv.SCORED_LINES:
    m = q_lines == line
    print(f"  {line:<9} stack {sp[m].mean():.4f}   oracle {so[m].mean():.4f}   "
          f"headroom {so[m].mean() - sp[m].mean():+.4f}   n={m.sum()}")

# cross-line agreement of the same knockdown, restricted to well-measured pairs
print("\ncorrelation of the same knockdown in two lines (entries with n_cells >= 200 on both):")
lookup = {k: i for i, k in enumerate(zip(meta["line"], meta["target_gene"]))}
nc = meta["n_cells"].to_numpy()
Rz = zrows(R[:, si])
for a in cv.SCORED_LINES:
    out = []
    for b in cv.SCORED_LINES + cv.EXTRA_LINES:
        if a == b:
            out.append("   . ")
            continue
        pairs = [(lookup[(a, g)], lookup[(b, g)]) for g in set(meta.loc[meta["line"] == a, "target_gene"])
                 & set(meta.loc[meta["line"] == b, "target_gene"])]
        pairs = [(i, j) for i, j in pairs if nc[i] >= 200 and nc[j] >= 200]
        out.append(f"{np.mean([Rz[i] @ Rz[j] for i, j in pairs]):.2f}" if len(pairs) > 30 else "  -  ")
    print(f"  {a:<9}" + "  ".join(f"{x:>5}" for x in out) + "     (" +
          " ".join(cv.SCORED_LINES + cv.EXTRA_LINES) + ")")
