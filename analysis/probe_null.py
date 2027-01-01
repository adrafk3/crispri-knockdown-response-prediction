"""Probe 11: the null pattern, done right.

The response of an entry is log-fold-change minus the line's mean response over the released entries.
A knockdown that does nothing therefore has centred response ~ -m_L exactly, with m_L the vector in
line_mean_response.csv.  (Minus the mean of the *centred* responses is zero by construction and is not
the null pattern -- that was the mistake in probe 3.)

How much of each entry's truth lies along -m_L, how much of our prediction does, and is the difference
predictable from the donors?
"""
import numpy as np
import pandas as pd
from src import cv
from src.models.feat import PoolIndex, donor_profile


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


comp = cv.load_data(); folds = cv.load_folds(comp); train = comp.train; si = train.scored_idx
lm = pd.read_csv(cv.DATA_DIR / "line_mean_response.csv", index_col=0)
lm = lm[train.genes] if list(lm.columns)[:3] == train.genes[:3] else lm.reindex(columns=train.genes)
NULL = {l: unit(-lm.loc[l].to_numpy()[si]) for l in cv.SCORED_LINES}

rows = folds["row"].to_numpy()
Y = train.R[rows][:, si]
Yz = unit(np.nan_to_num(Y))
lines = folds["line"].to_numpy()
N = np.stack([NULL[l] for l in lines])
P = unit(np.load(cv.PREDS_DIR / "stack_v2" / "oof.npy"))
base = cv.row_pearson(P, Y)

t = np.sum(Yz * N, axis=1)          # the truth's nullness
p = np.sum(P * N, axis=1)           # the prediction's nullness
print(f"stack_v2 CV {base.mean():.4f}")
print(f"\n{'line':<9}{'n':>6}{'truth nullness':>16}{'pred nullness':>15}{'corr(t,p)':>11}"
      f"{'slope t~p':>11}{'share t>0.8':>12}")
for line in cv.SCORED_LINES:
    m = lines == line
    sl = np.sum(t[m] * p[m]) / np.sum(p[m] ** 2)
    print(f"{line:<9}{m.sum():>6}{t[m].mean():>16.3f}{p[m].mean():>15.3f}"
          f"{np.corrcoef(t[m], p[m])[0, 1]:>11.2f}{sl:>11.2f}{np.mean(t[m] > 0.8):>12.0%}")

# ---- recalibrate the nullness: p' = p + a_L * n_L, a fitted per line on the OOF rows (in-sample bound)
print("\nadding a * null to the prediction (per line, fitted on these rows = upper bound):")
best = {}
for line in cv.SCORED_LINES:
    m = lines == line
    grid = np.arange(-0.4, 0.61, 0.02)
    sc = [cv.row_pearson(P[m] + a * N[m], Y[m]).mean() for a in grid]
    a = grid[int(np.argmax(sc))]
    best[line] = a
    print(f"  {line:<9} a {a:+.2f}: {max(sc):.4f} vs {base[m].mean():.4f} ({max(sc) - base[m].mean():+.4f})")
Q = P + np.array([best[l] for l in lines])[:, None] * N
print(f"  all lines: {cv.row_pearson(Q, Y).mean():.4f} ({cv.row_pearson(Q, Y).mean() - base.mean():+.4f})")

# ---- is the *residual* nullness predictable from the donors?
comp_meta = train.meta
lookup = {k: i for i, k in enumerate(zip(comp_meta["line"], comp_meta["target_gene"]))}
nc = comp_meta["n_cells"].to_numpy().astype(np.float64)
Rz = unit(np.nan_to_num(np.asarray(train.R[:, si])))
NULL_ALL = {l: unit(-lm.loc[l].to_numpy()[si]) for l in cv.SCORED_LINES + cv.EXTRA_LINES}
dn = np.zeros(len(rows))
for i, (line, gene) in enumerate(zip(lines, folds["target_gene"].to_numpy())):
    ds = [(l, lookup[(l, gene)]) for l in cv.SCORED_LINES + cv.EXTRA_LINES
          if l != line and (l, gene) in lookup and lookup[(l, gene)] != rows[i]]
    if ds:
        w = np.array([nc[j] / (nc[j] + 20) for _, j in ds])
        dn[i] = np.sum(w * np.array([Rz[j] @ NULL_ALL[l] for l, j in ds])) / w.sum()
print(f"\ncorr(truth nullness, donors' nullness) {np.corrcoef(t, dn)[0, 1]:.2f}; "
      f"corr(pred nullness, donors' nullness) {np.corrcoef(p, dn)[0, 1]:.2f}")
resid = t - p
print(f"corr(t - p, donors' nullness) {np.corrcoef(resid, dn)[0, 1]:.2f}, "
      f"corr(t - p, pred nullness) {np.corrcoef(resid, p)[0, 1]:.2f}")
for line in cv.SCORED_LINES:
    m = lines == line
    print(f"  {line:<9} corr(t,dn) {np.corrcoef(t[m], dn[m])[0, 1]:.2f}  "
          f"corr(p,dn) {np.corrcoef(p[m], dn[m])[0, 1]:.2f}  "
          f"corr(t-p,dn) {np.corrcoef(resid[m], dn[m])[0, 1]:.2f}")
