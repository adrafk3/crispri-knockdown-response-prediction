"""Probe 7: which legitimate similarity finds the right in-line neighbours?

Probe 6 showed that averaging the ten entries of the target line whose true responses are closest to the
held-out truth scores 0.76 against our 0.68.  The references exist; the question is how well each
*available* description of a knocked-down gene recovers them.  Every similarity below is scored the same
way -- take its top-k entries of the target line, average them with positive weights -- so the numbers
are comparable with each other and with the oracle.
"""
import sys

import numpy as np

from src import cv
from src.models.feat import ALL_LINES, PoolIndex, donor_latent, latents
from src.models.symkrr import stem_of, svd_parts


def zrows(Y):
    Y = np.nan_to_num(np.asarray(Y, dtype=np.float32), nan=0.0)
    Y = Y - Y.mean(axis=1, keepdims=True)
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def main(repeat=0, fold=0, k=10):
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    part = folds[(folds["repeat"] == repeat) & (folds["fold"] == fold)]
    hidden = part["row"].to_numpy()
    pool = comp.train.subset(np.setdiff1d(np.arange(len(comp.train)), hidden))
    train = comp.train
    si = train.scored_idx
    idx = PoolIndex(pool)

    q_lines = train.meta["line"].to_numpy()[hidden]
    q_genes = train.meta["target_gene"].to_numpy()[hidden]
    q_syms = train.meta["target_symbol"].to_numpy()[hidden]
    Ytrue = train.R[hidden][:, si]
    Yz = zrows(Ytrue)
    Tz = zrows(pool.R[:, si])
    plines, pgenes = idx.lines, idx.genes
    psyms = pool.meta["target_symbol"].to_numpy()

    Z, V = svd_parts(pool, 512)
    n = idx.n_cells
    w_donor = ((n / (n + 20.0)) ** 2).astype(np.float32)
    zp, nd_p, _ = donor_latent(Z, idx.donors(list(zip(plines, pgenes))), w_donor)
    zq, nd_q, _ = donor_latent(Z, idx.donors(list(zip(q_lines, q_genes))), w_donor)

    # donor profile over the scored genes (not the latent), reliability weighted
    from src.models.feat import donor_profile
    dp_p, _ = donor_profile(np.asarray(pool.R[:, si]), idx.donors(list(zip(plines, pgenes))), w_donor)
    dp_q, _ = donor_profile(np.asarray(pool.R[:, si]), idx.donors(list(zip(q_lines, q_genes))), w_donor)
    dp_p, dp_q = unit(zrows(dp_p)), unit(zrows(dp_q))

    gene_pos = {g: i for i, g in enumerate(pool.genes)}

    def col_embed(genes):
        out = np.zeros((len(genes), V.shape[1]), dtype=np.float32)
        rows = [i for i, g in enumerate(genes) if g in gene_pos]
        out[rows] = unit(V[[gene_pos[genes[i]] for i in rows]])
        return out

    cp, cq = col_embed(list(pgenes)), col_embed(list(q_genes))
    stem_p = np.array([stem_of(s) or "" for s in psyms])
    stem_q = np.array([stem_of(s) or "" for s in q_syms])

    sims = {
        "oracle (truth)":            lambda i, sel: Tz[sel] @ Yz[i],
        "donor latent (gkrr)":       lambda i, sel: zp[sel] @ zq[i],
        "donor profile (500 genes)": lambda i, sel: dp_p[sel] @ dp_q[i],
        "column embedding":          lambda i, sel: cp[sel] @ cq[i],
        "symbol stem":               lambda i, sel: ((stem_p[sel] == stem_q[i]) & (stem_q[i] != "")) * 1.0,
        "latent + 0.3 column":       lambda i, sel: zp[sel] @ zq[i] + 0.3 * (cp[sel] @ cq[i]),
        "latent + 0.3 symbol":       lambda i, sel: zp[sel] @ zq[i]
                                     + 0.3 * ((stem_p[sel] == stem_q[i]) & (stem_q[i] != "")),
        "latent + both":             lambda i, sel: zp[sel] @ zq[i] + 0.2 * (cp[sel] @ cq[i])
                                     + 0.3 * ((stem_p[sel] == stem_q[i]) & (stem_q[i] != "")),
    }

    oracle_sets = []
    results = {}
    for name, fn in sims.items():
        pred = np.zeros((len(hidden), len(si)), dtype=np.float32)
        overlap = []
        for i in range(len(hidden)):
            sel = np.flatnonzero((plines == q_lines[i]) & (pgenes != q_genes[i]))
            s = np.asarray(fn(i, sel), dtype=np.float64)
            top = sel[np.argsort(-s)[:k]]
            ws = np.maximum(s[np.argsort(-s)[:k]], 0.0)
            if ws.sum() <= 0:
                ws = np.ones(len(top))
            pred[i] = (ws[:, None] * Tz[top]).sum(axis=0)
            if name == "oracle (truth)":
                oracle_sets.append(set(top.tolist()))
            else:
                overlap.append(len(oracle_sets[i] & set(top.tolist())) / k)
        sc = cv.row_pearson(pred, Ytrue)
        results[name] = (sc.mean(), np.mean(overlap) if overlap else 1.0, pred)
        print(f"  {name:<28} top-{k} mean {sc.mean():.4f}   overlap with the oracle set "
              f"{np.mean(overlap) if overlap else 1.0:.2f}", flush=True)

    P = zrows(np.load(cv.PREDS_DIR / "stack_v2" / "oof.npy")[part.index.to_numpy()])
    print(f"\n  {'stack_v2':<28} {cv.row_pearson(P, Ytrue).mean():.4f}")
    for name in ("column embedding", "symbol stem", "latent + both"):
        pr = zrows(results[name][2])
        best = max((cv.row_pearson(P + w * pr, Ytrue).mean(), w) for w in np.arange(0, 0.5, 0.02))
        print(f"  stack + w x [{name}]: best w {best[1]:.2f} -> {best[0]:.4f} "
              f"({best[0] - cv.row_pearson(P, Ytrue).mean():+.4f})")


if __name__ == "__main__":
    main(*[int(x) for x in sys.argv[1:]])
