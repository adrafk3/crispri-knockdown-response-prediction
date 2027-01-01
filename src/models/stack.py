"""Stacking: weights that maximise the competition metric itself, cross-fitted by gene.

Every component is row-standardised first (only a row's pattern is scored). For a row n with components
p_1..p_K (centred and normalised over the genes the metric keeps) and truth y_n (same treatment), the score
of a weight vector w is

    score(w) = mean_n  (w . c_n) / sqrt(w' G_n w),     c_n[k] = <p_k, y_n>,  G_n[k,l] = <p_k, p_l>

which is exactly the mean per-row Pearson of the combination. c and G are precomputed once (K and K x K
numbers per row), so the objective and its gradient cost nothing and the weights are fitted by L-BFGS from
several starts. The weights are then cross-fitted over the gene-grouped splits of PROTOCOL.md rule 3 (a gene
never sits on both sides), which gives an honest CV for the stack; val and test use the weights fitted on
every OOF row.

    python -m src.models.stack --name NAME --components A B C ...   [--write-preds]
"""

import argparse
import json

import numpy as np
from scipy.optimize import minimize

from src import cv


def prepared(P, mask):
    """Rows centred and normalised over `mask` (zeros elsewhere)."""
    P = np.asarray(P, dtype=np.float64)
    n = mask.sum(axis=1, keepdims=True)
    P = np.where(mask, P, 0.0)
    P = np.where(mask, P - P.sum(axis=1, keepdims=True) / n, 0.0)
    return P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)


def gram(Ps, Y=None):
    """c (n, K) against the truth and G (n, K, K) between components."""
    S = np.stack(Ps, axis=1)                       # (n, K, g)
    G = np.einsum("nkg,nlg->nkl", S, S)
    c = np.einsum("nkg,ng->nk", S, Y) if Y is not None else None
    return c, G


def score_of(w, c, G, eps=1e-12):
    a = c @ w
    b = np.sqrt(np.maximum(np.einsum("k,nkl,l->n", w, G, w), eps))
    return float(np.mean(a / b))


def fit_weights(c, G, starts=None, l2=1e-6):
    """Weights maximising score_of, by L-BFGS from several starts (the objective is scale-invariant)."""
    K = c.shape[1]

    def negative(w):
        a = c @ w
        q = np.einsum("k,nkl,l->n", w, G, w)
        b = np.sqrt(np.maximum(q, 1e-12))
        value = np.mean(a / b)
        Gw = np.einsum("nkl,l->nk", G, w)
        grad = np.mean(c / b[:, None] - (a / b ** 3)[:, None] * Gw, axis=0)
        return -value + l2 * w @ w, -grad + 2 * l2 * w

    if starts is None:
        starts = [np.ones(K) / K, np.zeros(K)]
        starts[1][int(np.argmax(c.mean(axis=0)))] = 1.0
    best = None
    for w0 in starts:
        res = minimize(negative, w0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10})
        w = res.x / (np.linalg.norm(res.x) + 1e-12)
        value = score_of(w, c, G)
        if best is None or value > best[1]:
            best = (w, value)
    return best


def load_component(name, part):
    path = cv.PREDS_DIR / name / f"{part}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{name}: no {part}.npy")
    return np.load(path)


def masks_for(meta_rows, scored_genes, Y=None):
    """Genes the metric keeps: everything but the row's own knocked-down gene (and any NaN truth)."""
    position = {gene: i for i, gene in enumerate(scored_genes)}
    mask = np.ones((len(meta_rows), len(scored_genes)), dtype=bool)
    for i, gene in enumerate(meta_rows):
        j = position.get(gene)
        if j is not None:
            mask[i, j] = False
    if Y is not None:
        mask &= np.isfinite(Y)
    return mask


def group_labels(folds, kind):
    if kind == "line":
        return folds["line"].to_numpy()
    if kind == "donors":
        return folds["n_scored_donors"].to_numpy()
    return np.zeros(len(folds), dtype=int)


def grouped_check(name, components, kind, shrinks=(0.0, 0.25, 0.5, 0.75, 1.0), n_splits=5):
    """Side test: weights fitted per group (target line, or number of donors), shrunk toward the global
    weights. Cross-fitted by gene, so the comparison with shrink 0 (the global weights) is honest."""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    rows = folds["row"].to_numpy()
    Y = comp.train.Y[rows]
    mask = masks_for(folds["target_gene"].to_numpy(), comp.train.scored_genes, Y)
    Yz = prepared(np.nan_to_num(Y, nan=0.0), mask)
    Ps = [prepared(load_component(k, "oof"), mask) for k in components]
    c, G = gram(Ps, Yz)
    labels = group_labels(folds, kind)
    out = {}
    for shrink in shrinks:
        scores = np.full(len(folds), np.nan)
        for train_idx, test_idx in cv.gene_splits(folds, n_splits):
            w0, _ = fit_weights(c[train_idx], G[train_idx])
            for g in np.unique(labels):
                sel = train_idx[labels[train_idx] == g]
                wg, _ = fit_weights(c[sel], G[sel], starts=[w0])
                if wg @ w0 < 0:
                    wg = -wg
                w = (1 - shrink) * w0 + shrink * wg
                t = test_idx[labels[test_idx] == g]
                a = c[t] @ w
                b = np.sqrt(np.maximum(np.einsum("k,nkl,l->n", w, G[t], w), 1e-12))
                scores[t] = a / b
        out[shrink] = float(np.mean(scores))
        print(f"  {kind} weights, shrink {shrink:.2f}: cross-fitted CV {out[shrink]:.4f}")
    return out


def run(name, components, write_preds=True, n_splits=5, verbose=True):
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    rows = folds["row"].to_numpy()
    Y = comp.train.Y[rows]
    mask = masks_for(folds["target_gene"].to_numpy(), comp.train.scored_genes, Y)
    Yz = prepared(np.nan_to_num(Y, nan=0.0), mask)
    Ps = [prepared(load_component(k, "oof"), mask) for k in components]
    c, G = gram(Ps, Yz)

    w_all, in_sample = fit_weights(c, G)
    oof = np.full(len(folds), np.nan)
    split_w = []
    for train_idx, test_idx in cv.gene_splits(folds, n_splits):
        w, _ = fit_weights(c[train_idx], G[train_idx])
        if w @ w_all < 0:
            w = -w
        split_w.append(w)
        a = c[test_idx] @ w
        b = np.sqrt(np.maximum(np.einsum("k,nkl,l->n", w, G[test_idx], w), 1e-12))
        oof[test_idx] = a / b
    cross = float(np.mean(oof))

    if verbose:
        print(f"{name}: cross-fitted CV {cross:.4f} (in-sample {in_sample:.4f}, {len(components)} components)")
        order = np.argsort(-np.abs(w_all))
        for k in order:
            spread = np.std([w[k] for w in split_w])
            print(f"  {components[k]:<28} {w_all[k]:+.3f}  (split sd {spread:.3f})")
        for rep in sorted(folds["repeat"].unique()):
            sel = folds["repeat"].to_numpy() == rep
            print(f"  rep{rep} {np.mean(oof[sel]):.4f}", end="  ")
        print()

    out = {"name": name, "components": list(components), "cv": cross, "in_sample": in_sample,
           "weights": {k: float(v) for k, v in zip(components, w_all)}}

    if write_preds:
        out_dir = cv.PREDS_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)
        combined = np.tensordot(w_all, np.stack(Ps, axis=0), axes=(0, 0)).astype(np.float32)
        np.save(out_dir / "oof.npy", combined)
        for part, meta_genes, truth in [
                ("val", comp.train.meta["target_gene"].to_numpy()[comp.fold == "val"],
                 comp.train.Y[comp.fold == "val"]),
                ("test", comp.test["target_gene"].to_numpy(), None)]:
            try:
                raw = [load_component(k, part) for k in components]
            except FileNotFoundError as error:
                print(f"  ({part} skipped: {error})")
                continue
            m = masks_for(meta_genes, comp.train.scored_genes, truth)
            Z = [prepared(P, m) for P in raw]
            P = np.tensordot(w_all, np.stack(Z, axis=0), axes=(0, 0)).astype(np.float32)
            np.save(out_dir / f"{part}.npy", P)
        (out_dir / "config.json").write_text(json.dumps(
            {"model": name, "config": out, "folds": cv.folds_hash(), "repeats": [0, 1],
             "val": (out_dir / "val.npy").exists(), "test": (out_dir / "test.npy").exists(),
             "note": "oof.npy holds the in-sample combination; the honest score is the cross-fitted one"},
            indent=2))
        scores = cv.score(name, verbose=False)
        print(f"  (in-sample oof CV {scores['cv']:.4f}, val {scores['val']:.4f})"
              if scores["val"] is not None else "")
        out["val"] = scores["val"]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--components", nargs="+", required=True)
    parser.add_argument("--no-preds", action="store_true")
    parser.add_argument("--groups", choices=["line", "donors"], help="side test: weights per group")
    args = parser.parse_args()
    if args.groups:
        grouped_check(args.name, args.components, args.groups)
    else:
        run(args.name, args.components, write_preds=not args.no_preds)
