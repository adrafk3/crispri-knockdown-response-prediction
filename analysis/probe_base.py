"""Does the knocked-down gene's own baseline expression in the target line carry signal?

`baseline_expression.csv` is loaded into `cv.Dataset` but no model has ever read it. Mechanism: CRISPRi can
only lower a gene that is expressed. If the target gene g is barely expressed in line L, knocking it down
does little, so the true *centred* response sits near the null pattern -(line mean). The donors cannot say
this -- g may be well expressed in the lines where it was measured -- so it is new information.

Three questions, all on the frozen OOF rows:
  (1) does log1p(expression of g in L) predict how null-like the truth is?
  (2) does it predict how well the stack does on that row?
  (3) does gating the prediction toward the null pattern by that feature gain anything, cross-fitted by gene?

The null direction per row is taken from `preds/null_pattern/oof.npy`, which `src/models` already builds
from each fold's own pool, so no line mean leaks in.

    python probe_base.py [stack name]
"""

import sys

import numpy as np

from src import cv
from src.models.stack import load_component, masks_for, prepared

STACK = sys.argv[1] if len(sys.argv) > 1 else "stack_v4"


def main():
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    rows = folds["row"].to_numpy()
    lines = folds["line"].to_numpy()
    genes = folds["target_gene"].to_numpy()
    Y = comp.train.Y[rows]
    mask = masks_for(genes, comp.train.scored_genes, Y)
    Yz = prepared(np.nan_to_num(Y, nan=0.0), mask)
    P = prepared(load_component(STACK, "oof"), mask)
    N = prepared(load_component("null_pattern", "oof"), mask)

    base = comp.train.baseline            # (line, gene) CP10K in unperturbed controls
    have = np.array([g in base.columns for g in genes])
    x = np.full(len(genes), np.nan)
    for i, (line, gene) in enumerate(zip(lines, genes)):
        if have[i]:
            x[i] = np.log1p(base.loc[line, gene])
    print(f"target gene measured in baseline: {have.sum()}/{len(have)}")
    print(f"log1p(CP10K) of the target gene in its own line: "
          f"min {np.nanmin(x):.2f}  q25 {np.nanquantile(x, .25):.2f}  median {np.nanmedian(x):.2f}  "
          f"q75 {np.nanquantile(x, .75):.2f}  max {np.nanmax(x):.2f}")

    nullness = np.einsum("ng,ng->n", Yz, N)          # corr(truth, null direction)
    pred_null = np.einsum("ng,ng->n", P, N)
    row_score = np.einsum("ng,ng->n", P, Yz)
    ok = have & np.isfinite(x)

    print("\n(1)+(2) by quintile of the target gene's own expression")
    q = np.quantile(x[ok], np.linspace(0, 1, 6))
    print(f"{'bucket':<16}{'n':>6}{'expr':>8}{'nullness':>10}{'pred null':>11}{'stack r':>9}")
    for a, b in zip(q[:-1], q[1:]):
        sel = ok & (x >= a) & (x <= b if b == q[-1] else x < b)
        print(f"{f'{a:.2f}-{b:.2f}':<16}{sel.sum():>6}{np.mean(x[sel]):>8.2f}"
              f"{np.mean(nullness[sel]):>10.3f}{np.mean(pred_null[sel]):>11.3f}{np.mean(row_score[sel]):>9.4f}")
    print(f"corr(expr, nullness) = {np.corrcoef(x[ok], nullness[ok])[0, 1]:+.3f}   "
          f"corr(expr, stack r) = {np.corrcoef(x[ok], row_score[ok])[0, 1]:+.3f}")

    # (3) gate toward the null pattern:  p' = z(p) + (a + c * (xbar - x)) * z(n), cross-fitted by gene
    print("\n(3) gating the prediction toward the null pattern by expression, cross-fitted by gene")
    xf = np.where(ok, x, np.nanmedian(x[ok]))
    xc = xf - xf[ok].mean()

    def gated_score(a, c, idx):
        b = a + c * (-xc[idx])
        q = P[idx] + b[:, None] * N[idx]
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        return np.einsum("ng,ng->n", q, Yz[idx])

    grid_a = np.linspace(-0.15, 0.15, 13)
    grid_c = np.linspace(-0.10, 0.10, 11)
    best_overall = None
    for a in grid_a:
        for c in grid_c:
            value = float(np.mean(gated_score(a, c, np.arange(len(folds)))))
            if best_overall is None or value > best_overall[2]:
                best_overall = (a, c, value)
    print(f"  best in-sample over the whole OOF: a {best_overall[0]:+.3f}  c {best_overall[1]:+.3f}"
          f"  -> {best_overall[2]:.4f}   (a=c=0 gives {np.mean(row_score):.4f})")

    out = np.full(len(folds), np.nan)
    picks = []
    for train_idx, test_idx in cv.gene_splits(folds, 5):
        best = None
        for a in grid_a:
            for c in grid_c:
                value = float(np.mean(gated_score(a, c, train_idx)))
                if best is None or value > best[2]:
                    best = (a, c, value)
        picks.append(best[:2])
        out[test_idx] = gated_score(best[0], best[1], test_idx)
    print(f"  cross-fitted: {np.nanmean(out):.4f}   (plain stack {np.mean(row_score):.4f}, "
          f"diff {np.nanmean(out) - np.mean(row_score):+.5f})")
    print("  picks: " + ", ".join(f"a{a:+.2f}/c{c:+.2f}" for a, c in picks))

    # does expression help *beyond* a constant gate?
    outa = np.full(len(folds), np.nan)
    for train_idx, test_idx in cv.gene_splits(folds, 5):
        best = None
        for a in grid_a:
            value = float(np.mean(gated_score(a, 0.0, train_idx)))
            if best is None or value > best[1]:
                best = (a, value)
        outa[test_idx] = gated_score(best[0], 0.0, test_idx)
    print(f"  constant gate only (c = 0): {np.nanmean(outa):.4f}  "
          f"-> expression adds {np.nanmean(out) - np.nanmean(outa):+.5f}")

    # (4) donor reweighting: is a donor better when g is expressed in the donor line too?
    print("\n(4) donor line expression of g vs the donor's usefulness")
    pool_lines = comp.train.meta["line"].to_numpy()
    pool_genes = comp.train.meta["target_gene"].to_numpy()
    where = {(l, g): i for i, (l, g) in enumerate(zip(pool_lines, pool_genes))}
    recs = []
    for i, (line, gene) in enumerate(zip(lines, genes)):
        if not have[i]:
            continue
        for src in cv.SCORED_LINES + cv.EXTRA_LINES:
            if src == line or (src, gene) not in where:
                continue
            j = where[(src, gene)]
            if j == rows[i]:
                continue
            d = np.nan_to_num(comp.train.Y[j], nan=0.0)
            d = np.where(mask[i], d, 0.0)
            d = d - d.sum() / mask[i].sum()
            d = np.where(mask[i], d, 0.0)
            nd = np.linalg.norm(d)
            if nd < 1e-9:
                continue
            recs.append((np.log1p(base.loc[src, gene]), float(d @ Yz[i] / nd),
                         np.log1p(comp.train.meta["n_cells"].to_numpy()[j])))
    recs = np.array(recs)
    print(f"  {len(recs)} (query, donor) pairs")
    qd = np.quantile(recs[:, 0], np.linspace(0, 1, 6))
    print(f"{'donor expr':<16}{'n':>7}{'donor r to truth':>18}{'log cells':>11}")
    for a, b in zip(qd[:-1], qd[1:]):
        sel = (recs[:, 0] >= a) & (recs[:, 0] <= b if b == qd[-1] else recs[:, 0] < b)
        print(f"{f'{a:.2f}-{b:.2f}':<16}{sel.sum():>7}{recs[sel, 1].mean():>18.4f}{recs[sel, 2].mean():>11.2f}")
    print(f"  corr(donor expr, donor r) = {np.corrcoef(recs[:, 0], recs[:, 1])[0, 1]:+.3f}"
          f"   corr(log cells, donor r) = {np.corrcoef(recs[:, 2], recs[:, 1])[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
