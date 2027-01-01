"""How much does the MLP lose by averaging its donors without weights?

`a3_mlp.source_profiles` -- the input of every network in the stack, and the strongest family in it --
returns the *plain* mean of the same knockdown's response over every other line, HCT116 and HEK293T
included. Those two come from a different laboratory and correlate 0.23-0.36 with the scored lines against
0.41-0.51 among the scored ones, and 84 % of test entries have both of them. So for a query with one
scored donor and two extra donors, two thirds of the input is the weak pair. The network is told only the
*target* line (a one-hot); it never learns which lines the mean came from, and it cannot un-mix a mean.

This measures the headroom directly, with no training: on the frozen OOF rows, the Pearson of the donor
mean against the truth under

  plain      : the current input
  cells      : weights (n / (n + c)) ** p from the donor's cell count
  agree      : weights from the leave-one-out line-pair agreement, fitted on the fold's pool only
  agree+cells: both

Everything is computed inside each fold's pool, so the agreement table never sees the held-out entry.

    python probe_dw.py
"""

import numpy as np
import pandas as pd

from src import cv
from src.models.stack import masks_for, prepared

ALL = ["K562", "RPE1", "Jurkat", "HepG2", "HCT116", "HEK293T"]


def agreement(pool_lines, pool_genes, Y, drop=None):
    """corr between the responses of the same knockdown in two lines, per ordered pair, from the pool."""
    table = pd.DataFrame(np.nan, index=ALL, columns=ALL, dtype=float)
    by_gene = {}
    for i, (line, gene) in enumerate(zip(pool_lines, pool_genes)):
        if drop is not None and i == drop:
            continue
        by_gene.setdefault(gene, {})[line] = i
    for a in ALL:
        for b in ALL:
            if a == b:
                continue
            rs = []
            for gene, seen in by_gene.items():
                if a in seen and b in seen:
                    u = np.nan_to_num(Y[seen[a]], nan=0.0)
                    v = np.nan_to_num(Y[seen[b]], nan=0.0)
                    u = u - u.mean()
                    v = v - v.mean()
                    d = np.linalg.norm(u) * np.linalg.norm(v)
                    if d > 1e-9:
                        rs.append(float(u @ v / d))
            table.loc[a, b] = np.mean(rs) if rs else 0.0
    return table


def main():
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    rows = folds["row"].to_numpy()
    lines = folds["line"].to_numpy()
    genes = folds["target_gene"].to_numpy()
    Y = comp.train.Y
    cells = comp.train.meta["n_cells"].to_numpy()
    pool_lines = comp.train.meta["line"].to_numpy()
    pool_genes = comp.train.meta["target_gene"].to_numpy()

    truth = Y[rows]
    mask = masks_for(genes, comp.train.scored_genes, truth)
    Yz = prepared(np.nan_to_num(truth, nan=0.0), mask)

    # one agreement table per fold's pool (the held-out entries of that fold are dropped)
    print("line-pair agreement from the full pool (row = donor line, column = target line):")
    table = agreement(pool_lines, pool_genes, Y)
    print(table.round(3).to_string())

    where = {(l, g): i for i, (l, g) in enumerate(zip(pool_lines, pool_genes))}
    schemes = {"plain": None, "cells": "cells", "agree": "agree", "agree+cells": "both"}
    scores = {k: np.full(len(folds), np.nan) for k in schemes}
    n_extra_only = 0

    for i, (line, gene, own) in enumerate(zip(lines, genes, rows)):
        donors = [(src, where[(src, gene)]) for src in ALL
                  if src != line and (src, gene) in where and where[(src, gene)] != own]
        if not donors:
            continue
        if all(src in ("HCT116", "HEK293T") for src, _ in donors):
            n_extra_only += 1
        D = np.stack([np.nan_to_num(Y[j], nan=0.0) for _, j in donors])
        w_cells = np.array([(cells[j] / (cells[j] + 20.0)) ** 2 for _, j in donors])
        w_agree = np.array([max(table.loc[src, line], 0.0) for src, _ in donors])
        for name, kind in schemes.items():
            w = (np.ones(len(donors)) if kind is None else
                 w_cells if kind == "cells" else
                 w_agree if kind == "agree" else w_agree * w_cells)
            if w.sum() <= 0:
                w = np.ones(len(donors))
            p = (w[:, None] * D).sum(axis=0) / w.sum()
            p = np.where(mask[i], p, 0.0)
            p = p - p.sum() / mask[i].sum()
            p = np.where(mask[i], p, 0.0)
            nrm = np.linalg.norm(p)
            if nrm > 1e-9:
                scores[name][i] = float(p @ Yz[i] / nrm)

    print(f"\n{len(folds)} OOF rows, {n_extra_only} with extra-line donors only")
    print(f"{'scheme':<14}{'CV':>9}{'1 donor':>10}{'2':>9}{'3':>9}{'K562':>9}{'RPE1':>9}{'Jurkat':>9}{'HepG2':>9}")
    nd = folds["n_scored_donors"].to_numpy()
    for name in schemes:
        s = scores[name]
        row = [np.nanmean(s)] + [np.nanmean(s[nd == k]) for k in (1, 2, 3)] \
            + [np.nanmean(s[lines == L]) for L in cv.SCORED_LINES]
        print(f"{name:<14}" + "".join(f"{v:>9.4f}" if i else f"{v:>9.4f}" for i, v in enumerate(row)))
    base = np.nanmean(scores["plain"])
    for name in schemes:
        if name == "plain":
            continue
        d, se = cv.gene_bootstrap(scores[name] - scores["plain"], genes)
        print(f"  {name} - plain: {d:+.4f} +- {se:.4f}  ({d / se:+.1f} SE)")
    print(f"  (plain donor mean CV {base:.4f}; the sample submission is this, public 0.43826)")


if __name__ == "__main__":
    main()
