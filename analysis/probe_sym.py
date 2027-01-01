"""Probe 5: the gene *symbol*, a column of the provided files that no model has ever read.

Members of a protein complex are named by a common stem and a number -- RPL13 / RPL15, PSMB5 / PSMB6,
NDUFA8 / NDUFB3, MRPL12 / MRPL24, EIF3B / EIF3C.  Knocking down two members of one complex gives nearly
the same transcriptional response, so the stem is a similarity between knockdowns that needs no response
data at all.  That is exactly what a query with one noisy donor lacks.

Nothing is downloaded: the stem is parsed from `target_symbol`, which is in train.parquet and test.csv.
"""
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from src import cv


def zrows(Y):
    Y = np.nan_to_num(np.asarray(Y, dtype=np.float32), nan=0.0)
    Y = Y - Y.mean(axis=1, keepdims=True)
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


def stem_of(symbol, kind="alpha"):
    s = str(symbol).upper()
    if kind == "alpha":                      # letters before the first digit: RPL13A -> RPL
        m = re.match(r"^([A-Z]+)", s)
        return m.group(1) if m and len(m.group(1)) >= 3 else None
    n = int(kind)                            # fixed-length prefix
    return s[:n] if len(s) > n else None


def main(repeat=0, fold=0):
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    part = folds[(folds["repeat"] == repeat) & (folds["fold"] == fold)]
    hidden = part["row"].to_numpy()
    pool = comp.train.subset(np.setdiff1d(np.arange(len(comp.train)), hidden))
    train = comp.train

    sym = dict(zip(train.meta["target_gene"], train.meta["target_symbol"]))
    sym.update(dict(zip(comp.test["target_gene"], comp.test["target_symbol"])))
    all_genes = sorted(sym)
    print(f"{len(all_genes)} knocked-down genes")
    for kind in ("alpha", "3", "4", "5"):
        groups = defaultdict(list)
        for g in all_genes:
            st = stem_of(sym[g], kind)
            if st:
                groups[st].append(g)
        sizes = Counter(len(v) for v in groups.values())
        with_partner = sum(len(v) for v in groups.values() if 2 <= len(v) <= 60)
        print(f"  stem={kind:<6} {len(groups):>5} stems, genes with 2-60 partners: {with_partner:>5} "
              f"({with_partner / len(all_genes):.0%}); largest {max(sizes)}")

    # ---- does a shared stem predict a shared response, inside one line?
    print(f"\nrow similarity of two knockdowns of the same line (fold {fold} pool):")
    print(f"{'stem':<8}{'line':<9}{'pairs':>8}{'same-stem r':>14}{'all pairs r':>14}{'sd':>8}")
    lines = pool.meta["line"].to_numpy()
    kd = pool.meta["target_gene"].to_numpy()
    for kind in ("alpha", "4"):
        for line in cv.SCORED_LINES:
            rows = np.flatnonzero(lines == line)
            B = zrows(pool.R[rows])
            S = B @ B.T
            stems = np.array([stem_of(sym[g], kind) or "" for g in kd[rows]])
            same = (stems[:, None] == stems[None, :]) & (stems[:, None] != "")
            np.fill_diagonal(same, False)
            iu = np.triu_indices(len(rows), 1)
            m = same[iu]
            if m.sum() < 20:
                continue
            allr = S[iu]
            print(f"{kind:<8}{line:<9}{m.sum():>8}{allr[m].mean():>14.3f}{allr.mean():>14.3f}"
                  f"{allr.std():>8.3f}")

    # ---- prediction: the mean response of the same-stem knockdowns of the target line
    q_lines = train.meta["line"].to_numpy()[hidden]
    q_genes = train.meta["target_gene"].to_numpy()[hidden]
    Ytrue = train.R[hidden][:, train.scored_idx]
    for kind in ("alpha", "4"):
        preds = np.zeros((len(hidden), len(train.scored_idx)), dtype=np.float32)
        covered = np.zeros(len(hidden), dtype=bool)
        for i, (line, gene) in enumerate(zip(q_lines, q_genes)):
            st = stem_of(sym[gene], kind)
            if not st:
                continue
            sel = np.flatnonzero((lines == line) & np.array([stem_of(sym[g], kind) == st for g in kd]))
            if not len(sel):
                continue
            n = pool.meta["n_cells"].to_numpy()[sel].astype(np.float32)
            w = (n / (n + 20.0)) ** 2
            preds[i] = (w[:, None] * zrows(pool.R[sel][:, train.scored_idx])).sum(axis=0)
            covered[i] = True
        s = cv.row_pearson(preds, Ytrue)
        print(f"\nstem={kind}: same-stem in-line mean -> covered {covered.mean():.0%}, "
              f"score on covered {s[covered].mean():.4f} (all {s.mean():.4f})")
        oof = part.index.to_numpy()
        for name in ("donor_mean", "gkrr_a", "stack_v2"):
            P = zrows(np.load(cv.PREDS_DIR / name / "oof.npy")[oof])
            base = cv.row_pearson(P, Ytrue)
            out = [f"{w}:{cv.row_pearson(P + w * zrows(preds), Ytrue).mean():.4f}"
                   for w in (0.1, 0.2, 0.3, 0.5)]
            print(f"   {name:<11} {base.mean():.4f} | " + "  ".join(out)
                  + f" | covered only {base[covered].mean():.4f}")


if __name__ == "__main__":
    main(*[int(x) for x in sys.argv[1:]])
