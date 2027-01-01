"""A prediction from the gene's *name*: the mean response of its same-stem partners.

`target_symbol` is a column of train.parquet and test.csv that no model had read. Members of a protein
complex are named by a common stem and a number -- RPL13 / RPL15, PSMB5 / PSMB6, NDUFA8 / NDUFB3,
MRPL12 / MRPL24 -- and knocking down two members of one complex gives nearly the same transcriptional
response. On the fold's pool, two knockdowns of the same line that share a stem have a row correlation of
0.20 to 0.36, against 0.005 to 0.016 for an arbitrary pair.

The model is the whole of that idea and nothing else: a query's prediction is the reliability-weighted
mean of the row-standardised responses of the pool entries whose knocked-down gene shares its stem, in
the target line with weight 1 and in the other lines with weight `beta`. It uses **no response of the
query's own gene** -- no donor, no transfer -- so it is the only component of the stack that is not a
function of the donor profile. Where a query has no stem partner (46 % of entries at stem = the
alphabetic prefix) it falls back to the donor mean, which keeps every row non-constant.

Nothing is downloaded: the stem is parsed from the symbol string in the provided files.

    python -m src.models.symnn '<json options>' <name>
"""

import json
import sys

import numpy as np

from src import cv
from src.models.feat import ALL_LINES, PoolIndex, donor_profile
from src.models.symkrr import stem_of


def zrow(P):
    P = np.asarray(P, dtype=np.float32)
    P = P - np.nanmean(P, axis=1, keepdims=True)
    return np.nan_to_num(P / (np.nanstd(P, axis=1, keepdims=True) + 1e-6), nan=0.0)


class SymNN:
    kind = "alpha"      # how the stem is parsed: "alpha" (letters before the first digit) or a length
    min_len = 3
    beta = 0.3          # weight of a same-stem entry in another line
    c_cells = 20.0      # reliability weight n/(n+c) of a partner
    p_cells = 2.0
    max_size = 0        # 0 = no cap on how many genes a stem may hold

    def __init__(self, **options):
        for key, value in options.items():
            if not hasattr(type(self), key):
                raise ValueError(f"unknown option {key}")
            setattr(self, key, value)

    def config(self):
        return {k: getattr(self, k) for k in ("kind", "min_len", "beta", "c_cells", "p_cells",
                                              "max_size")}

    def fit(self, pool):
        self.idx = PoolIndex(pool)
        self.T = zrow(np.asarray(pool.Y))
        n = self.idx.n_cells
        self.w = ((n / (n + self.c_cells)) ** self.p_cells).astype(np.float32)
        stems = np.array([stem_of(s, self.kind, self.min_len) or ""
                          for s in pool.meta["target_symbol"].to_numpy()])
        if self.max_size:
            size = {}
            for st, g in zip(stems, self.idx.genes):
                size.setdefault(st, set()).add(g)
            stems = np.array([st if len(size[st]) <= self.max_size else "" for st in stems])
        self.by_stem = {}
        for i, st in enumerate(stems):
            if st:
                self.by_stem.setdefault(st, []).append(i)
        self.by_stem = {k: np.array(v) for k, v in self.by_stem.items()}
        return self

    def predict(self, queries):
        lines = queries["line"].to_numpy()
        genes = queries["target_gene"].to_numpy()
        symbols = queries["target_symbol"].to_numpy()
        out = np.zeros((len(queries), self.T.shape[1]), dtype=np.float32)
        missing = []
        for i, (line, gene, symbol) in enumerate(zip(lines, genes, symbols)):
            st = stem_of(symbol, self.kind, self.min_len)
            rows = self.by_stem.get(st) if st else None
            if rows is None:
                missing.append(i)
                continue
            rows = rows[self.idx.genes[rows] != gene]
            if not len(rows):
                missing.append(i)
                continue
            w = self.w[rows] * np.where(self.idx.lines[rows] == line, 1.0, self.beta)
            out[i] = (w[:, None] * self.T[rows]).sum(axis=0) / (w.sum() + 1e-9)
        if missing:        # no stem partner: fall back to the donor mean, never a constant row
            D = self.idx.donors([(lines[i], genes[i]) for i in missing])
            P, _ = donor_profile(np.asarray(self.idx.pool.Y), D, self.w)
            out[np.array(missing)] = zrow(P)
        self.covered = 1.0 - len(missing) / len(queries)
        return out


if __name__ == "__main__":
    options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    name = sys.argv[2] if len(sys.argv) > 2 else "symnn"
    model = SymNN(**options)
    cv.run_model(name, lambda: SymNN(**options),
                 {**model.config(), "model": "mean response of the same-stem knockdowns"},
                 notes="step 5 new family: the gene symbol's stem, the only component that uses no "
                       "response of the query's own gene",
                 compare_with="donor_mean", log=False)
