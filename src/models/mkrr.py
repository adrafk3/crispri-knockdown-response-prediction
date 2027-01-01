"""Matched kernel ridge: two knockdowns are compared line by line, not through their donor means.

`feat.InLineKRR` and `gkrr.GlobalKRR` compare two knockdowns through the cosine between the *means* of
their donor latents. Averaging over donor lines first mixes the line-specific part of a response into the
comparison. Here the similarity is computed inside each line and then averaged:

    s(g, h) = mean over the lines L' != L where both are measured of  cos(z(L', g), z(L', h))

with z the latent of that entry's own response. The query (L, g) has no entry in L, and the reference's
entry in L is the target, so line L is excluded on both sides: the similarity never sees what it predicts.
The kernel ridge over the references of line L is then as in feat.InLineKRR, with the same reliability
weights and exact leave-one-out.

    python -m src.models.mkrr '<json options>' <name>
"""

import json
import sys

import numpy as np

from src import cv
from src.models.feat import ALL_LINES, PoolIndex, latents

N_LINES = len(ALL_LINES)


class MatchedKRR:
    rank = 512
    gamma = 0.5
    lam = 0.5
    c_ref = 50.0
    kernel = "exp"       # "exp": exp((s - 1) / gamma); "linear": s itself
    std_refs = True
    min_shared = 1       # pairs with fewer shared lines than this get similarity 0
    norm = "gram"        # "gram": inner product of the normalised concatenation (always positive definite);
                         # "shared": average over the shared lines (not a kernel, can break the solve)
    use_cache = True

    def __init__(self, **options):
        for key, value in options.items():
            if not hasattr(type(self), key):
                raise ValueError(f"unknown option {key}")
            setattr(self, key, value)

    def config(self):
        return {k: getattr(self, k) for k in ("rank", "gamma", "lam", "c_ref", "kernel", "std_refs",
                                              "min_shared", "norm")}

    def fit(self, pool):
        self.idx = PoolIndex(pool)
        Z = latents(pool, self.rank, self.use_cache)
        norm = np.linalg.norm(Z, axis=1, keepdims=True)
        self.Zn = (Z / np.maximum(norm, 1e-9)).astype(np.float32)
        Y = np.nan_to_num(np.asarray(pool.Y), nan=0.0).astype(np.float32)
        if self.std_refs:
            T = Y - Y.mean(axis=1, keepdims=True)
            T = (T / (T.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)
        else:
            T = Y
        self.T = T
        self.n_out = T.shape[1]
        n = self.idx.n_cells
        self.rel = (n / (n + self.c_ref)).astype(np.float32)

        self.refs, self.alpha, self.loo, self.block = {}, {}, {}, {}
        for line in ALL_LINES:
            rows = np.flatnonzero(self.idx.lines == line)
            B, M = self._blocks(self.idx.genes[rows], line)
            keep = M.sum(axis=1) > 0
            rows, B, M = rows[keep], B[keep], M[keep]
            S = self._similarity(B, M, B, M)
            K = self._kernel(S).astype(np.float64)
            K[np.diag_indices_from(K)] += self.lam / np.maximum(self.rel[rows], 1e-3)
            Kinv = np.linalg.inv(K)
            A = Kinv @ T[rows]
            self.refs[line] = rows
            self.alpha[line] = A
            self.loo[line] = T[rows] - A / np.diag(Kinv)[:, None]
            self.block[line] = (B, M)
        return self

    def _blocks(self, genes, target_line):
        """(n, 6, rank) normalised latents of each gene in every line but `target_line`, and their mask."""
        B = np.zeros((len(genes), N_LINES, self.Zn.shape[1]), dtype=np.float32)
        M = np.zeros((len(genes), N_LINES), dtype=np.float32)
        for j, line in enumerate(ALL_LINES):
            if line == target_line:
                continue
            rows = np.array([self.idx.lookup.get((line, g), -1) for g in genes])
            have = rows >= 0
            if have.any():
                B[have, j] = self.Zn[rows[have]]
                M[have, j] = 1.0
        return B, M

    def _similarity(self, Bq, Mq, Br, Mr):
        total = np.einsum("ajd,bjd->ab", Bq, Br, optimize=True)
        if self.norm == "gram":   # <v_q, v_r> with v = concatenation of the per-line latents, unit norm
            nq = np.sqrt(np.maximum(Mq.sum(axis=1), 1.0))
            nr = np.sqrt(np.maximum(Mr.sum(axis=1), 1.0))
            S = total / nq[:, None] / nr[None, :]
        else:
            shared = Mq @ Mr.T
            S = np.where(shared >= self.min_shared, total / np.maximum(shared, 1.0), 0.0)
        return S.astype(np.float32)

    def _kernel(self, S):
        return S if self.kernel == "linear" else np.exp((S - 1.0) / self.gamma)

    def pool_predictions(self):
        P = np.zeros((len(self.idx.lines), self.n_out), dtype=np.float32)
        has = np.zeros(len(self.idx.lines), dtype=bool)
        for line in ALL_LINES:
            P[self.refs[line]] = self.loo[line]
            has[self.refs[line]] = True
        return P, has

    def predict_entries(self, entries):
        lines = np.array([line for line, _ in entries])
        genes = np.array([gene for _, gene in entries])
        out = np.zeros((len(entries), self.n_out), dtype=np.float32)
        for line in np.unique(lines):
            q = np.flatnonzero(lines == line)
            Bq, Mq = self._blocks(genes[q], line)
            Br, Mr = self.block[line]
            S = self._similarity(Bq, Mq, Br, Mr)
            same = genes[q][:, None] == self.idx.genes[self.refs[line]][None, :]
            k = self._kernel(S)
            k[same] = 0.0
            out[q] = k @ self.alpha[line]
        return out

    def predict(self, queries):
        return self.predict_entries(list(zip(queries["line"], queries["target_gene"])))


if __name__ == "__main__":
    options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    name = sys.argv[2] if len(sys.argv) > 2 else "mkrr"
    cv.run_model(name, lambda: MatchedKRR(**options),
                 {**MatchedKRR(**options).config(), "model": "kernel ridge on line-by-line similarity"},
                 notes="step 4 new family: similarity computed inside each donor line, then averaged",
                 compare_with="krr_a", log=False)
