"""Directed line-to-line transfer: a linear map per ordered pair of cell lines.

Every model so far treats the donor's line as a *scalar*: the kernel multiplies the gene similarity by a
coupling C[L, L'], and the network averages the donors into one profile before it sees the target line. So
none of them can express a *rewiring* between lines -- "the module that answers in RPE1 shows up as a
different module in K562". This model can: for each ordered pair (source line L', target line L) it fits a
ridge map

    A[L'->L] :  latent of the response of gene g in L'   ->   response of gene g in L over the 500 genes,

trained on every knockdown measured in both lines (1,000-1,800 genes per pair, far more than the latent
dimension). Rows are L2-normalised on the input side and centred + normalised on the output side, since the
metric only sees a row's pattern; an intercept lets the map keep the line's own mean pattern. A query's
prediction is the reliability-weighted mean of the maps applied to its donors.

    python -m src.models.xfer [--name NAME] [--rank R] [--lam L] [--repeats 0]
"""

import argparse
import json

import numpy as np

from src import cv
from src.blend import zrow
from src.models.feat import ALL_LINES, PoolIndex, latents


def _unit(X, eps=1e-9):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)


class PairTransfer:
    rank = 128          # latent dimension of the source representation
    lam = 30.0          # ridge on the map
    c_donor = 20.0      # donor reliability weights (n / (n + c)) ** p
    p_donor = 2.0
    c_fit = 20.0        # sample weights inside a pair's fit, from both endpoints' n_cells
    shared = 0.0        # mix each pair's map with one fitted on all pairs at once (linear maps only)
    lam_k = 1.0         # ridge for the kernel version
    pair_w = 0.0        # >0: also weight a donor by its pair's leave-one-out quality, to this power
    rank_out = 0        # >0: fit the map into the top-r PCs of the target responses instead of the genes
    kernel = False      # kernel ridge per pair instead of a linear map (non-linear in the source latent)
    gamma = 0.5         # kernel width, on (cos - 1)

    def __init__(self, **options):
        for key, value in options.items():
            if not hasattr(type(self), key):
                raise KeyError(key)
            setattr(self, key, value)

    # ------------------------------------------------------------------ fit

    def fit(self, pool):
        self.index = PoolIndex(pool)
        Z = latents(pool, use_cache=True)[:, :self.rank].astype(np.float64)
        self.Z = _unit(Z)
        n = self.index.n_cells
        self.weight = (n / (n + self.c_donor)) ** self.p_donor
        self.rel = n / (n + self.c_fit)

        Y = np.asarray(pool.Y, dtype=np.float64)
        self.T = zrow(np.nan_to_num(Y, nan=0.0))            # pattern of each pool entry
        self.basis = None
        if self.rank_out:
            _, _, Vt = np.linalg.svd(self.T, full_matrices=False)
            self.basis = Vt[:self.rank_out]                  # (r, 500)

        rows_of = {line: np.flatnonzero(self.index.lines == line) for line in ALL_LINES}
        self.maps, self.quality, blocks = {}, {}, []
        for src in ALL_LINES:
            gene_row = {g: r for g, r in zip(self.index.genes[rows_of[src]], rows_of[src])}
            for dst in ALL_LINES:
                if dst == src:
                    continue
                pairs = [(gene_row[g], r) for g, r in
                         zip(self.index.genes[rows_of[dst]], rows_of[dst]) if g in gene_row]
                if len(pairs) < 50:
                    continue
                a = np.array([p[0] for p in pairs])
                b = np.array([p[1] for p in pairs])
                w = self.rel[a] * self.rel[b]
                self.maps[(src, dst)] = self._kernel_solve(a, b, w) if self.kernel \
                    else self._solve(a, b, w)
                self.quality[(src, dst)] = self._quality(a, b, w) if self.pair_w else 1.0
                blocks.append((a, b, w))
        if self.shared:
            a = np.concatenate([x[0] for x in blocks])
            b = np.concatenate([x[1] for x in blocks])
            w = np.concatenate([x[2] for x in blocks])
            pooled = self._solve(a, b, w)
            for key, A in self.maps.items():
                self.maps[key] = (1 - self.shared) * A + self.shared * pooled
        return self

    def _quality(self, a, b, w):
        """How well this pair transfers: the mean row-Pearson of exact leave-one-out predictions over the
        pair's shared genes. A gene's own measurement never enters its own prediction, so the number is an
        honest estimate of the pair's value as a donor."""
        T = self.T[b]
        if self.kernel:
            Za = self.Z[a]
            K = np.exp((Za @ Za.T - 1.0) / self.gamma)
            K[np.diag_indices_from(K)] += self.lam_k / np.maximum(w, 1e-3)
            Kinv = np.linalg.inv(K)
            loo = T - (Kinv @ T) / np.diag(Kinv)[:, None]
        else:
            X = np.concatenate([self.Z[a], np.ones((len(a), 1))], axis=1)
            penalty = self.lam * np.eye(X.shape[1]); penalty[-1, -1] = 1e-6
            M = np.linalg.inv((X * w[:, None]).T @ X + penalty)
            h = np.einsum("ij,jk,ik->i", X, M, X) * w
            pred = X @ (M @ ((X * w[:, None]).T @ T))
            loo = (pred - h[:, None] * T) / np.maximum(1.0 - h, 1e-6)[:, None]
        u = loo - loo.mean(axis=1, keepdims=True)
        v = T - T.mean(axis=1, keepdims=True)
        r = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-12)
        return float(max(np.mean(r), 1e-3))

    def _kernel_solve(self, a, b, w):
        """Kernel ridge from the source latents to the target patterns, over this pair's shared genes."""
        Za = self.Z[a]
        K = np.exp((Za @ Za.T - 1.0) / self.gamma)
        K[np.diag_indices_from(K)] += self.lam_k / np.maximum(w, 1e-3)
        alpha = np.linalg.solve(K, self.T[b])
        return (Za, alpha)

    def _solve(self, a, b, w):
        """Ridge from the source latents (plus an intercept) to the target patterns."""
        X = np.concatenate([self.Z[a], np.ones((len(a), 1))], axis=1)
        T = self.T[b]
        if self.basis is not None:
            T = T @ self.basis.T
        Xw = X * w[:, None]
        G = Xw.T @ X
        penalty = self.lam * np.eye(X.shape[1])
        penalty[-1, -1] = 1e-6                               # the intercept is not penalised
        A = np.linalg.solve(G + penalty, Xw.T @ T)
        return A @ self.basis if self.basis is not None else A

    # -------------------------------------------------------------- predict

    def predict(self, queries):
        entries = list(zip(queries["line"].to_numpy(), queries["target_gene"].to_numpy()))
        D = self.index.donors(entries)
        out = np.zeros((len(entries), self.T.shape[1]))
        total = np.zeros(len(entries))
        for j, src in enumerate(ALL_LINES):
            rows = np.flatnonzero(D[:, j] >= 0)
            if not len(rows):
                continue
            donor = D[rows, j]
            for dst in np.unique([entries[i][0] for i in rows]):
                A = self.maps.get((src, dst))
                if A is None:
                    continue
                sel = rows[[entries[i][0] == dst for i in rows]]
                d = D[sel, j]
                if self.kernel:
                    Za, alpha = A
                    P = np.exp((self.Z[d] @ Za.T - 1.0) / self.gamma) @ alpha
                else:
                    P = np.concatenate([self.Z[d], np.ones((len(d), 1))], axis=1) @ A
                w = self.weight[d]
                if self.pair_w:
                    w = w * self.quality[(src, dst)] ** self.pair_w
                out[sel] += w[:, None] * P
                total[sel] += w
        empty = total <= 0
        out[~empty] /= total[~empty, None]
        if empty.any():                                      # never happens in CV or test
            out[empty] = 1e-6 * np.random.default_rng(0).standard_normal((empty.sum(), out.shape[1]))
        return zrow(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="xfer_a")
    ap.add_argument("--options", default="{}")
    ap.add_argument("--repeats", default="0,1")
    args = ap.parse_args()
    options = json.loads(args.options)
    repeats = tuple(int(r) for r in args.repeats.split(","))
    cv.run_model(args.name, lambda: PairTransfer(**options), config={"model": "xfer", **options},
                 notes="linear map per ordered line pair, latent source", repeats=repeats)


if __name__ == "__main__":
    main()
