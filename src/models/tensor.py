"""Latent factors on the (line x knocked-down gene x measured gene) tensor.

The data is a tensor: 6 cell lines x 2,050 knocked-down genes x 6,546 measured genes, of which about 8,500
of the 12,300 (line, gene) slices are observed. Every other model in this repository collapses that structure
before it starts: it averages the donors (the same knockdown in the other lines) into one 500-number profile
and hands that to a regressor. This model does not. It factorises the tensor

    R[L, g, :]  ~  u_g . A_L . B

where `u_g` is an embedding of the knocked-down gene, learned **jointly from every line in which that gene was
measured**, `A_L` is a decoder specific to the cell line, and `B` is a gene basis shared by all lines. A query
(L, g) is predicted by `u_g A_L B`: the gene's embedding already carries everything the pool knows about the
knockdown, from however many lines happened to measure it, instead of a flat average of their responses.

Fitting is weighted alternating least squares, each block in closed form:

* `A_L` given u, B: a ridge over the entries of line L.
* `u_g` given A, B: a ridge over the lines where g was measured (6 distinct Gram matrices, precomputed).
* `B` given u, A: a ridge over every entry, then re-orthonormalised with the rotation absorbed into A, which
  keeps `||R - uAB||^2 = ||R B' - uA||^2` exact so that the two cheap blocks can work in the projected space.

Rows are centred and scaled to unit norm before fitting, so every entry weighs the same in the loss, as in the
metric, and each entry's squared error is then `2(1 - cosine)`: minimising it maximises the score directly.
Entries are weighted by their reliability `(n_cells / (n_cells + c))^p`.

    python -m src.models.tensor [--name NAME] [--options JSON] [--repeats 0]
"""

import argparse
import json

import numpy as np
from scipy.linalg import svd as dense_svd
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

from src import cv
from src.blend import zrow
from src.models.feat import ALL_LINES

SVD_SEED = 0


def _row_norm(R):
    """Centre each row over the measured genes and scale it to unit norm (NaN treated as 0)."""
    R = np.nan_to_num(np.asarray(R, dtype=np.float32), nan=0.0)
    R = R - R.mean(axis=1, keepdims=True)
    return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)


class TensorFactor:
    rank = 256          # size of the shared gene basis B
    dim = 64            # size of the knockdown embedding u
    lam_u = 1.0         # ridge on the embeddings
    lam_a = 1.0         # ridge on the line decoders
    lam_b = 1.0         # ridge on the gene basis
    sweeps = 12         # inner u / A alternations
    basis_steps = 2     # how many times the gene basis is refitted (each one re-projects R)
    c_cells = 20.0      # entry weights (n / (n + c)) ** p
    p_cells = 1.0
    row_norm = True
    scored_only = False   # fit on the 500 scored genes only: the squared error per row is then exactly
                          # 2(1 - Pearson), i.e. the competition metric
    decode = "basis"      # "basis": predict u A B. "scored": refit a per-line decoder from u straight to the
                          # 500 scored responses, so the embedding uses all 6,546 genes but the decoder is
                          # fitted on what is actually scored.
    threads = 4

    def __init__(self, **options):
        for key, value in options.items():
            if not hasattr(type(self), key):
                raise KeyError(key)
            setattr(self, key, value)

    # ------------------------------------------------------------------ fit

    def fit(self, pool):
        self.scored_idx = np.asarray(pool.scored_idx)
        lines = pool.meta["line"].to_numpy()
        genes = pool.meta["target_gene"].to_numpy()
        n_cells = pool.meta["n_cells"].to_numpy().astype(np.float64)

        self.gene_ids = {g: i for i, g in enumerate(dict.fromkeys(genes))}
        self.gi = np.array([self.gene_ids[g] for g in genes])
        self.li = np.array([ALL_LINES.index(l) for l in lines])
        self.n_genes = len(self.gene_ids)
        w = (n_cells / (n_cells + self.c_cells)) ** self.p_cells
        self.w = (w / w.mean()).astype(np.float64)

        M = np.asarray(pool.R)[:, self.scored_idx] if self.scored_only else np.asarray(pool.R)
        R = _row_norm(M) if self.row_norm else np.nan_to_num(M, nan=0.0)
        rank = min(self.rank, R.shape[1] - 1)

        with threadpool_limits(limits=self.threads):
            svd = TruncatedSVD(rank, random_state=SVD_SEED, n_iter=4).fit(R)
            self.B = svd.components_.astype(np.float64)            # (rank, 6546), orthonormal rows
            C = (R @ self.B.T).astype(np.float64)                  # (n, rank)

            # start from the donor mean in latent space: u_g = mean of the gene's rows, top `dim` directions
            self.rank_used = rank
            self.A = np.zeros((len(ALL_LINES), self.dim, rank))
            self.A[:, :, :self.dim] = np.eye(self.dim)
            self.u = np.zeros((self.n_genes, self.dim))
            np.add.at(self.u, self.gi, C[:, :self.dim])
            counts = np.maximum(np.bincount(self.gi, minlength=self.n_genes), 1)[:, None]
            self.u /= counts

            for step in range(max(self.basis_steps, 1)):
                for _ in range(self.sweeps):
                    self._update_A(C)
                    self._update_u(C)
                if step < self.basis_steps - 1:
                    C = self._update_B(R)
            self.loss = self._objective(C)
            self.C = C
            if self.decode == "scored":
                self._fit_scored_decoder(pool)
        return self

    def _fit_scored_decoder(self, pool):
        """A per-line ridge from the embedding to the row-normalised scored response."""
        T = _row_norm(np.asarray(pool.R)[:, self.scored_idx]).astype(np.float64)
        self.D = np.zeros((len(ALL_LINES), self.dim, len(self.scored_idx)))
        for l in range(len(ALL_LINES)):
            rows = np.flatnonzero(self.li == l)
            if not len(rows):
                continue
            U = self.u[self.gi[rows]]
            Uw = U * self.w[rows, None]
            G = Uw.T @ U + self.lam_a * np.eye(self.dim)
            self.D[l] = np.linalg.solve(G, Uw.T @ T[rows])

    def pool_embeddings(self):
        """Exact leave-one-out embedding for every pool row: the row's own measurement never enters its own
        embedding, exactly as at query time, so these are honest inputs for a model trained on the pool."""
        grams = [self.A[l] @ self.A[l].T for l in range(len(ALL_LINES))]
        M = np.zeros((self.n_genes, self.dim, self.dim))
        b = np.zeros((self.n_genes, self.dim))
        for l in range(len(ALL_LINES)):
            rows = np.flatnonzero(self.li == l)
            if not len(rows):
                continue
            wl = self.w[rows]
            np.add.at(M, self.gi[rows], wl[:, None, None] * grams[l])
            np.add.at(b, self.gi[rows], wl[:, None] * (self.C[rows] @ self.A[l].T))
        M += self.lam_u * np.eye(self.dim)
        Mi = M[self.gi] - self.w[:, None, None] * np.stack([grams[l] for l in self.li])
        bi = b[self.gi] - self.w[:, None] * np.einsum("nk,ndk->nd", self.C, self.A[self.li])
        Mi += self.lam_u * np.eye(self.dim) * 0     # already in M
        return np.linalg.solve(Mi, bi[:, :, None])[:, :, 0]

    def embeddings(self, queries):
        """The embedding of each query's knocked-down gene (fitted without that query's own line)."""
        genes = queries["target_gene"].to_numpy()
        out = np.zeros((len(genes), self.dim))
        for i, g in enumerate(genes):
            j = self.gene_ids.get(g)
            if j is not None:
                out[i] = self.u[j]
        return out

    def _update_A(self, C):
        """Each line's decoder, from the entries measured in that line."""
        for l in range(len(ALL_LINES)):
            rows = np.flatnonzero(self.li == l)
            if not len(rows):
                continue
            U = self.u[self.gi[rows]]
            Uw = U * self.w[rows, None]
            G = Uw.T @ U + self.lam_a * np.eye(self.dim)
            self.A[l] = np.linalg.solve(G, Uw.T @ C[rows])

    def _update_u(self, C):
        """Each knockdown's embedding, pooling every line that measured it."""
        grams = [self.A[l] @ self.A[l].T for l in range(len(ALL_LINES))]
        M = np.zeros((self.n_genes, self.dim, self.dim))
        b = np.zeros((self.n_genes, self.dim))
        for l in range(len(ALL_LINES)):
            rows = np.flatnonzero(self.li == l)
            if not len(rows):
                continue
            wl = self.w[rows]
            np.add.at(M, self.gi[rows], wl[:, None, None] * grams[l])
            np.add.at(b, self.gi[rows], wl[:, None] * (C[rows] @ self.A[l].T))
        M += self.lam_u * np.eye(self.dim)
        self.u = np.linalg.solve(M, b[:, :, None])[:, :, 0]

    def _update_B(self, R):
        """The shared gene basis, then re-orthonormalised with the rotation absorbed into A."""
        P = np.einsum("nd,ndk->nk", self.u[self.gi], self.A[self.li])
        Pw = P * self.w[:, None]
        G = Pw.T @ P + self.lam_b * np.eye(self.rank_used)
        B = np.linalg.solve(G, Pw.T @ R)
        Ub, Sb, Vb = dense_svd(B, full_matrices=False)
        self.B = Vb
        self.A = np.einsum("ldk,km->ldm", self.A, Ub * Sb)
        return (R @ self.B.T).astype(np.float64)

    def _objective(self, C):
        P = np.einsum("nd,ndk->nk", self.u[self.gi], self.A[self.li])
        return float(np.mean(self.w * ((C - P) ** 2).sum(axis=1)))

    # -------------------------------------------------------------- predict

    def predict(self, queries):
        lines = queries["line"].to_numpy()
        genes = queries["target_gene"].to_numpy()
        out = np.zeros((len(queries), len(self.scored_idx)))
        Bs = self.B if self.scored_only else self.B[:, self.scored_idx]
        known = np.array([g in self.gene_ids for g in genes])
        for l in np.unique(lines):
            sel = np.flatnonzero((lines == l) & known)
            if not len(sel):
                continue
            U = self.u[[self.gene_ids[g] for g in genes[sel]]]
            l_i = ALL_LINES.index(l)
            out[sel] = U @ self.D[l_i] if self.decode == "scored" else U @ self.A[l_i] @ Bs
        if (~known).any():      # never happens: every test knockdown is in the pool
            out[~known] = 1e-6 * np.random.default_rng(0).standard_normal(((~known).sum(), out.shape[1]))
        return zrow(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="tensor_a")
    ap.add_argument("--options", default="{}")
    ap.add_argument("--repeats", default="0,1")
    args = ap.parse_args()
    options = json.loads(args.options)
    repeats = tuple(int(r) for r in args.repeats.split(","))
    cv.run_model(args.name, lambda: TensorFactor(**options), config={"model": "tensor", **options},
                 notes="latent factors on the (line, knockdown, gene) tensor, weighted ALS", repeats=repeats)


if __name__ == "__main__":
    main()
