"""Shared features: SVD latents, reliability-weighted donor aggregation, in-line kernel ridge.

The in-line kernel ridge (`InLineKRR`) predicts a query's response as a kernel-weighted combination of
the *other* knockdowns measured in the target line, the kernel being a function of the cosine similarity
between the knockdowns' donor profiles (their responses in the other lines). It generalises submission 2's
KNN term (top-k softmax) to a ridge over all the references, with each reference's weight in the fit scaled
by its reliability n/(n+c).

It also returns **exact leave-one-out predictions for every pool entry** (`pool_predictions`): for kernel
ridge, with A = (K + λD)^{-1} Y, the LOO prediction of reference r is y_r − A_r / [(K + λD)^{-1}]_rr.
Those are honest in-line predictions for the training rows (the row's own response never enters its own
prediction, exactly as at test time), so they can be used as inputs to a model trained on the pool.

Caching: the pool's SVD latents and the KRR predictions are cached under cache/, keyed by the pool's and
the queries' ids, so that the ten seeds of a network do not recompute them.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

from src import cv

ALL_LINES = cv.SCORED_LINES + cv.EXTRA_LINES
CACHE = cv.ROOT / "cache"
SVD_RANK = 512
SVD_SEED = 0


def _hash(items):
    h = hashlib.sha1()
    for x in items:
        h.update(str(x).encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def pool_key(pool):
    return _hash(pool.meta["id"].tolist())


def query_key(queries):
    return _hash(queries["id"].tolist())


class PoolIndex:
    """Donor bookkeeping for one pool."""

    def __init__(self, pool):
        self.pool = pool
        self.lines = pool.meta["line"].to_numpy()
        self.genes = pool.meta["target_gene"].to_numpy()
        self.n_cells = pool.meta["n_cells"].to_numpy().astype(np.float64)
        self.lookup = {key: i for i, key in enumerate(zip(self.lines, self.genes))}

    def donors(self, entries):
        """(n, 6) pool rows of the same knockdown in the other lines, -1 where missing (ALL_LINES order)."""
        D = np.full((len(entries), len(ALL_LINES)), -1, dtype=np.int64)
        for i, (line, gene) in enumerate(entries):
            for j, other in enumerate(ALL_LINES):
                if other != line:
                    D[i, j] = self.lookup.get((other, gene), -1)
        return D


def latents(pool, rank=SVD_RANK, use_cache=True, matrix=None, tag=""):
    """Truncated-SVD latents of the pool's response matrix (NaN -> 0), one row per pool entry.
    `matrix` replaces pool.R (e.g. a denoised copy); `tag` then keeps the cache entries apart."""
    key = f"lat_{pool_key(pool)}_{rank}{tag}"
    path = CACHE / f"{key}.npy"
    if use_cache and path.exists():
        return np.load(path)
    R = np.nan_to_num(np.asarray(pool.R if matrix is None else matrix), nan=0.0)
    with threadpool_limits(limits=4):
        Z = TruncatedSVD(rank, random_state=SVD_SEED, n_iter=3).fit_transform(R).astype(np.float32)
    if use_cache:   # atomic: several seed processes may build the same fold at once
        CACHE.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, Z)
        os.replace(tmp, path)
    return Z


def donor_latent(Z, D, weights, eps=1e-9):
    """Reliability-weighted mean of the donors' latents, L2-normalised. Returns (latent, n_donors, w_sum)."""
    present = D >= 0
    n = present.sum(axis=1)
    W = np.where(present, weights[np.clip(D, 0, None)], 0.0)
    total = W.sum(axis=1)
    out = np.zeros((len(D), Z.shape[1]), dtype=np.float32)
    for j in range(D.shape[1]):
        sel = present[:, j]
        if sel.any():
            out[sel] += (W[sel, j, None] * Z[D[sel, j]]).astype(np.float32)
    out /= (total[:, None] + eps)
    out /= (np.linalg.norm(out, axis=1, keepdims=True) + eps)
    return out, n, total


def donor_profile(Y, D, weights, eps=1e-9):
    """Reliability-weighted mean response of the donors over the columns of Y (NaN treated as absent)."""
    present = D >= 0
    num = np.zeros((len(D), Y.shape[1]), dtype=np.float64)
    den = np.zeros((len(D), Y.shape[1]), dtype=np.float64)
    for j in range(D.shape[1]):
        sel = np.flatnonzero(present[:, j])
        if not len(sel):
            continue
        block = Y[D[sel, j]]
        ok = np.isfinite(block)
        w = weights[D[sel, j]][:, None] * ok
        num[sel] += w * np.where(ok, block, 0.0)
        den[sel] += w
    return (num / np.maximum(den, eps)).astype(np.float32), present.sum(axis=1)


class InLineKRR:
    """Kernel ridge over the other knockdowns of the target line.

    rank/gamma/lam: SVD rank, kernel width, ridge. c_donor/p_donor: donor weights (n/(n+c))^p when the
    donor latents are averaged. c_ref: each reference's ridge penalty is divided by n/(n+c_ref), so noisy
    references are fitted more loosely. If `clip`, the kernel row of a reference with the query's own gene
    is removed (it never happens in CV/test, where the query is out of the pool).
    """

    rank = SVD_RANK
    gamma = 0.5
    lam = 1.0
    c_donor = 50.0
    p_donor = 2.0
    c_ref = 50.0
    std_refs = False      # row-standardise the reference responses before the solve
    use_cache = True

    def __init__(self, **options):
        for key, value in options.items():
            if not hasattr(type(self), key):
                raise ValueError(f"unknown option {key}")
            setattr(self, key, value)

    def config(self):
        return {k: getattr(self, k) for k in ("rank", "gamma", "lam", "c_donor", "p_donor", "c_ref",
                                             "std_refs")}

    def fit(self, pool):
        self.idx = PoolIndex(pool)
        self.pool = pool
        self.Z = latents(pool, self.rank, self.use_cache)
        self.Y = np.nan_to_num(np.asarray(pool.Y), nan=0.0).astype(np.float32)
        if self.std_refs:
            T = self.Y - self.Y.mean(axis=1, keepdims=True)
            self.T = (T / (T.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)
        else:
            self.T = self.Y
        n = self.idx.n_cells
        self.w_donor = ((n / (n + self.c_donor)) ** self.p_donor).astype(np.float32)
        self.rel = (n / (n + self.c_ref)).astype(np.float32)

        entries = list(zip(self.idx.lines, self.idx.genes))
        D = self.idx.donors(entries)
        self.zq_pool, self.nd_pool, _ = donor_latent(self.Z, D, self.w_donor)

        self.refs, self.alpha, self.loo = {}, {}, {}
        for line in ALL_LINES:   # extra lines too: their LOO predictions are inputs for the network
            refs = np.flatnonzero((self.idx.lines == line) & (self.nd_pool > 0))
            Zr = self.zq_pool[refs].astype(np.float64)
            K = np.exp((Zr @ Zr.T - 1.0) / self.gamma)
            K[np.diag_indices_from(K)] += self.lam / np.maximum(self.rel[refs], 1e-3)
            Kinv = np.linalg.inv(K)
            A = Kinv @ self.T[refs]
            self.refs[line] = refs
            self.alpha[line] = A
            self.loo[line] = self.T[refs] - A / np.diag(Kinv)[:, None]
        return self

    def pool_predictions(self):
        """Exact leave-one-out in-line prediction for every pool entry (zeros where none is possible)."""
        P = np.zeros_like(self.T)
        has = np.zeros(len(self.Y), dtype=bool)
        for line in ALL_LINES:
            refs = self.refs[line]
            P[refs] = self.loo[line].astype(np.float32)
            has[refs] = True
        return P, has

    def predict_entries(self, entries):
        D = self.idx.donors(entries)
        zq, nd, _ = donor_latent(self.Z, D, self.w_donor)
        lines = np.array([line for line, _ in entries])
        genes = np.array([gene for _, gene in entries])
        out = np.zeros((len(entries), self.T.shape[1]), dtype=np.float32)
        for line in np.unique(lines):
            q = np.flatnonzero(lines == line)
            if not len(q):
                continue
            refs = self.refs[line]
            k = np.exp((zq[q].astype(np.float64) @ self.zq_pool[refs].astype(np.float64).T - 1.0) / self.gamma)
            same = genes[q][:, None] == self.idx.genes[refs][None, :]
            if same.any():
                k[same] = 0.0
            out[q] = (k @ self.alpha[line]).astype(np.float32)
        return out

    def predict(self, queries):
        return self.predict_entries(list(zip(queries["line"], queries["target_gene"])))


def cleaned_responses(pool, shrink, options=None, use_cache=True):
    """The pool's responses with every scored-gene measurement shrunk toward its own exact leave-one-out
    prediction, rescaled to that entry's mean and spread. A low-cell entry is a noisy measurement of the
    truth, and the model's own prediction for it is an independent estimate: mixing the two gives the
    donors a cleaner profile. Only the inputs are cleaned; targets elsewhere stay the raw measurement."""
    loo, has = channel_model(pool, "gkrr", options or {"beta": 0.3}, use_cache).pool_predictions()
    Y = np.asarray(pool.Y, dtype=np.float32)
    mu = np.nanmean(Y, axis=1, keepdims=True)
    sd = np.nanstd(Y, axis=1, keepdims=True)
    blend = np.where(np.isfinite(Y), (1 - shrink) * Y + shrink * (loo * sd + mu), Y)
    R = np.array(pool.R, dtype=np.float32, copy=True)
    R[:, pool.scored_idx] = np.where(has[:, None], blend, Y)
    return R


def channel_model(pool, kind="krr", options=None, use_cache=True):
    """A fitted in-line channel. "krr" (feat.InLineKRR, ~4 s) is refitted; "gkrr" (gkrr.GlobalKRR, whose
    exact leave-one-out needs the inverse of an 8,497 x 8,497 matrix) is fitted once per pool and its state
    cached on disk, so the ten seeds of a network share it."""
    options = dict(options or {})
    if kind == "krr":
        return InLineKRR(use_cache=use_cache, **options).fit(pool)
    if kind != "gkrr":
        raise ValueError(f"unknown channel {kind}")
    from src.models.gkrr import GlobalKRR
    model = GlobalKRR(want_loo=True, use_cache=use_cache, **options)
    key = f"gk_{pool_key(pool)}_{_hash([json.dumps(model.config(), sort_keys=True)])}"
    path = CACHE / f"{key}.npz"
    if use_cache and path.exists():
        return model.restore(pool, dict(np.load(path)))
    model.fit(pool)
    if use_cache:
        CACHE.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, **model.state_arrays())
        os.replace(tmp, path)
    return model


NAME = "krr"

if __name__ == "__main__":
    import sys
    options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    name = sys.argv[2] if len(sys.argv) > 2 else NAME
    cv.run_model(name, lambda: InLineKRR(**options), {**InLineKRR(**options).config(),
                 "model": "in-line kernel ridge on donor-profile cosine similarity"},
                 notes="new family: kernel ridge over the other knockdowns of the target line",
                 compare_with="sub2_transfer_knn", log=False)


def tensor_embeddings(pool, options=None, use_cache=True):
    """Knockdown embeddings from the tensor factorisation, cached per pool so the seeds of a network share
    one fit. Returns (U_loo, u_by_gene, gene_ids): `U_loo[i]` is pool row i's embedding fitted *without*
    that row, which is what a query sees; `u_by_gene[gene_ids[g]]` is gene g's embedding over the pool."""
    from src.models.tensor import TensorFactor
    options = dict(options or {})
    key = f"ten_{pool_key(pool)}_{_hash(sorted(options.items()))}"
    path = CACHE / f"{key}.npz"
    if use_cache and path.exists():
        with np.load(path, allow_pickle=True) as z:
            return z["loo"], z["u"], {g: i for i, g in enumerate(z["genes"])}
    model = TensorFactor(**options).fit(pool)
    loo, u = model.pool_embeddings().astype(np.float32), model.u.astype(np.float32)
    genes = np.array(list(model.gene_ids.keys()))
    if use_cache:
        CACHE.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, loo=loo, u=u, genes=genes)
        os.replace(tmp, path)
    return loo, u, dict(model.gene_ids)
