"""Global kernel ridge: one kernel ridge over the knockdowns of *every* line at once.

`feat.InLineKRR` predicts an entry from the other knockdowns of its own line only, and the donor profile
enters just through the similarity. Here the references are the pool entries of all six lines, and the
kernel multiplies the knockdown similarity by a line-coupling coefficient:

    k((L, g), (L', h)) = C[L, L'] * exp((cos(z_g, z_h) - 1) / gamma)

with z the reliability-weighted mean latent of the knockdown's donors. The model therefore contains both
signals of the problem as one solve. Two limits make that explicit: with C = I it is the in-line kernel
ridge, and the reference (L', g) -- the same knockdown in another line, whose donor latent is almost the
query's -- carries kernel weight ~ C[L, L'], i.e. the donor-mean transfer with a learned per-line weight.

C[L, L'] = 1 on the diagonal, `beta` off it, times `partner` for the two closest pairs (K562-Jurkat,
RPE1-HepG2) and `extra` when the reference is in a non-scored line.

    python -m src.models.gkrr '<json options>' <name>
"""

import json
import sys

import numpy as np

from src import cv
from src.models.feat import ALL_LINES, PoolIndex, donor_latent, latents

PARTNERS = {("K562", "Jurkat"), ("Jurkat", "K562"), ("RPE1", "HepG2"), ("HepG2", "RPE1")}


class GlobalKRR:
    rank = 512
    gamma = 0.5
    lam = 0.5
    beta = 0.3          # weight of a reference in another line
    partner = 1.0       # extra factor for the closest line pair
    extra = 1.0         # extra factor when the reference is in a non-scored line
    c_donor = 20.0
    p_donor = 2.0
    c_ref = 50.0
    std_refs = True
    scored_only = False
    space = "svd"        # "svd": SVD latents of the full response; "scored"/"unscored": the raw blocks
    coupling_kind = "flat"   # "flat": beta off the diagonal; "corr": beta scaled by the measured line agreement
    want_loo = False
    clean = 0.0          # shrink the donors toward their own leave-one-out prediction before building the kernel
    metric = "svd"       # "learned": reweight the latent dimensions to predict response agreement
    metric_lam = 1.0     # ridge of that fit, relative to the mean diagonal
    metric_mix = 1.0     # how far to move from the uniform metric toward the fitted one
    gammas = None        # several kernel widths added together (multi-scale); overrides gamma
    linear = 0.0         # weight of a linear term in the similarity
    col_std = False      # standardise each gene over the pool before the solve, rescale after
    shrink = 0.0         # second pass: references are replaced by (1 - s_r) y_r + s_r * their own LOO
    shrink_by_rel = True  # s_r = shrink * (1 - n/(n + c_ref)): noisy references are shrunk more
    use_cache = True

    def __init__(self, **options):
        for key, value in options.items():
            if not hasattr(type(self), key):
                raise ValueError(f"unknown option {key}")
            setattr(self, key, value)

    def config(self):
        return {k: getattr(self, k) for k in ("rank", "gamma", "lam", "beta", "partner", "extra", "c_donor",
                                              "p_donor", "c_ref", "std_refs", "scored_only", "space",
                                              "coupling_kind")}

    def line_agreement(self, pool):
        """Mean per-gene Pearson between two lines' responses, over the knockdowns measured in both."""
        Y = np.nan_to_num(np.asarray(pool.Y), nan=0.0).astype(np.float32)
        Z = Y - Y.mean(axis=1, keepdims=True)
        Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        rho = np.eye(len(ALL_LINES))
        for i, a in enumerate(ALL_LINES):
            for j, b in enumerate(ALL_LINES):
                if j <= i:
                    continue
                shared = [(self.idx.lookup[(a, g)], self.idx.lookup[(b, g)])
                          for g in set(self.idx.genes[self.idx.lines == a])
                          & set(self.idx.genes[self.idx.lines == b])]
                if shared:
                    u, v = zip(*shared)
                    rho[i, j] = rho[j, i] = float(np.mean(np.sum(Z[list(u)] * Z[list(v)], axis=1)))
        return rho

    def coupling(self):
        C = np.zeros((len(ALL_LINES), len(ALL_LINES)))
        for i, a in enumerate(ALL_LINES):
            for j, b in enumerate(ALL_LINES):
                if a == b:
                    C[i, j] = 1.0
                else:
                    C[i, j] = self.beta
                    if self.coupling_kind == "corr":
                        off = self.rho[~np.eye(len(ALL_LINES), dtype=bool)]
                        C[i, j] *= self.rho[i, j] / off.mean()
                    if (a, b) in PARTNERS:
                        C[i, j] *= self.partner
                    if b in cv.EXTRA_LINES:
                        C[i, j] *= self.extra
        return C

    def fit(self, pool):
        self.idx = PoolIndex(pool)
        Z = self.space_matrix(pool)
        self.rho = self.line_agreement(pool) if self.coupling_kind == "corr" else None
        Y = np.nan_to_num(np.asarray(pool.Y), nan=0.0).astype(np.float32)
        self.col_scale = None
        if self.col_std:
            self.col_scale = np.maximum(Y.std(axis=0), 1e-6).astype(np.float32)
            Y = Y / self.col_scale
        if self.std_refs:
            T = Y - Y.mean(axis=1, keepdims=True)
            T = (T / (T.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)
        else:
            T = Y
        n = self.idx.n_cells
        self.w_donor = ((n / (n + self.c_donor)) ** self.p_donor).astype(np.float32)
        D = self.idx.donors(list(zip(self.idx.lines, self.idx.genes)))
        self.zq, nd, _ = donor_latent(Z, D, self.w_donor)
        if self.metric == "learned":
            self.weights = self._learn_metric(nd, Y)
            self.zq = self._apply_metric(self.zq)
        self.Z = Z

        keep = nd > 0
        if self.scored_only:
            keep &= np.isin(self.idx.lines, cv.SCORED_LINES)
        self.refs = np.flatnonzero(keep)
        self.ref_line = np.array([ALL_LINES.index(l) for l in self.idx.lines[self.refs]])
        self.ref_gene = self.idx.genes[self.refs]
        Zr = self.zq[self.refs].astype(np.float32)
        S = self._shape(Zr @ Zr.T).astype(np.float64)
        C = self.coupling()
        K = S * C[np.ix_(self.ref_line, self.ref_line)]
        rel = (n[self.refs] / (n[self.refs] + self.c_ref))
        K[np.diag_indices_from(K)] += self.lam / np.maximum(rel, 1e-3)
        del S
        self.n_out = T.shape[1]
        if self.shrink > 0:
            # pass 1: exact LOO of every reference; pass 2: solve again against denoised targets
            from scipy.linalg import inv
            Kinv = inv(K.copy(), overwrite_a=True)
            A1 = Kinv @ T[self.refs].astype(np.float64)
            loo1 = T[self.refs] - A1 / np.diag(Kinv)[:, None]
            del Kinv, A1
            s = self.shrink * ((1.0 - rel) if self.shrink_by_rel else np.ones_like(rel))
            T = T.copy()
            T[self.refs] = ((1.0 - s[:, None]) * T[self.refs] + s[:, None] * loo1).astype(T.dtype)
            del loo1
        if self.want_loo:   # exact leave-one-out needs the inverse, not just a solve
            from scipy.linalg import inv
            Kinv = inv(K, overwrite_a=True)
            del K
            self.alpha = (Kinv @ T[self.refs].astype(np.float64)).astype(np.float32)
            self.loo = (T[self.refs] - self.alpha / np.diag(Kinv)[:, None]).astype(np.float32)
            del Kinv
        else:
            self.alpha = np.linalg.solve(K, T[self.refs].astype(np.float64)).astype(np.float32)
            del K
        return self

    def pool_predictions(self):
        """Exact leave-one-out prediction for every reference row of the pool (needs want_loo)."""
        P = np.zeros((len(self.idx.lines), self.n_out), dtype=np.float32)
        has = np.zeros(len(self.idx.lines), dtype=bool)
        P[self.refs] = self.loo
        has[self.refs] = True
        return P, has

    # ---- cheap save / restore of the fitted state (the inverse is computed once per pool)
    def _shape(self, S):
        """The kernel as a function of the cosine similarity: one or several widths, plus a linear term."""
        widths = self.gammas or [self.gamma]
        out = sum(np.exp((S - 1.0) / g) for g in widths) / len(widths)
        if self.linear:
            out = out + self.linear * S
        return out

    def _learn_metric(self, nd, Y):
        """Diagonal metric w fitted so that sum_k w_k z_qk z_rk predicts the response agreement of two
        knockdowns of the same line. The normal equations have a closed form: with A = Z'Z, B = Z'Yhat and
        Q the row-wise squares of Z, X'X = A*A - Q'Q and X'y = rowsum(B*B) - colsum(Q), summed over lines
        and with the self-pairs removed. No pair is ever formed explicitly."""
        K = self.zq.shape[1]
        XtX = np.zeros((K, K)); Xty = np.zeros(K)
        for line in ALL_LINES:
            rows = np.flatnonzero((self.idx.lines == line) & (nd > 0))
            if len(rows) < 50:
                continue
            Zl = self.zq[rows].astype(np.float64)
            Yl = Y[rows].astype(np.float64)
            Yl = Yl - Yl.mean(axis=1, keepdims=True)
            Yl /= np.maximum(np.linalg.norm(Yl, axis=1, keepdims=True), 1e-9)
            A = Zl.T @ Zl
            Q = Zl ** 2
            XtX += A * A - Q.T @ Q
            B = Zl.T @ Yl
            Xty += (B * B).sum(axis=1) - Q.sum(axis=0)
        ridge = self.metric_lam * np.trace(XtX) / K
        w = np.clip(np.linalg.solve(XtX + ridge * np.eye(K), Xty), 0.0, None)
        w = w / max(w.mean(), 1e-12)
        return (1.0 - self.metric_mix) + self.metric_mix * w   # mix 0 = the plain SVD metric

    def _apply_metric(self, z):
        u = z * np.sqrt(self.weights, dtype=np.float32)
        return (u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)).astype(np.float32)

    def space_matrix(self, pool):
        """The space in which two knockdowns are compared."""
        source, tag = None, ""
        if self.clean:
            from src.models.feat import cleaned_responses
            source = cleaned_responses(pool, self.clean, {"beta": 0.3}, self.use_cache)
            tag = f"_c{self.clean:g}"
        if self.space == "svd":
            return latents(pool, self.rank, self.use_cache, matrix=source, tag=tag)
        R = np.nan_to_num(np.asarray(pool.R if source is None else source), nan=0.0)
        block = R[:, pool.scored_idx] if self.space == "scored" else np.delete(R, pool.scored_idx, axis=1)
        if self.space == "unscored" and self.rank:
            from sklearn.decomposition import TruncatedSVD
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=4):
                block = TruncatedSVD(self.rank, random_state=0, n_iter=3).fit_transform(block)
        return np.ascontiguousarray(block, dtype=np.float32)

    def state_arrays(self):
        out = {"alpha": self.alpha, "refs": self.refs, "loo": self.loo}
        if self.col_scale is not None:
            out["col_scale"] = self.col_scale
        return out

    def restore(self, pool, data):
        self.idx = PoolIndex(pool)
        self.Z = self.space_matrix(pool)
        self.rho = self.line_agreement(pool) if self.coupling_kind == "corr" else None
        n = self.idx.n_cells
        self.w_donor = ((n / (n + self.c_donor)) ** self.p_donor).astype(np.float32)
        D = self.idx.donors(list(zip(self.idx.lines, self.idx.genes)))
        self.zq, nd, _ = donor_latent(self.Z, D, self.w_donor)
        if self.metric == "learned":
            Y = np.nan_to_num(np.asarray(pool.Y), nan=0.0).astype(np.float32)
            self.weights = self._learn_metric(nd, Y)
            self.zq = self._apply_metric(self.zq)
        self.refs = data["refs"]
        self.alpha = data["alpha"]
        self.loo = data["loo"]
        self.col_scale = data.get("col_scale")
        self.ref_line = np.array([ALL_LINES.index(l) for l in self.idx.lines[self.refs]])
        self.ref_gene = self.idx.genes[self.refs]
        self.n_out = self.alpha.shape[1]
        return self

    def predict_entries(self, entries):
        D = self.idx.donors(entries)
        zq, nd, _ = donor_latent(self.Z, D, self.w_donor)
        if self.metric == "learned":
            zq = self._apply_metric(zq)
        lines = np.array([ALL_LINES.index(line) for line, _ in entries])
        genes = np.array([gene for _, gene in entries])
        C = self.coupling()
        out = np.zeros((len(entries), self.n_out), dtype=np.float32)
        step = 512
        Zr = self.zq[self.refs].astype(np.float32)
        for start in range(0, len(entries), step):
            sl = slice(start, min(start + step, len(entries)))
            k = self._shape(zq[sl].astype(np.float32) @ Zr.T)
            k *= C[np.ix_(lines[sl], self.ref_line)]
            same = genes[sl][:, None] == self.ref_gene[None, :]
            k[same & (lines[sl][:, None] == self.ref_line[None, :])] = 0.0   # never the query itself
            out[sl] = k @ self.alpha
        return out * self.col_scale if self.col_scale is not None else out

    def predict(self, queries):
        return self.predict_entries(list(zip(queries["line"], queries["target_gene"])))


if __name__ == "__main__":
    options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    name = sys.argv[2] if len(sys.argv) > 2 else "gkrr"
    model = GlobalKRR(**options)
    cv.run_model(name, lambda: GlobalKRR(**options),
                 {**model.config(), "model": "global kernel ridge with line coupling"},
                 notes="step 4 new family: one kernel ridge over every line, with a line-coupling kernel",
                 compare_with="krr_a", log=False)
