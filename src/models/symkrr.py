"""Kernel ridge whose similarity between two knockdowns has three channels.

`gkrr.GlobalKRR` compares two knockdowns by one thing only: the cosine between the latents of their
donors' responses.  A query whose single donor was measured on forty cells therefore has a noisy
description of itself, and nothing else.  Two descriptions of a knocked-down gene are available that do
not use its donors at all:

**The symbol.**  Members of a protein complex are named by a common stem and a number: RPL13 / RPL15,
PSMB5 / PSMB6, NDUFA8 / NDUFB3, MRPL12 / MRPL24.  Knocking down two members of one complex gives nearly
the same response -- measured on the fold's pool, two knockdowns of the same line that share a stem have
a row correlation of 0.20 to 0.36, against 0.01 for an arbitrary pair -- and the mean response of a
query's same-stem partners *in the target line* already scores 0.46 on its own.  The stem is parsed from
`target_symbol`, a column of train.parquet and test.csv; nothing is downloaded.

**The column.**  The response matrix has a row per entry and a column per measured gene, and 1,765 of the
2,050 knocked-down genes are themselves measured.  Column g says how gene g reacts to every *other*
knockdown; it is observed for a query even though its row is not.  Co-regulated genes are usually
co-functional, so the column is a second description of the knocked-down gene.  The gene loadings of the
pool's SVD give it for free: `latents()` already factorises R, and its right singular vectors are exactly
the columns' coordinates.

    k((L, g), (L', h)) = C[L, L'] * [ exp((cos(z_g, z_h) - 1) / gamma)
                                      + sym_w * 1[stem(g) == stem(h)]
                                      + col_w * cos(v_g, v_h) ]

Each channel is a Gram matrix, so the sum is positive semi-definite and so is the product with the line
coupling (Schur).  A gene with no symbol stem or no column contributes zero to that channel, which is
what a missing description should do.

    python -m src.models.symkrr '<json options>' <name>          # full CV + val + test
    python -m src.models.symkrr grid '<json list of options>'      # repeat 0 only, no files written
"""

import json
import re
import sys

import numpy as np

from src import cv
from src.models.feat import ALL_LINES, PoolIndex, donor_latent
from src.models.gkrr import PARTNERS

SVD_SEED = 0


def stem_of(symbol, kind="alpha", min_len=3):
    """The alphabetic prefix of a gene symbol, or a fixed-length prefix. None when too short."""
    s = str(symbol).upper()
    if kind == "alpha":
        m = re.match(r"^([A-Z]+)", s)
        s = m.group(1) if m else ""
        return s if len(s) >= min_len else None
    n = int(kind)
    return s[:n] if len(s) >= n else None


def svd_parts(pool, rank, use_cache=True):
    """Row latents (n, rank) and gene loadings (6546, rank) of the pool's response matrix.

    The row latents are `feat.latents`'s, re-used from its cache.  The gene loadings are recovered from
    them exactly -- with Z = U S the latents of R, the loadings are V = R' Z (Z'Z)^{-1} -- which costs one
    matrix product instead of a second truncated SVD.
    """
    import os

    from src.models.feat import CACHE, latents, pool_key

    path = CACHE / f"svdv_{pool_key(pool)}_{rank}.npy"
    Z = latents(pool, rank, use_cache)
    if use_cache and path.exists():
        return Z, np.load(path)
    R = np.nan_to_num(np.asarray(pool.R), nan=0.0)
    G = (Z.T.astype(np.float64) @ Z.astype(np.float64))
    V = np.linalg.solve(G, (Z.T.astype(np.float64) @ R)).T.astype(np.float32)   # (6546, rank)
    if use_cache:
        CACHE.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, V)
        os.replace(tmp, path)
    return Z, V


class SymKRR:
    rank = 512
    gamma = 0.5
    lam = 0.5
    beta = 0.3
    partner = 1.0
    extra = 1.0
    c_donor = 20.0
    p_donor = 2.0
    c_ref = 50.0
    std_refs = True
    sym_w = 0.0            # weight of the shared-stem channel
    sym_kind = "alpha"
    sym_min = 3
    sym_cap = 0            # 0 = no cap; otherwise stems with more members than this are dropped
    col_w = 0.0            # weight of the column channel
    col_rank = 0           # 0 = use `rank`; the column embedding is truncated to this many dimensions
    s_pow = 1.0            # latents are U S^s_pow: 1 = feat.latents, 0 = whitened (every component equal)
    rank_use = 0           # 0 = all `rank` components; otherwise keep only the leading ones
    donor_q = 0.0          # weight a donor by (agreement of its line with the target line) ** donor_q
    use_cache = True

    def __init__(self, **options):
        for key, value in options.items():
            if not hasattr(type(self), key):
                raise ValueError(f"unknown option {key}")
            setattr(self, key, value)

    def config(self):
        return {k: getattr(self, k) for k in ("rank", "gamma", "lam", "beta", "partner", "extra",
                                              "c_donor", "p_donor", "c_ref", "std_refs", "sym_w",
                                              "sym_kind", "sym_min", "sym_cap", "col_w", "col_rank",
                                              "s_pow", "rank_use", "donor_q")}

    def _agreement(self, pool):
        """rho[a, b]: the mean per-entry correlation between lines a and b over the knockdowns measured in
        both.  A donor from a line that agrees with the target line is worth more than one from a line
        that does not, and the two extra lines agree far less (0.21-0.36) than the scored ones (0.41-0.51),
        yet every model so far weights a donor by its cell count alone."""
        Y = np.nan_to_num(np.asarray(pool.Y), nan=0.0).astype(np.float32)
        Zy = Y - Y.mean(axis=1, keepdims=True)
        Zy /= (np.linalg.norm(Zy, axis=1, keepdims=True) + 1e-9)
        rho = np.ones((len(ALL_LINES), len(ALL_LINES)))
        by_line = {l: set(self.idx.genes[self.idx.lines == l]) for l in ALL_LINES}
        for i, a in enumerate(ALL_LINES):
            for j, b in enumerate(ALL_LINES):
                if j <= i:
                    continue
                shared = sorted(by_line[a] & by_line[b])
                if len(shared) < 30:
                    continue
                u = [self.idx.lookup[(a, g)] for g in shared]
                v = [self.idx.lookup[(b, g)] for g in shared]
                rho[i, j] = rho[j, i] = float(np.mean(np.sum(Zy[u] * Zy[v], axis=1)))
        return rho

    def _donor_weights(self, entries, D):
        """(n, 6) weight of each donor: reliability, times the line-pair agreement when donor_q > 0."""
        W = np.where(D >= 0, self.w_donor[np.clip(D, 0, None)], 0.0).astype(np.float32)
        if self.donor_q:
            off = self.rho[~np.eye(len(ALL_LINES), dtype=bool)]
            q = np.clip(self.rho / off.max(), 1e-3, 1.0) ** self.donor_q
            target = np.array([ALL_LINES.index(l) for l, _ in entries])
            W = W * q[target][:, :]
        return W

    def _rescale(self, Z, V):
        """Re-weight the SVD components.  With Z = U S the cosine between two knockdowns is set by the
        leading directions -- the generic response every knockdown shares -- and the specific directions
        that tell two knockdowns apart count for almost nothing.  U S^a with a < 1 restores them."""
        k = self.rank_use or Z.shape[1]
        Z, V = Z[:, :k], V[:, :k]
        if self.s_pow != 1.0:
            sv = np.linalg.norm(Z, axis=0) + 1e-9
            Z = (Z / sv ** (1.0 - self.s_pow)).astype(np.float32)
            V = (V * sv ** (1.0 - self.s_pow)).astype(np.float32)   # keep Z V' = R
        return Z, V

    # ---------------------------------------------------------------- the three descriptions of a gene
    def _stems(self, symbols):
        return np.array([stem_of(s, self.sym_kind, self.sym_min) or "" for s in symbols])

    def _col_embed(self, genes):
        """Unit column embedding of each gene, zero when the gene is not measured."""
        k = self.col_rank or self.rank
        out = np.zeros((len(genes), k), dtype=np.float32)
        rows = [i for i, g in enumerate(genes) if g in self.gene_pos]
        if rows:
            E = self.V[[self.gene_pos[genes[i]] for i in rows], :k]
            E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
            out[rows] = E
        return out

    def coupling(self):
        C = np.zeros((len(ALL_LINES), len(ALL_LINES)))
        for i, a in enumerate(ALL_LINES):
            for j, b in enumerate(ALL_LINES):
                if a == b:
                    C[i, j] = 1.0
                else:
                    C[i, j] = self.beta
                    if (a, b) in PARTNERS:
                        C[i, j] *= self.partner
                    if b in cv.EXTRA_LINES:
                        C[i, j] *= self.extra
        return C

    def _similarity(self, zq, stems_q, colq, ref=None):
        """The three-channel similarity between a batch of queries and the references."""
        Zr, stems_r, colr = (self.zq[self.refs], self.stems[self.refs], self.col[self.refs]) \
            if ref is None else ref
        S = np.exp((zq @ Zr.T - 1.0) / self.gamma)
        if self.sym_w:
            same = (stems_q[:, None] == stems_r[None, :]) & (stems_q[:, None] != "")
            S += self.sym_w * same
        if self.col_w:
            S += self.col_w * (colq @ colr.T)
        return S

    # ------------------------------------------------------------------------------------------- fit
    def fit(self, pool):
        self.idx = PoolIndex(pool)
        self.gene_pos = {g: i for i, g in enumerate(pool.genes)}
        self.Zrows, self.V = svd_parts(pool, self.rank, self.use_cache)
        self.Zrows, self.V = self._rescale(self.Zrows, self.V)
        Y = np.nan_to_num(np.asarray(pool.Y), nan=0.0).astype(np.float32)
        if self.std_refs:
            T = Y - Y.mean(axis=1, keepdims=True)
            T = (T / (T.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)
        else:
            T = Y
        n = self.idx.n_cells
        self.w_donor = ((n / (n + self.c_donor)) ** self.p_donor).astype(np.float32)
        entries = list(zip(self.idx.lines, self.idx.genes))
        D = self.idx.donors(entries)
        self.rho = self._agreement(pool) if self.donor_q else None
        self.zq, nd = self._latent(entries, D)
        self.stems = self._stems(pool.meta["target_symbol"].to_numpy())
        if self.sym_cap:
            size = {}
            for st, g in zip(self.stems, self.idx.genes):
                size.setdefault(st, set()).add(g)
            self.stems = np.array([st if len(size[st]) <= self.sym_cap else "" for st in self.stems])
        self.col = self._col_embed(self.idx.genes)

        self.refs = np.flatnonzero(nd > 0)
        self.ref_line = np.array([ALL_LINES.index(l) for l in self.idx.lines[self.refs]])
        self.ref_gene = self.idx.genes[self.refs]
        S = self._similarity(self.zq[self.refs], self.stems[self.refs], self.col[self.refs])
        C = self.coupling()
        K = (S * C[np.ix_(self.ref_line, self.ref_line)]).astype(np.float64)
        del S
        rel = n[self.refs] / (n[self.refs] + self.c_ref)
        K[np.diag_indices_from(K)] += self.lam / np.maximum(rel, 1e-3)
        self.alpha = np.linalg.solve(K, T[self.refs].astype(np.float64)).astype(np.float32)
        del K
        self.n_out = T.shape[1]
        return self

    def _latent(self, entries, D):
        W = self._donor_weights(entries, D)
        out = np.zeros((len(D), self.Zrows.shape[1]), dtype=np.float32)
        for j in range(D.shape[1]):
            sel = D[:, j] >= 0
            if sel.any():
                out[sel] += (W[sel, j, None] * self.Zrows[D[sel, j]]).astype(np.float32)
        out /= (W.sum(axis=1)[:, None] + 1e-9)
        out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
        return out, (D >= 0).sum(axis=1)

    def predict_entries(self, entries, symbols):
        D = self.idx.donors(entries)
        zq, _ = self._latent(entries, D)
        stems_q = self._stems(symbols)
        colq = self._col_embed([g for _, g in entries])
        lines = np.array([ALL_LINES.index(line) for line, _ in entries])
        genes = np.array([g for _, g in entries])
        C = self.coupling()
        out = np.zeros((len(entries), self.n_out), dtype=np.float32)
        for start in range(0, len(entries), 512):
            sl = slice(start, min(start + 512, len(entries)))
            k = self._similarity(zq[sl], stems_q[sl], colq[sl])
            k *= C[np.ix_(lines[sl], self.ref_line)]
            same = genes[sl][:, None] == self.ref_gene[None, :]
            k[same & (lines[sl][:, None] == self.ref_line[None, :])] = 0.0
            out[sl] = k @ self.alpha
        return out

    def predict(self, queries):
        return self.predict_entries(list(zip(queries["line"], queries["target_gene"])),
                                    queries["target_symbol"].to_numpy())


# ------------------------------------------------------------------------------------------ driver
def grid(settings, repeats=(0,), folds=None):
    """Score several option sets on the given folds without writing anything."""
    comp = cv.load_data()
    all_folds = cv.load_folds(comp)
    train = comp.train
    sel = all_folds[all_folds["repeat"].isin(repeats)]
    if folds is not None:
        sel = sel[sel["fold"].isin(folds)]
    out = {}
    for options in settings:
        tag = json.dumps(options, sort_keys=True)
        preds = np.zeros((len(sel), len(train.scored_genes)), dtype=np.float32)
        for (r, f), part in sel.groupby(["repeat", "fold"], sort=True):
            hidden = part["row"].to_numpy()
            pool = train.subset(np.setdiff1d(np.arange(len(train)), hidden))
            model = SymKRR(**options).fit(pool)
            P = model.predict(cv.queries_of(train.meta, hidden))
            preds[[sel.index.get_loc(i) for i in part.index]] = P
        score = cv.row_pearson(preds, train.R[sel["row"].to_numpy()][:, train.scored_idx])
        out[tag] = float(score.mean())
        print(f"  {score.mean():.4f}  {tag}", flush=True)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "grid":
        settings = json.loads(sys.argv[2])
        reps = tuple(json.loads(sys.argv[3])) if len(sys.argv) > 3 else (0,)
        fl = tuple(json.loads(sys.argv[4])) if len(sys.argv) > 4 else None
        grid(settings, reps, fl)
    else:
        options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
        name = sys.argv[2] if len(sys.argv) > 2 else "symkrr"
        model = SymKRR(**options)
        cv.run_model(name, lambda: SymKRR(**options),
                     {**model.config(), "model": "kernel ridge, donor + symbol-stem + column channels"},
                     notes="step 5: three-channel similarity (donor latents, shared symbol stem, "
                           "column of the knocked-down gene)",
                     compare_with="gkrr_a", log=False)
