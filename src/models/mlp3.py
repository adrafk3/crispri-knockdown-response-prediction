"""Step 4b: the step-3d network, with two things it never saw.

(1) `aux`: the loss is computed on all 6,546 measured genes, not only the 500 scored ones. The scored genes
    are the metric, but the other 6,046 are measured and free: predicting them too gives the shared layers
    thirteen times more signal per training row. The output layer grows to 6,546; only the scored columns
    are used at prediction time. loss = (1 - aux) * pearson(scored) + aux * pearson(all).
(2) `in_svd`: the input gains the donor profile over the *non-scored* genes, compressed by an in-fold SVD.
    The network currently sees 500 of the donor's 6,546 numbers.

Everything else is step 3d's recipe (2x1024, dropout 0.2, AdamW wd 0.3, 60 epochs, snapshots 51-60).

    python -m src.models.mlp3 seed <variant> <seed> [threads]
    python -m src.models.mlp3 average <variant> [n]
"""

import copy
import json
import sys
import time

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from src import cv
from src.blend import zrow
from src.models.a3_mlp import BATCH_SIZE, LEARNING_RATE, ProfileMLP, pearson_loss, predict, source_profiles

LINES = ["K562", "RPE1", "Jurkat", "HepG2", "HCT116", "HEK293T"]
SEEDS = (8245, 1, 2, 3, 4, 5, 6, 7, 8, 9)


def _deep_mlp(n_in, n_hidden, n_out, dropout, depth):
    layers, width = [], n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(width, n_hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        width = n_hidden
    return torch.nn.Sequential(*layers, torch.nn.Linear(width, n_out))


class PerLineHead(torch.nn.Module):
    """Shared trunk, one linear output map per *target* line.

    The target line only ever enters as a one-hot added to the input, so it can shift the first layer's
    bias but cannot change how the latent response is written out as 500 genes. The line couplings are very
    unequal (0.42 for K562 <- Jurkat against 0.21 for RPE1 <- HEK293T), so a single shared output map has to
    average them. This gives each target line its own map, reading the line from the one-hot already in x.
    """

    def __init__(self, trunk, width, n_out, n_lines, slice_start):
        super().__init__()
        self.trunk, self.n_out, self.n_lines = trunk, n_out, n_lines
        self.slice_start = slice_start
        self.head = torch.nn.Linear(width, n_lines * n_out)
        with torch.no_grad():                 # every line starts from the same map
            w = self.head.weight.view(n_lines, n_out, width)
            b = self.head.bias.view(n_lines, n_out)
            w.copy_(w[0].unsqueeze(0).expand_as(w).clone())
            b.copy_(b[0].unsqueeze(0).expand_as(b).clone())

    def forward(self, x):
        h = self.trunk(x)
        all_lines = self.head(h).view(-1, self.n_lines, self.n_out)
        one_hot = x[:, self.slice_start:self.slice_start + self.n_lines]
        return (all_lines * one_hot.unsqueeze(-1)).sum(dim=1)


class MLP3:
    def __init__(self, seed=8245, hidden=1024, weight_decay=0.3, dropout=0.2, epochs=60, window=(51, 60),
                 aux=0.0, aux_svd=0, aux_w=0.5, donor_w="none", c_donor=20.0, p_donor=2.0, head="shared",
                 in_svd=0, clean=0.0, clean_opts=None, skip="none", embed=0, embed_opts=None,
                 drop_profile=False, per_line=False, rel_in=False, scored_targets=False, depth=2,
                 use_cache=True):
        self.seed, self.hidden, self.weight_decay, self.dropout = seed, hidden, weight_decay, dropout
        self.epochs, self.window, self.aux, self.in_svd = epochs, tuple(window), aux, in_svd
        # `aux_svd`: extra output heads trained to reproduce the response of the 6,046 *non-scored* genes,
        # compressed to `aux_svd` coordinates in an in-fold orthonormal basis. Because the basis is
        # orthonormal and the rows are centred before projecting, the cosine between two coordinate vectors
        # is the cosine between the reconstructions, so a Pearson loss on the coordinates is a Pearson loss
        # on the non-scored response -- the full auxiliary task of `aux`, at 1 % of its output width.
        self.aux_svd, self.aux_w = aux_svd, aux_w
        # `donor_w`: how the donors are averaged into the input profile -- none (the plain mean every
        # network in the stack has used so far), cells, agree, or both. See `_profiles`.
        self.donor_w, self.c_donor, self.p_donor = donor_w, c_donor, p_donor
        self.head = head     # "shared" (one output map) or "per_line" (one per target line), see PerLineHead
        self.clean, self.clean_opts = clean, dict(clean_opts or {"beta": 0.3})
        self.skip = skip   # direct path from the donor profile to the output: none / scalar / diag
        # `embed`: width of the tensor-factorisation embedding of the knocked-down gene, added to the input.
        # Training rows get the exact leave-one-out embedding, so they see what a query sees.
        self.embed, self.embed_opts = embed, dict(embed_opts or {"dim": 128, "rank": 256})
        self.drop_profile = drop_profile
        # `per_line`: instead of (or beside) the donors' mean, give the network each source line's response
        # separately, with a presence flag. The first layer can then apply a different map to each source
        # line -- the line-pair transfer that `src/models/xfer.py` showed to be worth a lot -- which a mean
        # over donors makes impossible.
        self.per_line = per_line
        # `rel_in`: scalar inputs describing how trustworthy this row's donor mean is -- how many donors it
        # came from, how many cells they pooled, and which source lines were present. The network can then
        # learn how far to trust the profile instead of treating every profile alike.
        self.rel_in = rel_in
        # `scored_targets`: train only on rows whose line is scored. 43 % of the pool's rows are HCT116 and
        # HEK293T, which come from a different laboratory and are never scored; they stay donors either way.
        # `depth`: number of hidden layers (the recipe's network has two).
        self.scored_targets, self.depth = scored_targets, depth
        self.use_cache = use_cache
        self.save_epochs = list(range(self.window[0], self.window[1] + 1))

    def config(self):
        return {"hidden": self.hidden, "weight_decay": self.weight_decay, "dropout": self.dropout,
                "epochs": self.epochs, "window": list(self.window), "aux": self.aux,
                "aux_svd": self.aux_svd, "aux_w": self.aux_w, "donor_w": self.donor_w,
                "c_donor": self.c_donor, "p_donor": self.p_donor, "head": self.head,
                "in_svd": self.in_svd,
                "clean": self.clean, "clean_opts": self.clean_opts, "skip": self.skip,
                "embed": self.embed, "embed_opts": self.embed_opts, "drop_profile": self.drop_profile,
                "per_line": self.per_line, "rel_in": self.rel_in,
                "scored_targets": self.scored_targets, "depth": self.depth,
                "seed": self.seed, "lr": LEARNING_RATE, "batch_size": BATCH_SIZE,
                "loss": "pearson (corrected, per entry), on all measured genes when aux > 0"}

    def _agreement(self):
        """Mean correlation between the same knockdown's response in two lines, per ordered pair, from the
        pool only. Used to weight a donor by how much its line usually says about the target line."""
        by_gene = {}
        for i, (line, gene) in enumerate(zip(self.pool_lines, self.pool_genes)):
            by_gene.setdefault(gene, {})[line] = i
        R = self.R
        table = np.zeros((len(LINES), len(LINES)), dtype=np.float64)
        for a, la in enumerate(LINES):
            for b, lb in enumerate(LINES):
                if a == b:
                    continue
                rs = []
                for seen in by_gene.values():
                    if la in seen and lb in seen:
                        u = np.nan_to_num(R[seen[la]], nan=0.0)
                        v = np.nan_to_num(R[seen[lb]], nan=0.0)
                        u = u - u.mean()
                        v = v - v.mean()
                        d = np.linalg.norm(u) * np.linalg.norm(v)
                        if d > 1e-9:
                            rs.append(u @ v / d)
                table[a, b] = max(float(np.mean(rs)), 0.0) if rs else 0.0
        return table

    def _profiles(self, lines, genes):
        """Donor mean over all 6,546 measured genes (NaN where the gene has no donor).

        `donor_w` replaces the plain mean of `a3_mlp.source_profiles` by a weighted one. Two thirds of a
        three-donor query's plain mean is HCT116 and HEK293T, which come from a different laboratory and
        agree with the scored lines about half as well; the network is told only the *target* line, and it
        cannot un-mix a mean it is handed. Weights: the ordered line-pair agreement (donor line -> target
        line, from the pool) times the donor's own reliability (n / (n + c)) ** p.
        """
        if self.donor_w == "none":
            return source_profiles(lines, genes, self.pool_lines, self.pool_genes, self.R_in)
        lines = np.asarray(lines)
        genes = np.asarray(genes)
        line_at = {l: i for i, l in enumerate(LINES)}
        cells = {(l, g): n for l, g, n in zip(self.pool_lines, self.pool_genes, self.pool_cells)}
        rows_of_gene = {}
        for j, (l, g) in enumerate(zip(self.pool_lines, self.pool_genes)):
            rows_of_gene.setdefault(g, []).append(j)
        profiles = np.full((len(lines), self.R_in.shape[1]), np.nan, dtype=np.float32)
        n_sources = np.zeros(len(lines), dtype=int)
        for i, (line, gene) in enumerate(zip(lines, genes)):
            rows = [j for j in rows_of_gene.get(gene, []) if self.pool_lines[j] != line]
            n_sources[i] = len(rows)
            if not rows:
                continue
            w = np.ones(len(rows), dtype=np.float64)
            if self.donor_w in ("agree", "both"):
                w *= np.array([self.agree[line_at[self.pool_lines[j]], line_at[line]] for j in rows])
            if self.donor_w in ("cells", "both"):
                n = np.array([cells[(self.pool_lines[j], gene)] for j in rows], dtype=np.float64)
                w *= (n / (n + self.c_donor)) ** self.p_donor
            if not np.isfinite(w).all() or w.sum() <= 0:
                w = np.ones(len(rows), dtype=np.float64)
            block = self.R_in[rows]
            ok = np.isfinite(block)
            wb = w[:, None] * ok
            total = wb.sum(axis=0)
            sums = (wb * np.where(ok, block, 0.0)).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                profiles[i] = np.where(total > 0, sums / np.maximum(total, 1e-12), np.nan)
        return profiles, n_sources

    def _rel_blocks(self, lines, genes):
        """Donor count, pooled cells and which source lines are present."""
        cells = {(l, g): n for l, g, n in zip(self.pool_lines, self.pool_genes, self.pool_cells)}
        n = len(lines)
        out = np.zeros((n, 3 + len(LINES)), dtype=np.float32)
        for i, (line, gene) in enumerate(zip(lines, genes)):
            got = [(j, cells[(src, gene)]) for j, src in enumerate(LINES)
                   if src != line and (src, gene) in cells]
            out[i, 0] = len(got)
            out[i, 1] = np.log1p(sum(c for _, c in got))
            out[i, 2] = np.log1p(np.mean([c for _, c in got])) if got else 0.0
            for j, _ in got:
                out[i, 3 + j] = 1.0
        return out

    def _per_line_blocks(self, lines, genes):
        """One block per source line: that line's measurement of the same knockdown, zero when it has none,
        plus a presence flag. The target line's own block is always zero (it is what we must predict)."""
        Ys = self.R_in[:, self.scored_idx]
        rows = {(l, g): i for i, l, g in zip(range(len(self.pool_lines)), self.pool_lines, self.pool_genes)}
        n, k = len(lines), len(self.scored_idx)
        out = np.zeros((n, len(LINES) * k), dtype=np.float32)
        flags = np.zeros((n, len(LINES)), dtype=np.float32)
        for j, src in enumerate(LINES):
            for i, (line, gene) in enumerate(zip(lines, genes)):
                if src == line:
                    continue
                r = rows.get((src, gene))
                if r is not None:
                    out[i, j * k:(j + 1) * k] = np.nan_to_num(Ys[r], nan=0.0)
                    flags[i, j] = 1.0
        return out, flags

    def _inputs(self, profiles, lines, train=False, embed=None):
        scored = np.nan_to_num(profiles[:, self.scored_idx], nan=0.0).astype(np.float32)
        one_hot = (np.asarray(lines)[:, None] == np.array(LINES)[None, :]).astype(np.float32)
        blocks = ([one_hot] if self.drop_profile else [scored, one_hot])
        if self.per_line:
            per, flags = self._per_line_blocks(lines, self._genes_now)
            blocks = [per, flags] + blocks
        if self.rel_in:
            rel = self._rel_blocks(lines, self._genes_now)
            if train:
                self.rel_sd = np.maximum(rel.std(axis=0), 1e-9)
                self.rel_mu = rel.mean(axis=0)
                self.rel_scale = float(np.sqrt(np.mean(scored.astype(np.float64) ** 2)))
            blocks.append(((rel - self.rel_mu) / self.rel_sd * self.rel_scale).astype(np.float32))
        if self.embed:
            if train:
                self.u_sd = np.maximum(embed.std(axis=0), 1e-9)
                self.u_scale = float(np.sqrt(np.mean(scored.astype(np.float64) ** 2)))
            blocks.insert(0, (embed / self.u_sd * self.u_scale).astype(np.float32))
        if self.in_svd:
            rest = np.nan_to_num(profiles[:, self.rest_idx], nan=0.0)
            if train:
                with threadpool_limits(limits=4):
                    self.svd = TruncatedSVD(self.in_svd, random_state=0, n_iter=3).fit(rest)
                E = self.svd.transform(rest)
                self.e_sd = E.std(axis=0)
                self.e_sd[self.e_sd == 0] = 1.0
                self.e_scale = float(np.sqrt(np.mean(scored.astype(np.float64) ** 2)))
            else:
                E = self.svd.transform(rest)
            blocks.insert(1, (E / self.e_sd * self.e_scale).astype(np.float32))
        if train:      # where the target-line one-hot sits, for a per-line head
            offset = 0
            for block in blocks:
                if block is one_hot:
                    break
                offset += block.shape[1]
            self.onehot_at = offset
        return np.hstack(blocks).astype(np.float32)

    def fit(self, pool):
        self.R = np.asarray(pool.R, dtype=np.float32)
        self.pool_lines = pool.meta["line"].to_numpy()
        self.pool_genes = pool.meta["target_gene"].to_numpy()
        self.scored_idx = pool.scored_idx
        self.rest_idx = np.setdiff1d(np.arange(self.R.shape[1]), self.scored_idx)
        self.R_in = self.R
        if self.clean:
            # donors are measurements: shrink each one toward its own exact leave-one-out prediction,
            # rescaled to that entry's own mean and spread. Targets stay the raw measurement.
            from src.models.feat import channel_model
            loo, has = channel_model(pool, "gkrr", self.clean_opts, self.use_cache).pool_predictions()
            Y = np.asarray(pool.Y, dtype=np.float32)
            mu = np.nanmean(Y, axis=1, keepdims=True)
            sd = np.nanstd(Y, axis=1, keepdims=True)
            blend = np.where(np.isfinite(Y), (1 - self.clean) * Y + self.clean * (loo * sd + mu), Y)
            self.R_in = self.R.copy()
            self.R_in[:, self.scored_idx] = np.where(has[:, None], blend, Y)
        self.embed_loo = None
        if self.embed:
            from src.models.feat import tensor_embeddings
            loo, u, gene_ids = tensor_embeddings(pool, self.embed_opts, self.use_cache)
            self.embed_loo, self.embed_u, self.embed_genes = loo, u, gene_ids
        self.pool_cells = pool.meta["n_cells"].to_numpy()
        self.agree = self._agreement() if self.donor_w in ("agree", "both") else None
        self._genes_now = self.pool_genes
        profiles, n_sources = self._profiles(self.pool_lines, self.pool_genes)
        keep = n_sources > 0
        if self.scored_targets:
            keep &= np.isin(self.pool_lines, cv.SCORED_LINES)
        if self.per_line or self.rel_in:
            self._genes_now = self.pool_genes[keep]
        X = self._inputs(profiles[keep], self.pool_lines[keep], train=True,
                         embed=self.embed_loo[keep] if self.embed else None)
        target = self.R[keep] if self.aux else self.R[keep][:, self.scored_idx]
        self.n_aux = 0
        if self.aux_svd and not self.aux:
            other = np.setdiff1d(np.arange(self.R.shape[1]), self.scored_idx)
            A = np.nan_to_num(self.R[keep][:, other].astype(np.float64), nan=0.0)
            A -= A.mean(axis=1, keepdims=True)
            A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-12
            # right singular vectors of the centred, row-normalised non-scored block (in-fold only)
            _, _, Vt = np.linalg.svd(A, full_matrices=False)
            V = Vt[:self.aux_svd].T                       # (6046, k), orthonormal columns
            self.n_aux = V.shape[1]
            target = np.concatenate([target, (A @ V).astype(np.float32)], axis=1)
        self.n_out = target.shape[1]
        self.out_scored = (np.searchsorted(np.arange(self.R.shape[1]), self.scored_idx) if self.aux
                           else np.arange(len(self.scored_idx)))
        torch.manual_seed(self.seed)
        if self.head == "per_line":
            if self.depth != 2:
                raise ValueError("head='per_line' is only wired for depth 2")
            trunk = torch.nn.Sequential(
                torch.nn.Linear(X.shape[1], self.hidden), torch.nn.ReLU(), torch.nn.Dropout(self.dropout),
                torch.nn.Linear(self.hidden, self.hidden), torch.nn.ReLU(), torch.nn.Dropout(self.dropout))
            self.model = PerLineHead(trunk, self.hidden, self.n_out, len(LINES), self.onehot_at)
        else:
            self.model = (ProfileMLP(X.shape[1], self.hidden, self.n_out, self.dropout) if self.depth == 2
                          else _deep_mlp(X.shape[1], self.hidden, self.n_out, self.dropout, self.depth))
        params = list(self.model.parameters())
        self.gain = None
        if self.skip != "none":
            size = 1 if self.skip == "scalar" else len(self.scored_idx)
            self.gain = torch.nn.Parameter(torch.ones(size))
            params.append(self.gain)
        optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=self.weight_decay)
        g = torch.Generator().manual_seed(self.seed)
        self.X_scored_width = len(self.scored_idx)
        loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(target)),
                            batch_size=BATCH_SIZE, shuffle=True, generator=g)
        idx = torch.from_numpy(np.asarray(self.scored_idx, dtype=np.int64))
        self.snapshots = {}
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                out = self.model(xb)
                if self.gain is not None:
                    out = out + self.gain * xb[:, :len(self.scored_idx)]
                if self.aux:
                    loss = ((1 - self.aux) * pearson_loss(out[:, idx], yb[:, idx])
                            + self.aux * pearson_loss(out, yb))
                elif self.n_aux:
                    k = self.n_out - self.n_aux
                    loss = ((1 - self.aux_w) * pearson_loss(out[:, :k], yb[:, :k])
                            + self.aux_w * pearson_loss(out[:, k:], yb[:, k:]))
                else:
                    loss = pearson_loss(out, yb)
                loss.backward()
                optimizer.step()
            if epoch in self.save_epochs:
                self.snapshots[epoch] = copy.deepcopy(self.model.state_dict())
        return self

    def predict(self, queries):
        self._genes_now = queries["target_gene"].to_numpy()
        profiles, n_sources = self._profiles(queries["line"].to_numpy(), queries["target_gene"].to_numpy())
        if (n_sources == 0).any():
            raise ValueError("a query has no donor")
        E = None
        if self.embed:
            E = np.zeros((len(queries), self.embed_u.shape[1]), dtype=np.float32)
            for i, g in enumerate(queries["target_gene"].to_numpy()):
                j = self.embed_genes.get(g)
                if j is not None:
                    E[i] = self.embed_u[j]
        X = self._inputs(profiles, queries["line"].to_numpy(), embed=E)
        net, out = copy.deepcopy(self.model), []
        extra = (self.gain.detach().numpy() * X[:, :len(self.scored_idx)]) if self.gain is not None else 0.0
        for epoch in self.save_epochs:
            net.load_state_dict(self.snapshots[epoch])
            P = predict(net, X)
            P = P[:, self.scored_idx] if self.aux else P[:, :self.n_out - self.n_aux]
            out.append(zrow(P + extra))
        return np.mean(out, axis=0).astype(np.float32)


VARIANTS = {"mlp3_base": {}, "mlp3_aux": {"aux": 0.5},
            "mlp3_as": {"aux_svd": 128, "aux_w": 0.3},
            "mlp3_as_w5": {"aux_svd": 128, "aux_w": 0.5},
            "mlp3_as32": {"aux_svd": 32, "aux_w": 0.3},
            "mlp3_hl": {"head": "per_line"},
            "mlp3_dw": {"donor_w": "both"},
            "mlp3_dwa": {"donor_w": "agree"},
            "mlp3_dwc": {"donor_w": "cells"},
            "mlp3_svd": {"in_svd": 128}, "mlp3_wide": {"hidden": 2048},
            "mlp3_clean": {"clean": 0.6}, "mlp3_skip": {"skip": "diag"},
            "mlp3_skip_clean": {"skip": "diag", "clean": 0.6},
            "mlp3_emb": {"embed": 128}, "mlp3_emb_only": {"embed": 128, "drop_profile": True},
            "mlp3_emb256": {"embed": 256, "embed_opts": {"dim": 256, "rank": 256}},
            "mlp3_emb_clean": {"embed": 128, "clean": 0.6},
            "mlp3_pl": {"per_line": True}, "mlp3_pl_only": {"per_line": True, "drop_profile": True},
            "mlp3_pl_clean": {"per_line": True, "clean": 0.6},
            "mlp3_rel": {"rel_in": True}, "mlp3_rel_clean": {"rel_in": True, "clean": 0.6},
            "mlp3_sc": {"scored_targets": True}, "mlp3_d3": {"depth": 3},
            "mlp3_d3_clean": {"depth": 3, "clean": 0.6}}


def run_seed(variant, seed, threads=2):
    torch.set_num_threads(threads)
    name = f"{variant}/seed_{seed}"
    out = cv.PREDS_DIR / name
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()).get("test"):
        print(f"{name}: exists, skipped")
        return
    started = time.time()
    cv.run_model(name, lambda: MLP3(seed=seed, **VARIANTS[variant]),
                 MLP3(seed=seed, **VARIANTS[variant]).config(), notes=f"step 4b {variant}", log=False)
    print(f"{name}: {(time.time() - started) / 60:.1f} min", flush=True)


def average(variant, n=10):
    from src.models.a3_mlp import average_seeds
    names = [f"{variant}/seed_{s}" for s in SEEDS[:n]]
    average_seeds(names, f"{variant}_avg{n}", {**MLP3(**VARIANTS[variant]).config(),
                                               "seed": list(SEEDS[:n]), "ensemble": "row-standardised mean"})
    cv.score(f"{variant}_avg{n}")


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif sys.argv[1] == "average":
        average(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
