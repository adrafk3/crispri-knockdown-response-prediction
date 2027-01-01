"""Learned attention over the references of the target line: a neural kernel.

`src/models/gkrr.py` predicts a query as a kernel-weighted combination of the knockdowns measured in the
target line, the kernel being a *fixed* cosine between donor-profile latents. It reaches CV 0.649, and a
closed-form attempt to learn its metric from pair agreement failed. This model learns the similarity
end-to-end against the competition metric instead:

    prediction(q) = sum_r alpha_r y_r,   alpha = softmax_r( <W z_q, W z_r> / tau + bias[L_q, L_r] )

over the references r of the query's own line plus the query's donors (the same knockdown in other lines),
with `z` the unit-norm donor latent that gkrr uses -- computed for a reference exactly as for a query, i.e.
without that reference's own line, so training rows and test rows see the same thing. `W` is shared by the
query and the key sides, which keeps the similarity symmetric as a kernel should be; `tau` and the 6x6 line
bias are learned too. Values `y_r` are the references' own responses, row-standardised.

The query's own row is masked out of its attention (at test time it is not in the pool at all).

Optionally (`mix`) the attention output is combined with the step-3d network's own prediction from the donor
profile, both row-standardised, with a learned weight: the two use the same inputs but combine them in
different ways, which is what the stack exploits by hand.

    python -m src.models.attn probe <folds> [options-json]
    python -m src.models.attn seed <variant> <seed> [threads]
    python -m src.models.attn average <variant> [n]
"""

import copy
import json
import sys
import time

import numpy as np
import torch
from torch import nn

from src import cv
from src.blend import zrow
from src.models.a3_mlp import LEARNING_RATE, ProfileMLP, pearson_loss, predict, source_profiles
from src.models.feat import ALL_LINES, PoolIndex, donor_latent, latents

SEEDS = (8245, 1, 2, 3, 4, 5, 6, 7, 8, 9)


class AttnNet(nn.Module):
    def __init__(self, n_in, dim, n_lines, hidden=0, n_out=500, dropout=0.2, init_tau=0.1,
                 init="orthogonal"):
        super().__init__()
        self.W = nn.Linear(n_in, dim, bias=False)
        if init == "identity" and dim == n_in:
            # start exactly on gkrr's kernel: W = I makes <Wz_q, Wz_r> the plain cosine between the unit-norm
            # donor latents, so the attention begins as a soft version of the fixed-kernel model and training
            # can only move away from it if that pays.
            nn.init.eye_(self.W.weight)
        else:
            nn.init.orthogonal_(self.W.weight)
        self.log_tau = nn.Parameter(torch.tensor(float(np.log(init_tau))))
        self.bias = nn.Parameter(torch.zeros(n_lines, n_lines))
        self.net = ProfileMLP(n_out + n_lines, hidden, n_out, dropout) if hidden else None
        self.gate = nn.Parameter(torch.tensor(0.0)) if hidden else None

    def attend(self, zq, zr, yr, line_q, line_r, mask):
        q = self.W(zq)
        k = self.W(zr)
        logits = (q @ k.T) / torch.exp(self.log_tau) + self.bias[line_q][:, line_r]
        logits = logits.masked_fill(mask, float("-inf"))
        return torch.softmax(logits, dim=1) @ yr


def _standardise(T, eps=1e-6):
    T = T - T.mean(dim=1, keepdim=True)
    return T / (T.std(dim=1, keepdim=True) + eps)


class AttnModel:
    """fit(pool) / predict(queries) over the frozen folds."""

    def __init__(self, seed=8245, dim=128, epochs=40, batch=256, lr=LEARNING_RATE, weight_decay=0.01,
                 init_tau=0.1, window=(31, 40), mix=0, dropout=0.2, c_donor=20.0, p_donor=2.0,
                 refs="line+donors", wd_net=None, init="orthogonal", use_cache=True):
        self.seed, self.dim, self.epochs, self.batch = seed, dim, epochs, batch
        self.lr, self.weight_decay, self.init_tau = lr, weight_decay, init_tau
        self.window, self.mix, self.dropout = tuple(window), mix, dropout
        self.c_donor, self.p_donor, self.refs = c_donor, p_donor, refs
        # the two paths do not want the same weight decay: the attention needs about 1.0, the direct network
        # 0.3, so they are optimised as separate parameter groups.
        self.wd_net = weight_decay if wd_net is None else wd_net
        self.init = init
        self.use_cache = use_cache
        self.save_epochs = list(range(self.window[0], self.window[1] + 1))

    def config(self):
        return {"model": "attn", "dim": self.dim, "epochs": self.epochs, "batch": self.batch, "lr": self.lr,
                "weight_decay": self.weight_decay, "init_tau": self.init_tau, "window": list(self.window),
                "mix": self.mix, "refs": self.refs, "c_donor": self.c_donor, "p_donor": self.p_donor,
                "wd_net": self.wd_net, "init": self.init,
                "seed": self.seed, "loss": "pearson (corrected, per entry)"}

    # ------------------------------------------------------------------ fit

    def _latents(self, pool):
        """The donor latent of every pool row, exactly as gkrr builds it (own line excluded)."""
        Z = latents(pool, use_cache=self.use_cache)
        idx = PoolIndex(pool)
        n = idx.n_cells
        w = ((n / (n + self.c_donor)) ** self.p_donor).astype(np.float32)
        D = idx.donors(list(zip(idx.lines, idx.genes)))
        zq, nd, _ = donor_latent(Z, D, w)
        return idx, Z, w, zq, nd

    def fit(self, pool):
        self.pool = pool
        self.idx, self.Z, self.w_donor, zq, nd = self._latents(pool)
        self.zq = zq
        self.pool_lines = self.idx.lines
        self.pool_genes = self.idx.genes
        self.scored_idx = pool.scored_idx
        self.line_of = np.array([ALL_LINES.index(l) for l in self.pool_lines])

        Y = np.nan_to_num(np.asarray(pool.Y), nan=0.0).astype(np.float32)
        self.values = torch.from_numpy(zrow(Y).astype(np.float32))
        self.keys = torch.from_numpy(zq.astype(np.float32))
        self.line_r = torch.from_numpy(self.line_of)
        self.gene_code = {g: i for i, g in enumerate(dict.fromkeys(self.pool_genes))}
        self.gcode = np.array([self.gene_code[g] for g in self.pool_genes])

        train_rows = np.flatnonzero(nd > 0)
        targets = torch.from_numpy(_standardise(torch.from_numpy(Y[train_rows])).numpy())

        self.profiles = None
        if self.mix:
            prof, _ = source_profiles(self.pool_lines, self.pool_genes, self.pool_lines,
                                      self.pool_genes, np.asarray(pool.R, dtype=np.float32))
            self.profiles = np.nan_to_num(prof[:, self.scored_idx], nan=0.0).astype(np.float32)

        torch.manual_seed(self.seed)
        self.model = AttnNet(zq.shape[1], self.dim, len(ALL_LINES), hidden=self.mix,
                             n_out=Y.shape[1], dropout=self.dropout, init_tau=self.init_tau,
                             init=self.init)
        attn_params = [self.model.W.weight, self.model.log_tau, self.model.bias]
        groups = [{"params": attn_params, "weight_decay": self.weight_decay}]
        if self.model.net is not None:
            groups.append({"params": list(self.model.net.parameters()) + [self.model.gate],
                           "weight_decay": self.wd_net})
        opt = torch.optim.AdamW(groups, lr=self.lr)
        rng = np.random.default_rng(self.seed)
        self.snapshots = {}
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            order = rng.permutation(len(train_rows))
            for start in range(0, len(order), self.batch):
                sel = order[start:start + self.batch]
                rows = train_rows[sel]
                opt.zero_grad()
                out = self._forward(rows, self.pool_lines[rows], self.pool_genes[rows],
                                    self.zq[rows], train=True)
                pearson_loss(out, targets[sel]).backward()
                opt.step()
            if epoch in self.save_epochs:
                self.snapshots[epoch] = copy.deepcopy(self.model.state_dict())
        return self

    def _reference_rows(self, line, gene_codes):
        """References for queries of one line: that line's entries, plus each query's donors."""
        same_line = np.flatnonzero(self.line_of == ALL_LINES.index(line))
        if self.refs == "line":
            return same_line
        donors = np.flatnonzero(np.isin(self.gcode, gene_codes) & (self.line_of != ALL_LINES.index(line)))
        return np.union1d(same_line, donors)

    def _forward(self, rows, lines, genes, zq, train=False, profiles=None):
        """One forward pass, grouped by the queries' target line."""
        out = torch.zeros((len(rows), self.values.shape[1]))
        zq_t = torch.from_numpy(np.asarray(zq, dtype=np.float32))
        codes = np.array([self.gene_code.get(g, -1) for g in genes])
        for line in np.unique(lines):
            sel = np.flatnonzero(lines == line)
            refs = self._reference_rows(line, codes[sel])
            mask = torch.from_numpy((self.gcode[refs][None, :] == codes[sel][:, None])
                                    & (self.line_of[refs][None, :] == ALL_LINES.index(line)))
            a = self.model.attend(zq_t[sel], self.keys[refs], self.values[refs],
                                  torch.full((len(sel),), ALL_LINES.index(line)),
                                  self.line_r[refs], mask)
            out[sel] = a
        if self.model.net is not None:
            P = profiles if profiles is not None else self.profiles[rows]
            one_hot = np.zeros((len(rows), len(ALL_LINES)), dtype=np.float32)
            one_hot[np.arange(len(rows)), [ALL_LINES.index(l) for l in lines]] = 1.0
            x = torch.from_numpy(np.hstack([P, one_hot]).astype(np.float32))
            direct = self.model.net(x)
            g = torch.sigmoid(self.model.gate)
            out = (1 - g) * _standardise(out) + g * _standardise(direct)
        return out

    # -------------------------------------------------------------- predict

    def predict(self, queries):
        lines = queries["line"].to_numpy()
        genes = queries["target_gene"].to_numpy()
        entries = list(zip(lines, genes))
        D = self.idx.donors(entries)
        zq, nd, _ = donor_latent(self.Z, D, self.w_donor)
        profiles = None
        if self.mix:
            prof, _ = source_profiles(lines, genes, self.pool_lines, self.pool_genes,
                                      np.asarray(self.pool.R, dtype=np.float32))
            profiles = np.nan_to_num(prof[:, self.scored_idx], nan=0.0).astype(np.float32)
        net, out = copy.deepcopy(self.model), []
        rows = np.arange(len(queries))
        for epoch in self.save_epochs:
            net.load_state_dict(self.snapshots[epoch])
            saved, self.model = self.model, net
            self.model.eval()
            with torch.no_grad():
                P = self._forward(rows, lines, genes, zq, profiles=profiles).numpy()
            self.model = saved
            out.append(zrow(P))
        return np.mean(out, axis=0).astype(np.float32)


VARIANTS = {
    "attn_a": {"epochs": 60, "window": (51, 60), "weight_decay": 1.0},
    "attn_mix": {"epochs": 60, "window": (51, 60), "weight_decay": 1.0, "wd_net": 0.3, "mix": 1024},
    "attn_line": {"epochs": 60, "window": (51, 60), "weight_decay": 1.0, "refs": "line"},
    "attn_i": {"epochs": 60, "window": (51, 60), "weight_decay": 1.0, "dim": 512,
               "init": "identity", "init_tau": 0.5},
}


def probe(folds_wanted, options):
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    scores, t0 = [], time.time()
    for f in folds_wanted:
        part = folds[(folds["repeat"] == 0) & (folds["fold"] == f)]
        hidden = part["row"].to_numpy()
        pool = comp.train.subset(np.setdiff1d(np.arange(len(comp.train)), hidden))
        m = AttnModel(**options).fit(pool)
        P = m.predict(cv.queries_of(comp.train.meta, hidden))
        scores.append(cv.row_pearson(P, comp.train.Y[hidden]))
    print(f"  {json.dumps(options, sort_keys=True):<58} "
          f"{np.concatenate(scores).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 4)
        for opts in json.loads(sys.argv[3] if len(sys.argv) > 3 else "[{}]"):
            probe([int(x) for x in sys.argv[2].split(",")], opts)
    elif sys.argv[1] == "seed":
        torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 2)
        variant, seed = sys.argv[2], int(sys.argv[3])
        cv.run_model(f"{variant}/seed_{seed}", lambda: AttnModel(seed=seed, **VARIANTS[variant]),
                     AttnModel(seed=seed, **VARIANTS[variant]).config(),
                     notes=f"step 4c {variant}", log=False)
    elif sys.argv[1] == "average":
        from src.models.a3_mlp import average_seeds
        variant, n = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10
        names = [f"{variant}/seed_{s}" for s in SEEDS[:n]]
        average_seeds(names, f"{variant}_avg{n}", {**AttnModel(**VARIANTS[variant]).config(),
                                                   "seed": list(SEEDS[:n]),
                                                   "ensemble": "row-standardised mean"})
        cv.score(f"{variant}_avg{n}")
