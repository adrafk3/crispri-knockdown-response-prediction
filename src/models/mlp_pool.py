"""Step 3b (docs/strategy.md §6): the A3 MLP with per-line donors and identity-aware pooling.

Network (1a): each available donor line's profile on the 500 scored genes (NaN -> 0) + the target-line one-hot
goes through the A3 layer 1 (Linear 506->512 + ReLU), shared across donor lines. The encoded donors are pooled
with weights softmax(T[target line, donor line]) over the available donors (T: learned 6x6 table, init 0 =
uniform mean). Dropout once on the pooled vector, then the 6-bit availability mask is appended, then the A3
layer 2 (+ ReLU + dropout) and output layer. Loss, optimiser, batch size, training rows: as A3.
1b: each donor's input also carries 128 in-fold SVD components of its 6,046 non-scored genes, scaled by one
scalar (computed on the pool) so that their mean row norm equals the 500-gene block's.
Degenerate mode (plumbing check only): the donors are averaged at the input with uniform weights, no mask, and
fed to the A3 ProfileMLP itself = mathematically the A3 MLP.
2a0 (kind "mean", donor_norm "zscore"): each donor's 500-gene profile is z-scored (nan-aware, NaN -> 0) and
multiplied by one pool-computed scalar so that the mean row norm equals the raw profiles'; then A3's uniform mean.
2a / 2a_z (kind "mean", ncells_c=c): donor weights n/(n+c) from the donors' n_cells (pool entries only), on the
raw (2a) or z-scored (2a_z) profiles; input = sum_d w_d x_d / sum_d w_d.

    python -m src.models.mlp_pool check                         # A3-equivalent modes vs a3_mlp (seed 8245)
    python -m src.models.mlp_pool check-2a                      # bit-exact A3 + z-score / n_cells unit checks
    python -m src.models.mlp_pool grid-all --variant 1a         # the variant's settings x seeds {8245, 1, 2}
    python -m src.models.mlp_pool select --variant 1a           # K1-K3 against the current best MLP
    python -m src.models.mlp_pool fresh --variant 1a            # K4 (fresh seeds), attribution, refit if kept

Grid outputs (preds/mlp_pool/<variant>/grid/<setting>/seed_S/, setting = d020, d010 or d020_c100 ...):
windows.npy = row-standardised mean of the snapshot predictions over epochs 31-40, 41-50, 51-60 (float16,
(3, n_oof, 500)); curve.npy = per-row scores of each epoch 16..60; info.json. Nothing here is logged in
experiments.csv (rule 4).
"""

import argparse
import copy
import json
import time
from collections import namedtuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from torch.utils.data import DataLoader, TensorDataset

from src import cv
from src.blend import zrow
from src.models.a3_mlp import (BATCH_SIZE, CONFIG as A3_CONFIG, HIDDEN, LEARNING_RATE, LINES, SEED, WEIGHT_DECAY,
                               A3MLP, ProfileMLP, average_seeds, build_nn_inputs, pearson_loss)
from src.models.a3_mlp import predict as a3_predict
from src.models.a3_mlp import train_epoch as a3_train_epoch

OUT = cv.PREDS_DIR / "mlp_pool"
SEEDS = (SEED, 1, 2)
FRESH_SEEDS = (3, 4, 5)            # K4 of 1a / 1a' / 1b
FRESH_SEEDS_2 = tuple(range(3, 10))  # K4 of 2a0 / 2a / 2a_z (amended before any run): > 0 overall and per repeat
DROPOUTS = (0.1, 0.2)
MAX_EPOCH = 60
SAVED = tuple(range(16, MAX_EPOCH + 1))
WINDOWS = ((31, 40), (41, 50), (51, 60))
INCUMBENT = "a3_mlp_d020_w10to60_avg3"
INCUMBENT_SEED = "a3_mlp_d020_w10to60/seed_{}"
SVD_RANK = 128
NCELLS_C = (100, 30, 300)          # 2a grid, tie-break order (c = 100 measured on the donor mean, strategy §4)
# variant -> PoolMLP kwargs. kind "pool": encode each donor with A3's layer 1, then pool (1a); "input": learned
# weights on the raw profiles before A3's layer 1 (1a', named 1ap); "mean": A3's uniform donor mean (1b adds the
# SVD block; 2a0 z-scores the donors; 2a / 2a_z weight them by n_cells, c from the grid setting). All pooling
# tables are softmax over the available donors of a 6x6 table, init 0.
VARIANTS = {"1a": {"kind": "pool"}, "1ap": {"kind": "input"}, "1b": {"kind": "mean", "extra_svd": SVD_RANK},
            "2a0": {"kind": "mean", "donor_norm": "zscore"},
            "2a": {"kind": "mean"}, "2a_z": {"kind": "mean", "donor_norm": "zscore"}}
NCELLS_VARIANTS = ("2a", "2a_z")
CHECK_TOL = 1e-4

# A grid setting: directory tag, dropout, extra PoolMLP kwargs.
Setting = namedtuple("Setting", "tag dropout extra")


def tag(d):
    return f"d{int(round(d * 100)):03d}"


def wname(k):
    return f"w{WINDOWS[k][0]}-{WINDOWS[k][1]}"


def cname(st, k):
    return f"{st.tag} {wname(k)}"


def selection_of(variant):
    path = OUT / variant / "selection.json"
    return json.loads(path.read_text()) if path.exists() else None


def base_dropout(variant):
    """Dropout of the 2a grid: the winning base recipe's (M*'s 0.2 for 2a; 2a0's chosen dropout for 2a_z).
    Also checks that the 2a variant matches 2a0's verdict."""
    s = selection_of("2a0")
    if s is None or "kept" not in s:
        raise SystemExit("run 2a0 (select + fresh) before 2a")
    if s["kept"] != (variant == "2a_z"):
        raise SystemExit(f"2a0 kept = {s['kept']}: run {'2a_z' if s['kept'] else '2a'}, not {variant}")
    return s["final_recipe"]["dropout"] if s["kept"] else 0.2


def settings(variant):
    """Grid settings of a variant, in tie-break order."""
    if variant in NCELLS_VARIANTS:
        d = base_dropout(variant)
        return [Setting(f"{tag(d)}_c{c:03d}", d, {"ncells_c": float(c)}) for c in NCELLS_C]
    return [Setting(tag(d), d, {}) for d in (0.2, 0.1)]


def candidates(variant):
    """(setting, window index) in tie-break order. 1a-2a0: the default (0.2, epochs 51-60) first, then 0.2 /
    31-40, 0.2 / 41-50, 0.1 / 31-40, 41-50, 51-60. 2a: per c (100, 30, 300): windows 51-60, 41-50, 31-40."""
    sts = settings(variant)
    if variant in NCELLS_VARIANTS:
        return [(st, k) for st in sts for k in (2, 1, 0)]
    return [(sts[0], 2), (sts[0], 0), (sts[0], 1), (sts[1], 0), (sts[1], 1), (sts[1], 2)]


def setting_of(variant, recipe):
    """The Setting named in a selection's final_recipe (old files have no 'setting' key: dropout tag)."""
    want = recipe.get("setting", tag(recipe["dropout"]))
    for st in settings(variant):
        if st.tag == want:
            return st
    raise KeyError(want)


def fresh_seeds(variant):
    return FRESH_SEEDS_2 if variant.startswith("2a") else FRESH_SEEDS


def reference(variant):
    """M* for a variant: (OOF name, fresh-seed run dirs + window index or None for the incumbent's seeds).
    2a_z is judged against 2a0's refit (2a0 kept); everything else against the incumbent."""
    if variant == "2a_z":
        s = selection_of("2a0")
        st = setting_of("2a0", s["final_recipe"])
        return s["avg3_name"], ("2a0", st, WINDOWS.index(tuple(s["final_recipe"]["window"])))
    return INCUMBENT, None


def reference_fresh_rows(variant, Y):
    _, src = reference(variant)
    seeds = fresh_seeds(variant)
    if src is None:
        P = np.mean([zrow(np.load(cv.PREDS_DIR / INCUMBENT_SEED.format(s) / "oof.npy")) for s in seeds], axis=0)
    else:
        v, st, k = src
        P = seed_average([run_dir(v, st.tag, s) for s in seeds], k)
    return cv.row_pearson(P, Y)


# ------------------------------------------------------------------------------------------ network

class PoolNet(nn.Module):
    def __init__(self, n_in, n_hidden, n_out, dropout, n_lines=len(LINES)):
        super().__init__()
        self.enc = nn.Linear(n_in, n_hidden)
        self.table = nn.Parameter(torch.zeros(n_lines, n_lines))
        self.drop1 = nn.Dropout(dropout)
        self.l2 = nn.Linear(n_hidden + n_lines, n_hidden)
        self.drop2 = nn.Dropout(dropout)
        self.out = nn.Linear(n_hidden, n_out)

    def weights(self, mask, tline):
        logits = self.table[tline].masked_fill(~mask, float("-inf"))
        return torch.softmax(logits, dim=1)

    def forward(self, X, mask, tline):
        h = torch.relu(self.enc(X))                                   # (b, 6, H)
        p = (self.weights(mask, tline).unsqueeze(-1) * h).sum(dim=1)  # (b, H)
        z = torch.relu(self.l2(torch.cat([self.drop1(p), mask.to(p.dtype)], dim=1)))
        return self.out(self.drop2(z))


class InputPoolNet(nn.Module):
    """1a': the A3 ProfileMLP on [sum_d softmax(T[target, .])_d x_d, target one-hot]. The ProfileMLP is built
    first, so its initialisation is A3's; with T frozen at 0 the network is the A3 MLP."""

    def __init__(self, n_in, n_hidden, n_out, dropout, n_lines=len(LINES)):
        super().__init__()
        self.mlp = ProfileMLP(n_in + n_lines, n_hidden, n_out, dropout)
        self.table = nn.Parameter(torch.zeros(n_lines, n_lines))
        self.n_lines = n_lines

    def forward(self, X, mask, tline):
        a = torch.softmax(self.table[tline].masked_fill(~mask, float("-inf")), dim=1)
        p = (a.unsqueeze(-1) * X).sum(dim=1)
        one_hot = nn.functional.one_hot(tline, self.n_lines).to(p.dtype)
        return self.mlp(torch.cat([p, one_hot], dim=1))


def train_epoch(model, loader, optimizer):
    model.train()
    total, count = 0.0, 0
    for X, M, T, Y in loader:
        optimizer.zero_grad()
        loss = pearson_loss(model(X, M, T), Y)
        loss.backward()
        optimizer.step()
        total += loss.item() * X.shape[0]
        count += X.shape[0]
    return float(total / max(count, 1))


def net_predict(model, X, M, T, batch_size=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            out.append(model(torch.from_numpy(X[s:s + batch_size]), torch.from_numpy(M[s:s + batch_size]),
                             torch.from_numpy(T[s:s + batch_size])).numpy())
    return np.concatenate(out, axis=0)


# -------------------------------------------------------------------------------------------- model

class PoolMLP:
    """fit(pool) / predict(queries) / predict_epochs(queries). `kind`: see VARIANTS. `extra_svd`: number of SVD
    components of the non-scored genes added to each donor. `freeze_table`: keep the pooling table at 0
    (plumbing check). `donor_norm` "zscore" (kind "mean" only): z-score each donor's 500-gene profile, then one
    pool-computed scalar restores the raw mean row norm. `ncells_c` (kind "mean" only): donor weights
    n/(n+c) from the donors' n_cells. kind "mean" with none of these is the A3 MLP."""

    def __init__(self, seed=SEED, dropout=0.2, epochs=MAX_EPOCH, save_epochs=(), kind="pool", extra_svd=0,
                 freeze_table=False, donor_norm=None, ncells_c=None):
        self.seed, self.dropout, self.epochs = seed, dropout, epochs
        self.save_epochs = sorted(set(int(e) for e in save_epochs))
        self.kind, self.extra_svd, self.freeze_table = kind, extra_svd, freeze_table
        self.donor_norm, self.ncells_c = donor_norm, ncells_c
        if kind not in ("pool", "input", "mean"):
            raise ValueError(kind)
        if donor_norm not in (None, "zscore"):
            raise ValueError(donor_norm)
        if (donor_norm or ncells_c is not None) and kind != "mean":
            raise ValueError("donor_norm / ncells_c are implemented for kind 'mean' only")

    # --- donors
    @staticmethod
    def zscore_rows(Y):
        """Row z-scores over the measured (non-NaN) genes, NaN -> 0, times one scalar so that the mean row norm
        equals the raw profiles' (NaN -> 0). Returns (F float32, scale)."""
        Y = np.asarray(Y, dtype=np.float64)
        mu = np.nanmean(Y, axis=1, keepdims=True)
        sd = np.nanstd(Y, axis=1, keepdims=True)
        if not (sd > 0).all():
            raise ValueError("a donor profile is constant")
        Z = np.nan_to_num((Y - mu) / sd, nan=0.0)
        scale = float(np.linalg.norm(np.nan_to_num(Y, nan=0.0), axis=1).mean() / np.linalg.norm(Z, axis=1).mean())
        return (scale * Z).astype(np.float32), scale

    def _features(self, pool):
        """(n_pool, d) donor features of every pool entry."""
        self.feature_info = {}
        if self.donor_norm == "zscore":
            F, scale = self.zscore_rows(self.Y)
            self.feature_info["zscore_scale"] = scale
        else:
            F = np.nan_to_num(self.Y, nan=0.0)
        self.svd_info = None
        if self.extra_svd:
            other = np.setdiff1d(np.arange(pool.R.shape[1]), pool.scored_idx)
            R = np.nan_to_num(np.asarray(pool.R[:, other], dtype=np.float32), nan=0.0)
            svd = TruncatedSVD(self.extra_svd, n_iter=3, random_state=SEED).fit(R)
            Z = (R @ svd.components_.T).astype(np.float32)
            scale = float(np.linalg.norm(F, axis=1).mean() / np.linalg.norm(Z, axis=1).mean())
            F = np.hstack([F, scale * Z]).astype(np.float32)
            self.svd_info = {"explained_variance": float(svd.explained_variance_ratio_.sum()), "scale": scale}
        return F

    def _slots(self, lines, genes):
        """Pool row of each (query, donor line) slot, -1 where there is no donor (or the line is the target)."""
        idx = np.full((len(lines), len(LINES)), -1, dtype=np.int64)
        for j, line in enumerate(LINES):
            rows = self.key_index.get_indexer(pd.MultiIndex.from_arrays([np.full(len(genes), line), genes]))
            idx[:, j] = np.where(np.asarray(lines) != line, rows, -1)
        return idx

    def _inputs(self, lines, genes):
        lines, genes = np.asarray(lines), np.asarray(genes)
        idx = self._slots(lines, genes)
        mask = idx >= 0
        if self.kind == "mean" and self.ncells_c is not None:   # 2a: donor weights n/(n+c), pool n_cells only
            w = np.zeros(idx.shape, dtype=np.float64)
            n = self.ncells[idx[mask]]
            w[mask] = n / (n + self.ncells_c)
            sums = np.zeros((len(lines), self.F.shape[1]), dtype=np.float64)
            for j in range(len(LINES)):
                sel = mask[:, j]
                sums[sel] += w[sel, j, None] * self.F[idx[sel, j]]
            tot = w.sum(axis=1)
            profiles = (sums / np.where(tot > 0, tot, 1.0)[:, None]).astype(np.float32)
            return build_nn_inputs(profiles, lines), mask
        if self.kind == "mean":   # A3's source profile (uniform donor mean; the knocked-down gene stays 0)
            sums = np.zeros((len(lines), self.F.shape[1]), dtype=np.float32)
            for j in range(len(LINES)):
                sel = mask[:, j]
                sums[sel] += self.F[idx[sel, j]]
            k = mask.sum(axis=1).astype(np.float32)
            profiles = (sums / np.maximum(k, 1)[:, None]).astype(np.float32)
            return build_nn_inputs(profiles, lines), mask
        tline = np.array([LINES.index(l) for l in lines], dtype=np.int64)
        if self.kind == "input":
            X = np.zeros((len(lines), len(LINES), self.F.shape[1]), dtype=np.float32)
            for j in range(len(LINES)):
                sel = mask[:, j]
                X[sel, j] = self.F[idx[sel, j]]
            return (X, mask, tline), mask
        one_hot = np.eye(len(LINES), dtype=np.float32)[tline]
        X = np.zeros((len(lines), len(LINES), self.F.shape[1] + len(LINES)), dtype=np.float32)
        for j in range(len(LINES)):
            sel = mask[:, j]
            X[sel, j, :self.F.shape[1]] = self.F[idx[sel, j]]
            X[sel, j, self.F.shape[1]:] = one_hot[sel]
        return (X, mask, tline), mask

    # --- training
    def _prepare(self, pool):
        """Everything the inputs need, from the pool only (also used by the unit checks)."""
        self.Y = np.asarray(pool.Y, dtype=np.float32)
        self.ncells = pool.meta["n_cells"].to_numpy(dtype=np.float64)
        lines = pool.meta["line"].to_numpy()
        genes = pool.meta["target_gene"].to_numpy()
        self.key_index = pd.MultiIndex.from_arrays([lines, genes])
        self.F = self._features(pool)
        return lines, genes

    def fit(self, pool):
        lines, genes = self._prepare(pool)
        inputs, mask = self._inputs(lines, genes)
        keep = mask.any(axis=1)
        Y_tr = self.Y[keep]
        torch.manual_seed(self.seed)
        g = torch.Generator().manual_seed(self.seed)
        if self.kind == "mean":
            X_tr = inputs[keep]
            self.model = ProfileMLP(X_tr.shape[1], HIDDEN, Y_tr.shape[1], self.dropout)
            data = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
        else:
            X, M, T = (a[keep] for a in inputs)
            net = PoolNet if self.kind == "pool" else InputPoolNet
            self.model = net(X.shape[2], HIDDEN, Y_tr.shape[1], self.dropout)
            if self.freeze_table:
                self.model.table.requires_grad_(False)
            data = TensorDataset(torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(T),
                                 torch.from_numpy(Y_tr))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True, generator=g)
        self.train_losses, self.snapshots = [], {}
        for epoch in range(1, self.epochs + 1):
            if self.kind == "mean":
                self.train_losses.append(a3_train_epoch(self.model, loader, optimizer, pearson_loss))
            else:
                self.train_losses.append(train_epoch(self.model, loader, optimizer))
            if epoch in self.save_epochs:
                self.snapshots[epoch] = copy.deepcopy(self.model.state_dict())
        self.n_train = int(keep.sum())
        return self

    def _predict_with(self, net, inputs):
        return a3_predict(net, inputs) if self.kind == "mean" else net_predict(net, *inputs)

    def _query_inputs(self, queries):
        inputs, mask = self._inputs(queries["line"].to_numpy(), queries["target_gene"].to_numpy())
        if not mask.any(axis=1).all():
            raise ValueError(f"{int((~mask.any(axis=1)).sum())} queries have no donor")
        return inputs

    def predict(self, queries):
        return self._predict_with(self.model, self._query_inputs(queries))

    def predict_epochs(self, queries):
        inputs = self._query_inputs(queries)
        net = copy.deepcopy(self.model)
        out = {}
        for epoch, state in self.snapshots.items():
            net.load_state_dict(state)
            out[epoch] = self._predict_with(net, inputs)
        return out

    def pooling_table(self):
        """Learned pooling weights with every donor available: {target: {donor: weight}}."""
        if self.kind == "mean":
            return None
        T = self.model.table.detach().numpy()
        res = {}
        for t, tl in enumerate(LINES):
            others = [d for d in range(len(LINES)) if d != t]
            w = np.exp(T[t, others] - T[t, others].max())
            res[tl] = {LINES[d]: float(x) for d, x in zip(others, w / w.sum())}
        return res


class PoolRecipe:
    """A PoolMLP that predicts the mean of the row-standardised snapshot predictions over a window."""

    def __init__(self, seed, dropout, window, variant, extra=None):
        self.window = tuple(range(window[0], window[1] + 1))
        self.net = PoolMLP(seed, dropout, max(self.window), self.window, **VARIANTS[variant], **(extra or {}))

    def fit(self, pool):
        self.net.fit(pool)
        return self

    def predict(self, queries):
        per = self.net.predict_epochs(queries)
        return np.mean([zrow(per[e]) for e in self.window], axis=0).astype(np.float32)


def model_config(variant, dropout, window, seed, extra=None):
    kw = {**VARIANTS[variant], **(extra or {})}
    if kw["kind"] == "mean":
        prof = ("donor profiles z-scored over the 500 scored genes (nan-aware, NaN -> 0), x one pool scalar "
                "restoring the raw mean row norm" if kw.get("donor_norm") == "zscore"
                else "raw donor profiles (500 scored genes, NaN -> 0)")
        if kw.get("extra_svd"):
            prof += f" + {kw['extra_svd']} in-fold SVD comps of the non-scored genes, rescaled"
        how = (f"weighted donor mean, w = n_cells / (n_cells + {kw['ncells_c']:g}) (donors' n_cells, pool only)"
               if kw.get("ncells_c") is not None else "uniform donor mean")
        inputs = f"{how} of {prof}"
    else:
        inputs = {"pool": "per-line donor profiles (500 scored genes) + target one-hot, each through A3 "
                          "layer 1; availability mask after pooling",
                  "input": "per-line raw donor profiles (500 scored genes), pooled before A3's layer 1"}[kw["kind"]]
    return {**A3_CONFIG, "model": "mlp_pool", "variant": variant, "dropout": dropout, "epochs": window[1],
            "predict_epochs": list(range(window[0], window[1] + 1)), "seed": seed,
            "inputs": inputs + "; + target-line one-hot",
            "donor_norm": kw.get("donor_norm"), "ncells_c": kw.get("ncells_c"),
            "pooling": None if kw["kind"] == "mean" else
                       "softmax over available donors of a learned 6x6 table T[target, donor], init 0"}


# -------------------------------------------------------------------------------------- plumbing check

CHECK_MODES = {"mean": {"kind": "mean"}, "input_frozen": {"kind": "input", "freeze_table": True}}


def check(modes=tuple(CHECK_MODES)):
    """Seed 8245, dropout 0.2, 40 epochs, no SVD: kind 'mean' (1b's code path) and kind 'input' with the table
    frozen at 0 (1a''s code path) are both the A3 MLP, so their CV must equal a3_mlp's within CHECK_TOL.
    (Step 1a's degenerate check, now the 'mean' mode, is in plumbing_check.json.)"""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    train = comp.train
    ref = np.load(cv.PREDS_DIR / "a3_mlp" / "oof.npy")
    Y = train.Y[folds["row"].to_numpy()]
    want = cv.mean_pearson(ref, Y)
    out = {}
    for mode in modes:
        oof = np.full((len(folds), len(train.scored_genes)), np.nan, dtype=np.float32)
        for (r, f), part in folds.groupby(["repeat", "fold"], sort=True):
            hidden = part["row"].to_numpy()
            P, _, _ = cv._fit_predict(lambda: PoolMLP(seed=SEED, dropout=0.2, epochs=40, **CHECK_MODES[mode]),
                                      train, np.setdiff1d(np.arange(len(train)), hidden), train.meta.iloc[hidden],
                                      f"rep {r} fold {f}")
            oof[part.index.to_numpy()] = P
        got = cv.mean_pearson(oof, Y)
        out[mode] = {"cv": got, "cv_a3_mlp": want, "abs_diff": abs(got - want),
                     "bit_identical": bool(np.array_equal(oof, ref)),
                     "max_abs_pred_diff": float(np.max(np.abs(oof - ref))), "passed": abs(got - want) <= CHECK_TOL}
        print(f"plumbing check {mode}: CV {got:.6f} vs a3_mlp {want:.6f} (|diff| {out[mode]['abs_diff']:.1e}), "
              f"bit-identical {out[mode]['bit_identical']} (max |pred diff| {out[mode]['max_abs_pred_diff']:.1e})"
              f" -> {'PASSED' if out[mode]['passed'] else 'FAILED'}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plumbing_check_1ap_1b.json").write_text(json.dumps(out, indent=2))
    if not all(o["passed"] for o in out.values()):
        raise SystemExit("PLUMBING CHECK FAILED")
    return out


def check_2a():
    """Pre-registered checks of 2a0 / 2a: (a) kind 'mean' with neither option reproduces a3_mlp's OOF bit for
    bit (the code changed); (b) z-score unit check; (c) n_cells unit check. Any failure -> stop."""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    train = comp.train
    ref = np.load(cv.PREDS_DIR / "a3_mlp" / "oof.npy")
    Y = train.Y[folds["row"].to_numpy()]
    out = {}

    # (b) and (c) first (seconds), on the pool and queries of repeat 0, fold 0
    part = folds[(folds["repeat"] == 0) & (folds["fold"] == 0)]
    hidden = part["row"].to_numpy()
    pool = train.subset(np.setdiff1d(np.arange(len(train)), hidden))
    q = cv.queries_of(train.meta.iloc[hidden])
    ql, qg = q["line"].to_numpy(), q["target_gene"].to_numpy()

    z = PoolMLP(kind="mean", donor_norm="zscore")
    z._prepare(pool)
    meas = ~np.isnan(z.Y)
    F = z.F.astype(np.float64)
    row_mean = np.array([F[i, meas[i]].mean() for i in range(len(F))])
    row_sd = np.array([F[i, meas[i]].std() for i in range(len(F))])
    raw_norm = float(np.linalg.norm(np.nan_to_num(z.Y, nan=0.0), axis=1).mean())
    z_norm = float(np.linalg.norm(F, axis=1).mean())
    zs = {"scale": z.feature_info["zscore_scale"], "max_abs_row_mean": float(np.abs(row_mean).max()),
          "row_sd_min": float(row_sd.min()), "row_sd_max": float(row_sd.max()),
          "nan_positions_zero": bool((F[~meas] == 0).all()), "mean_row_norm_raw": raw_norm,
          "mean_row_norm_zscored": z_norm}
    zs["passed"] = bool(zs["max_abs_row_mean"] < 1e-5 and zs["row_sd_max"] - zs["row_sd_min"] < 1e-5 * zs["scale"]
                        and abs(row_sd.mean() - zs["scale"]) < 1e-5 * zs["scale"] and zs["nan_positions_zero"]
                        and abs(z_norm - raw_norm) < 1e-5 * raw_norm)
    out["zscore_unit"] = zs
    print(f"z-score unit check: scale {zs['scale']:.4f}, max |row mean| {zs['max_abs_row_mean']:.1e}, row SD "
          f"{zs['row_sd_min']:.6f}-{zs['row_sd_max']:.6f}, mean row norm {z_norm:.5f} vs raw {raw_norm:.5f} -> "
          f"{'PASSED' if zs['passed'] else 'FAILED'}", flush=True)

    nc = {}
    for norm in (None, "zscore"):
        uni = PoolMLP(kind="mean", donor_norm=norm)
        uni._prepare(pool)
        X_uni, mask = uni._inputs(ql, qg)
        small = PoolMLP(kind="mean", donor_norm=norm, ncells_c=1e-9)   # c -> 0: every weight -> 1 (uniform)
        small._prepare(pool)
        X_small, _ = small._inputs(ql, qg)
        big = PoolMLP(kind="mean", donor_norm=norm, ncells_c=1e12)     # c -> inf: weights -> n / c (prop. to n)
        big._prepare(pool)
        X_big, _ = big._inputs(ql, qg)
        idx = big._slots(ql, qg)                                        # independent n-weighted mean
        X_prop = np.zeros_like(X_uni[:, :big.F.shape[1]], dtype=np.float64)
        tot = np.zeros(len(ql))
        for i in range(len(ql)):
            for r in idx[i][idx[i] >= 0]:
                X_prop[i] += big.ncells[r] * big.F[r]
                tot[i] += big.ncells[r]
        X_prop /= tot[:, None]
        w100 = PoolMLP(kind="mean", donor_norm=norm, ncells_c=100.0)
        w100._prepare(pool)
        X_100, _ = w100._inputs(ql, qg)
        one = mask.sum(axis=1) == 1
        key = norm or "raw"
        nc[key] = {"max_abs_diff_c1e-9_vs_uniform": float(np.abs(X_small - X_uni).max()),
                   "max_abs_diff_c1e12_vs_n_weighted": float(np.abs(X_big[:, :big.F.shape[1]] - X_prop).max()),
                   "max_abs_diff_c100_vs_uniform_single_donor": float(np.abs(X_100[one] - X_uni[one]).max()),
                   "n_single_donor": int(one.sum()),
                   "mean_abs_diff_c100_vs_uniform_multi_donor": float(np.abs(X_100[~one] - X_uni[~one]).mean())}
        nc[key]["passed"] = bool(nc[key]["max_abs_diff_c1e-9_vs_uniform"] < 1e-6
                                 and nc[key]["max_abs_diff_c1e12_vs_n_weighted"] < 1e-5
                                 and nc[key]["max_abs_diff_c100_vs_uniform_single_donor"] < 1e-6
                                 and nc[key]["mean_abs_diff_c100_vs_uniform_multi_donor"] > 0)
        print(f"n_cells unit check ({key}): c=1e-9 vs uniform max |diff| "
              f"{nc[key]['max_abs_diff_c1e-9_vs_uniform']:.1e}; c=1e12 vs n-weighted mean max |diff| "
              f"{nc[key]['max_abs_diff_c1e12_vs_n_weighted']:.1e}; c=100 single-donor max |diff| "
              f"{nc[key]['max_abs_diff_c100_vs_uniform_single_donor']:.1e} ({int(one.sum())} rows); c=100 "
              f"multi-donor mean |diff| {nc[key]['mean_abs_diff_c100_vs_uniform_multi_donor']:.2e} -> "
              f"{'PASSED' if nc[key]['passed'] else 'FAILED'}", flush=True)
    out["ncells_unit"] = nc
    if not (zs["passed"] and all(v["passed"] for v in nc.values())):
        (OUT / "plumbing_check_2a.json").write_text(json.dumps(out, indent=2))
        raise SystemExit("UNIT CHECK FAILED")

    # (a) bit-exact A3 reproduction (10 fits, ~1.5 min)
    oof = np.full((len(folds), len(train.scored_genes)), np.nan, dtype=np.float32)
    for (r, f), part in folds.groupby(["repeat", "fold"], sort=True):
        hidden = part["row"].to_numpy()
        P, _, _ = cv._fit_predict(lambda: PoolMLP(seed=SEED, dropout=0.2, epochs=40, kind="mean"), train,
                                  np.setdiff1d(np.arange(len(train)), hidden), train.meta.iloc[hidden],
                                  f"rep {r} fold {f}")
        oof[part.index.to_numpy()] = P
    got, want = cv.mean_pearson(oof, Y), cv.mean_pearson(ref, Y)
    a = {"cv": got, "cv_a3_mlp": want, "bit_identical": bool(np.array_equal(oof, ref)),
         "max_abs_pred_diff": float(np.max(np.abs(oof - ref)))}
    a["passed"] = a["bit_identical"]
    out["mean_bit_exact"] = a
    print(f"A3 reproduction (kind 'mean', no options): CV {got:.6f} vs a3_mlp {want:.6f}, bit-identical "
          f"{a['bit_identical']} -> {'PASSED' if a['passed'] else 'FAILED'}", flush=True)
    (OUT / "plumbing_check_2a.json").write_text(json.dumps(out, indent=2))
    if not a["passed"]:
        raise SystemExit("PLUMBING CHECK FAILED")
    return out


# --------------------------------------------------------------------------------------------- grid

def run_dir(variant, setting_tag, s):
    return OUT / variant / "grid" / setting_tag / f"seed_{s}"


def run_grid(variant, st, s, kind="pool"):
    """60 epochs, CV only. kind 'pool' = PoolMLP of the variant at Setting st; 'a3' = the A3 MLP at st's
    dropout (attribution runs)."""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    train = comp.train
    Y = train.Y[folds["row"].to_numpy()]
    d = st.dropout
    out = run_dir(variant, st.tag, s) if kind == "pool" else OUT / "a3_attribution" / tag(d) / f"seed_{s}"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"grid {variant if kind == 'pool' else 'A3'}: setting {st.tag} (dropout {d}, {st.extra}), seed {s}",
          flush=True)
    win = np.zeros((len(WINDOWS), len(folds), len(train.scored_genes)), dtype=np.float32)
    curve = np.zeros((len(SAVED), len(folds)), dtype=np.float32)
    info = {"variant": variant, "kind": kind, "setting": st.tag, "dropout": d, "extra": st.extra, "seed": s,
            "variant_kwargs": VARIANTS[variant], "folds": cv.folds_hash(), "fits": {}}
    for (r, f), part in folds.groupby(["repeat", "fold"], sort=True):
        hidden = part["row"].to_numpy()
        make = ((lambda: PoolMLP(s, d, MAX_EPOCH, SAVED, **VARIANTS[variant], **st.extra)) if kind == "pool"
                else (lambda: A3MLP(seed=s, dropout=d, epochs=MAX_EPOCH, save_epochs=SAVED)))
        P, _, model = cv._fit_predict(make, train, np.setdiff1d(np.arange(len(train)), hidden),
                                      train.meta.iloc[hidden], f"rep {r} fold {f}")
        per = model.predict_epochs(cv.queries_of(train.meta.iloc[hidden]))
        if not np.array_equal(per[MAX_EPOCH], P):
            raise RuntimeError("the epoch-60 snapshot differs from the trained network")
        idx = part.index.to_numpy()
        Z = {}
        for k, e in enumerate(SAVED):
            if not np.isfinite(per[e]).all() or (np.ptp(per[e], axis=1) == 0).any():
                raise ValueError(f"rep {r} fold {f} epoch {e}: non-finite or constant rows")
            Z[e] = zrow(per[e])
            curve[k, idx] = cv.row_pearson(Z[e], Y[idx])
        for k, (a, b) in enumerate(WINDOWS):
            win[k, idx] = np.mean([Z[e] for e in range(a, b + 1)], axis=0)
        fit = {"train_losses": [round(x, 6) for x in model.train_losses]}
        if kind == "pool":
            fit["pooling_table"] = model.pooling_table()
            fit["svd"] = model.svd_info
            fit["features"] = model.feature_info
        info["fits"][f"rep{r}_fold{f}"] = fit
    np.save(out / "windows.npy", win.astype(np.float16))
    np.save(out / "curve.npy", curve)
    info["seconds"] = round(time.time() - started, 1)
    info["cv_windows"] = {wname(k): float(cv.row_pearson(win[k], Y).mean()) for k in range(len(WINDOWS))}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(f"  done in {info['seconds'] / 60:.1f} min; single-seed CV " +
          ", ".join(f"{k} {v:.4f}" for k, v in info["cv_windows"].items()) + "\n", flush=True)


def grid_all(variant):
    for st in settings(variant):   # tie-break order: the default setting first
        for s in SEEDS:
            if (run_dir(variant, st.tag, s) / "info.json").exists():
                print(f"{variant} {st.tag} seed {s}: exists, skipped")
                continue
            run_grid(variant, st, s)


# ------------------------------------------------------------------------------------------- select

def boot(diff, genes):
    mean, se = cv.gene_bootstrap(diff, genes)
    return {"diff": mean, "se": se, "z": mean / se if se > 0 else 0.0}


def fmt(b):
    return f"{b['diff']:+.4f} ± {b['se']:.4f} ({b['z']:+.1f} SE)"


def seed_average(dirs, k):
    """Mean over runs of window k (row-standardised already), float32."""
    return np.mean([np.load(p / "windows.npy")[k].astype(np.float32) for p in dirs], axis=0)


def context():
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    Y = comp.train.Y[folds["row"].to_numpy()]
    rep = folds["repeat"].to_numpy()
    return comp, folds, Y, folds["target_gene"].to_numpy(), np.flatnonzero(rep == 0), np.flatnonzero(rep == 1)


def select(variant):
    comp, folds, Y, genes, r0, r1 = context()
    ref, _ = reference(variant)   # each variant is judged separately against M* (step 3b revision)
    m = cv.row_pearson(np.load(cv.PREDS_DIR / ref / "oof.npy"), Y)
    cands = candidates(variant)
    key = lambda c: (c[0].tag, c[1])
    avg = {key(c): seed_average([run_dir(variant, c[0].tag, s) for s in SEEDS], c[1]) for c in cands}
    rows = {key(c): cv.row_pearson(avg[key(c)], Y) for c in cands}

    def pick(idx):   # first max = tie-break order
        return cands[int(np.argmax([rows[key(c)][idx].mean() for c in cands]))]

    c0 = pick(r0)
    k1 = boot(rows[key(c0)][r1] - m[r1], genes[r1])
    cf, picks = np.full(len(folds), np.nan), []
    for train_idx, test_idx in cv.gene_splits(folds):
        c = pick(train_idx)
        picks.append(cname(*c))
        cf[test_idx] = rows[key(c)][test_idx]
    k2 = boot(cf - m, genes)
    k3 = {"rep0": boot(cf[r0] - m[r0], genes[r0]), "rep1": boot(cf[r1] - m[r1], genes[r1])}
    final = pick(np.arange(len(folds)))
    st, kf = final
    criteria = {"K1 rep1 c0 - M* > 2 SE": k1["z"] > 2, "K2 cross-fitted - M* > 2 SE": k2["z"] > 2,
                "K3 cross-fitted - M* > 0 each repeat": k3["rep0"]["diff"] > 0 and k3["rep1"]["diff"] > 0}
    flags = []
    if key(final) != key(c0):
        flags.append(f"selection on all rows ({cname(*final)}) differs from c0 ({cname(*c0)})")
    if WINDOWS[kf][1] == MAX_EPOCH:
        flags.append("the chosen window ends at epoch 60, the last epoch trained")
    stop = k2["z"] < -2

    # the chosen 3-seed average as a preds/ entry (OOF only), for cv.compare and the blend diagnostic
    name = f"mlp_pool/{variant}/avg3_{st.tag}_{wname(kf)}"
    (cv.PREDS_DIR / name).mkdir(parents=True, exist_ok=True)
    np.save(cv.PREDS_DIR / name / "oof.npy", avg[key(final)].astype(np.float32))
    (cv.PREDS_DIR / name / "config.json").write_text(json.dumps({
        "model": name, "config": model_config(variant, st.dropout, WINDOWS[kf], list(SEEDS), st.extra),
        "folds": cv.folds_hash(), "repeats": [0, 1], "val": False, "test": False,
        "source": "grid windows (float16), mean over seeds"}, indent=2))

    by = lambda r: {"donors": {str(d): float(r[folds["n_scored_donors"].to_numpy() == d].mean()) for d in (1, 2, 3)},
                    "lines": {l: float(r[folds["line"].to_numpy() == l].mean()) for l in cv.SCORED_LINES}}
    res = {"date": time.strftime("%Y-%m-%d"), "variant": variant, "variant_kwargs": VARIANTS[variant],
           "reference": ref, "seeds": list(SEEDS),
           "reference_cv": {"cv": float(m.mean()), "rep0": float(m[r0].mean()), "rep1": float(m[r1].mean())},
           "table": [{"name": cname(*c), "cv": float(rows[key(c)].mean()), "rep0": float(rows[key(c)][r0].mean()),
                      "rep1": float(rows[key(c)][r1].mean()), "vs_ref": boot(rows[key(c)] - m, genes)}
                     for c in cands],
           "c0": cname(*c0), "K1": k1, "crossfit_picks": picks,
           "crossfit_cv": {"cv": float(cf.mean()), "rep0": float(cf[r0].mean()), "rep1": float(cf[r1].mean())},
           "K2": k2, "K3": k3, "criteria": criteria, "pass_K1_K3": all(criteria.values()),
           "final": cname(*final),
           "final_recipe": {"setting": st.tag, "dropout": st.dropout, "extra": st.extra, "window": list(WINDOWS[kf])},
           "stop_rule_triggered": bool(stop), "flags": flags, "avg3_grid_name": name,
           "by_stratum": {"chosen": by(rows[key(final)]), "reference": by(m)},
           "gains": gains(variant, rows[key(final)] - m, folds, genes)}
    if VARIANTS[variant]["kind"] != "mean":
        res["pooling_table"] = mean_pooling_table(variant, st.tag)
        res["line_diagnostic"] = line_diagnostic(res["pooling_table"])
    if variant in NCELLS_VARIANTS:
        res["ncells_weights"] = ncells_weight_diagnostic(st.extra["ncells_c"], folds)
    res["svd"] = svd_summary(variant, st.tag)
    res["zscore_scale"] = zscore_summary(variant, st.tag)
    res["blend_diagnostic"] = blend_diagnostic(name, ref)
    path = OUT / variant / "selection.json"
    if path.exists():   # keep the K4 / refit results of an earlier `fresh` run out of a stale file
        path.unlink()
    path.write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / variant / "selection_rows.npz", crossfit=cf, reference=m,
                        **{cname(*c): rows[key(c)] for c in cands})

    print(f"\n{variant} vs {ref} (CV {m.mean():.4f}, rep0 {m[r0].mean():.4f}, rep1 {m[r1].mean():.4f})")
    print(f"{'candidate':<20}{'CV':>8}{'rep0':>8}{'rep1':>8}   vs reference (all rows)")
    for t in res["table"]:
        print(f"{t['name']:<20}{t['cv']:>8.4f}{t['rep0']:>8.4f}{t['rep1']:>8.4f}   {fmt(t['vs_ref'])}")
    print(f"c0 (repeat 0): {cname(*c0)};  K1 repeat 1: {fmt(k1)}")
    print(f"cross-fit picks: {picks};  cross-fitted CV {cf.mean():.4f} (rep0 {cf[r0].mean():.4f}, "
          f"rep1 {cf[r1].mean():.4f})")
    print(f"K2: {fmt(k2)};  K3: rep0 {fmt(k3['rep0'])}, rep1 {fmt(k3['rep1'])}")
    print_gains(res["gains"])
    if "line_diagnostic" in res:
        print_line_diagnostic(res["line_diagnostic"])
    if "ncells_weights" in res:
        print_ncells_weights(res["ncells_weights"])
    if res["svd"]:
        print(f"SVD (seed 8245 fits): explained variance {res['svd']['explained_variance']}, scale {res['svd']['scale']}")
    if res["zscore_scale"]:
        print(f"z-score scale (seed 8245 fits): {res['zscore_scale']}")
    print("criteria: " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in criteria.items()))
    print(f"final selection: {cname(*final)}" + ("  STOP RULE TRIGGERED" if stop else ""))
    for f in flags:
        print(f"FLAG: {f}")
    bd = res["blend_diagnostic"]
    print(f"blend diagnostic (3 seeds, cross-fitted): {bd['cv']:.4f} vs M* blend {bd['cv_ref']:.4f}: "
          f"{fmt(bd['diff'])}, w {bd['w']:.2f}")
    return res


def donor_ncells_sum(folds):
    """Sum of the donors' n_cells of each OOF row: every train entry of the gene in another line (a fold hides
    one entry per gene, so these are exactly the row's donors in its pool)."""
    meta = cv.load_data().train.meta
    tot = meta.groupby("target_gene")["n_cells"].sum()
    own = meta["n_cells"].to_numpy(dtype=np.float64)[folds["row"].to_numpy()]
    return tot.reindex(folds["target_gene"].to_numpy()).to_numpy(dtype=np.float64) - own


def gains(variant, diff, folds, genes):
    """Paired gain vs M* (gene bootstrap) by target line, by scored donors and, for 2a*, by quintile of the
    row's total donor n_cells. Diagnostics only."""
    line, nd = folds["line"].to_numpy(), folds["n_scored_donors"].to_numpy()
    out = {"line": {l: boot(diff[line == l], genes[line == l]) for l in cv.SCORED_LINES},
           "donors": {str(d): boot(diff[nd == d], genes[nd == d]) for d in (1, 2, 3)}}
    if variant.startswith("2a"):
        sn = donor_ncells_sum(folds)
        q = pd.qcut(sn, 5, labels=False)
        out["donor_ncells_quintile"] = {f"Q{i + 1}": {**boot(diff[q == i], genes[q == i]),
                                                      "range": [float(sn[q == i].min()), float(sn[q == i].max())]}
                                        for i in range(5)}
    return out


def print_gains(g):
    print("gain vs M* by line: " + ", ".join(f"{k} {v['diff']:+.4f} ± {v['se']:.4f}" for k, v in g["line"].items()))
    print("gain vs M* by scored donors: " + ", ".join(f"{k}: {v['diff']:+.4f} ± {v['se']:.4f}"
                                                      for k, v in g["donors"].items()))
    if "donor_ncells_quintile" in g:
        print("gain vs M* by quintile of the donors' total n_cells: " + ", ".join(
            f"{k} [{v['range'][0]:.0f}-{v['range'][1]:.0f}] {v['diff']:+.4f} ± {v['se']:.4f}"
            for k, v in g["donor_ncells_quintile"].items()))


def ncells_weight_diagnostic(c, folds):
    """Mean normalised donor weight n/(n+c) per (target, donor line) over the OOF rows that have all 5 donor
    lines, next to the measured affinities (line_diagnostic); plus the mean raw n/(n+c) per donor line."""
    meta = cv.load_data().train.meta
    n_of = dict(zip(zip(meta["line"], meta["target_gene"]), meta["n_cells"].astype(float)))
    acc = {t: {d: [] for d in LINES if d != t} for t in cv.SCORED_LINES}
    n_rows = {t: 0 for t in cv.SCORED_LINES}
    for line, gene in zip(folds["line"], folds["target_gene"]):
        donors = [d for d in LINES if d != line and (d, gene) in n_of]
        if len(donors) < len(LINES) - 1:
            continue
        w = np.array([n_of[d, gene] / (n_of[d, gene] + c) for d in donors])
        for d, x in zip(donors, w / w.sum()):
            acc[line][d].append(x)
        n_rows[line] += 1
    table = {t: {d: float(np.mean(v)) for d, v in row.items()} for t, row in acc.items()}
    raw = {l: float(np.mean(meta["n_cells"][meta["line"] == l] / (meta["n_cells"][meta["line"] == l] + c)))
           for l in LINES}
    return {"c": c, "rows_with_all_donors": n_rows, "mean_raw_weight_by_line": raw,
            "line_diagnostic": line_diagnostic(table)}


def print_ncells_weights(nw):
    print(f"\nn_cells weights (c = {nw['c']:g}): mean n/(n+c) by line: "
          + ", ".join(f"{l} {v:.2f}" for l, v in nw["mean_raw_weight_by_line"].items()))
    print(f"rows with all 5 donor lines: {nw['rows_with_all_donors']}")
    print_line_diagnostic(nw["line_diagnostic"], what="mean normalised n_cells weight")


def mean_pooling_table(variant, setting_tag):
    tabs = []
    for s in SEEDS:
        info = json.loads((run_dir(variant, setting_tag, s) / "info.json").read_text())
        tabs += [fit["pooling_table"] for fit in info["fits"].values()]
    return {t: {dl: float(np.mean([tb[t][dl] for tb in tabs])) for dl in tabs[0][t]} for t in tabs[0]}


def line_diagnostic(table):
    """Weights (every donor available) next to the measured same-gene affinity (mean row Pearson over the
    scored genes, all train entries; descriptive only) and each donor line's mean profile norm, with the
    effective share w * norm / sum(w * norm). `table`: {target line: {donor line: weight}}."""
    tr = cv.load_data().train
    lines = tr.meta["line"].to_numpy()
    genes = tr.meta["target_gene"].to_numpy()
    Y = tr.Y
    Z = np.nan_to_num(Y, nan=0.0)
    norm = {l: float(np.linalg.norm(Z[lines == l], axis=1).mean()) for l in LINES}
    row = {(l, g): i for i, (l, g) in enumerate(zip(lines, genes))}
    out = {}
    for t in table:
        out[t] = {}
        share = {d: table[t][d] * norm[d] for d in table[t]}
        tot = sum(share.values())
        for d in table[t]:
            pairs = [(row[t, g], row[d, g]) for g in set(genes[lines == t]) if (d, g) in row]
            a, b = zip(*pairs)
            aff = float(cv.row_pearson(Y[list(a)], np.where(np.isnan(Y[list(a)]), np.nan, Y[list(b)])).mean())
            out[t][d] = {"weight": table[t][d], "affinity": aff, "norm": norm[d], "share": share[d] / tot,
                         "n_genes": len(pairs)}
    return out


def print_line_diagnostic(diag, what="learned pooling weight"):
    print(f"\n{what} / effective share (w x norm) / measured affinity, every donor available:")
    for t, row in diag.items():
        print(f"  {t:<8}" + "  ".join(f"{d} {v['weight']:.3f}/{v['share']:.3f}/{v['affinity']:.3f}"
                                     for d, v in sorted(row.items(), key=lambda x: -x[1]["weight"])))
    norms = {d: v["norm"] for row in diag.values() for d, v in row.items()}
    print("  mean profile norm: " + ", ".join(f"{d} {norms[d]:.2f}" for d in LINES if d in norms))


def svd_summary(variant, setting_tag):
    if not VARIANTS[variant].get("extra_svd"):
        return None
    info = json.loads((run_dir(variant, setting_tag, SEEDS[0]) / "info.json").read_text())
    ev = [fit["svd"]["explained_variance"] for fit in info["fits"].values()]
    sc = [fit["svd"]["scale"] for fit in info["fits"].values()]
    return {"explained_variance": [min(ev), max(ev)], "scale": [min(sc), max(sc)]}


def zscore_summary(variant, setting_tag):
    if VARIANTS[variant].get("donor_norm") != "zscore":
        return None
    info = json.loads((run_dir(variant, setting_tag, SEEDS[0]) / "info.json").read_text())
    sc = [fit["features"]["zscore_scale"] for fit in info["fits"].values()]
    return [min(sc), max(sc)]


def blend_diagnostic(name, ref=INCUMBENT):
    from src.blend import analyse
    _, folds, _, genes, _, _ = context()
    new, old = analyse(name, verbose=False), analyse(ref, verbose=False)
    return {"cv": float(new["cf_rows"].mean()), "cv_ref": float(old["cf_rows"].mean()), "w": new["w_final"],
            "diff": boot(new["cf_rows"] - old["cf_rows"], genes)}


# ---------------------------------------------------------------------------- fresh seeds, refit

def fresh(variant):
    """K4 on fresh seeds (only if K1-K3 passed), the dropout-0.1 attribution runs if the chosen recipe uses
    dropout 0.1, and the val/test refit of a kept variant. K4: 1a-1b seeds 3-5, mean diff > 0; 2a0/2a/2a_z
    (amended before any run) seeds 3-9, diff > 0 overall and on each repeat."""
    path = OUT / variant / "selection.json"
    sel = json.loads(path.read_text())
    st = setting_of(variant, sel["final_recipe"])
    window = tuple(sel["final_recipe"]["window"])
    k = WINDOWS.index(window)
    comp, folds, Y, genes, r0, r1 = context()

    if st.dropout == 0.1:   # attribution guard: the A3 MLP itself at dropout 0.1, same seeds and window
        d = st.dropout
        for s in SEEDS:
            out = OUT / "a3_attribution" / tag(d) / f"seed_{s}"
            if not (out / "info.json").exists():
                run_grid(variant, st, s, kind="a3")
        a3 = cv.row_pearson(seed_average([OUT / "a3_attribution" / tag(d) / f"seed_{s}" for s in SEEDS], k), Y)
        mine = np.load(OUT / variant / "selection_rows.npz")[cname(st, k)]
        inc = cv.row_pearson(np.load(cv.PREDS_DIR / INCUMBENT / "oof.npy"), Y)
        sel["attribution"] = {"a3_same_recipe_cv": float(a3.mean()), "change_at_fixed_dropout": boot(mine - a3, genes),
                              "a3_d010_vs_incumbent": boot(a3 - inc, genes)}
        print(f"attribution: A3 at {cname(st, k)} CV {a3.mean():.4f}; the change at fixed dropout "
              f"{fmt(sel['attribution']['change_at_fixed_dropout'])}; A3 d0.1 - incumbent "
              f"{fmt(sel['attribution']['a3_d010_vs_incumbent'])}")

    if not sel["pass_K1_K3"]:
        sel["kept"] = False
        path.write_text(json.dumps(sel, indent=1))
        print(f"{variant}: K1-K3 not all met -> not kept (no fresh seeds, no refit)")
        return sel

    seeds = fresh_seeds(variant)
    for s in seeds:
        if not (run_dir(variant, st.tag, s) / "info.json").exists():
            run_grid(variant, st, s)
    mine = cv.row_pearson(seed_average([run_dir(variant, st.tag, s) for s in seeds], k), Y)
    ref_rows = reference_fresh_rows(variant, Y)
    diff = mine - ref_rows
    k4 = boot(diff, genes)
    k4_rep = {"rep0": boot(diff[r0], genes[r0]), "rep1": boot(diff[r1], genes[r1])}
    strict = variant.startswith("2a")
    kept = k4["diff"] > 0 and (not strict or (k4_rep["rep0"]["diff"] > 0 and k4_rep["rep1"]["diff"] > 0))
    sel["K4_fresh"] = {**k4, **k4_rep, "seeds": list(seeds), "cv": float(mine.mean()), "cv_ref": float(ref_rows.mean()),
                       "cv_rep": [float(mine[r0].mean()), float(mine[r1].mean())],
                       "cv_ref_rep": [float(ref_rows[r0].mean()), float(ref_rows[r1].mean())],
                       "rule": "diff > 0 overall and on each repeat" if strict else "diff > 0",
                       "gains": gains(variant, diff, folds, genes)}
    sel["kept"] = bool(kept)
    print(f"K4 fresh seeds {seeds}: {variant} CV {mine.mean():.4f} vs M* seeds CV {ref_rows.mean():.4f}: "
          f"{fmt(k4)}; rep0 {fmt(k4_rep['rep0'])}, rep1 {fmt(k4_rep['rep1'])} -> "
          f"{'KEPT' if sel['kept'] else 'NOT KEPT'}")
    print_gains(sel["K4_fresh"]["gains"])
    path.write_text(json.dumps(sel, indent=1))
    if sel["kept"]:
        sel.update(refit(variant, st, window))
        path.write_text(json.dumps(sel, indent=1))
    return sel


def refit(variant, st, window):
    """CV + val + test of the chosen recipe for seeds 8245/1/2, then their average; CV must match the grid."""
    comp, folds, Y, _, _, _ = context()
    root = f"mlp_pool_{variant}_{st.tag}_w{window[0]}to{window[1]}"
    names, check = [], {}
    for s in SEEDS:
        name = f"{root}/seed_{s}"
        cv.run_model(name, lambda s=s: PoolRecipe(s, st.dropout, window, variant, st.extra),
                     model_config(variant, st.dropout, window, s, st.extra), log=False)
        P = zrow(np.load(cv.PREDS_DIR / name / "oof.npy"))
        G = np.load(run_dir(variant, st.tag, s) / "windows.npy")[WINDOWS.index(window)].astype(np.float32)
        check[str(s)] = {"cv": cv.mean_pearson(P, Y), "cv_grid": cv.mean_pearson(G, Y),
                         "max_abs_diff": float(np.max(np.abs(P - G)))}
        print(f"{name}: CV {check[str(s)]['cv']:.5f} vs grid {check[str(s)]['cv_grid']:.5f}")
        names.append(name)
    avg = f"{root}_avg3"
    average_seeds(names, avg, {**model_config(variant, st.dropout, window, list(SEEDS), st.extra),
                               "ensemble": "mean of row-standardised predictions"})
    return {"avg3_name": avg, "refit_check": check, "avg3_scores": cv.score(avg, verbose=False)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("check-2a")
    for c in ("grid-all", "select", "fresh"):
        sub.add_parser(c).add_argument("--variant", choices=list(VARIANTS), required=True)
    g = sub.add_parser("grid")
    g.add_argument("--variant", choices=list(VARIANTS), required=True)
    g.add_argument("--setting", required=True, help="setting tag, e.g. d020 or d020_c100")
    g.add_argument("--seed", type=int, required=True)
    a = p.parse_args(argv)
    if a.command == "check":
        check()
    elif a.command == "check-2a":
        check_2a()
    elif a.command == "grid":
        st = {s.tag: s for s in settings(a.variant)}[a.setting]
        run_grid(a.variant, st, a.seed)
    elif a.command == "grid-all":
        grid_all(a.variant)
    elif a.command == "select":
        select(a.variant)
    elif a.command == "fresh":
        fresh(a.variant)


if __name__ == "__main__":
    main()
