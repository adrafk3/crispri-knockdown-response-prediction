"""Assignment 3 MLP (Q2-3), ported unchanged apart from the plumbing.

Inputs: the source profile (mean response of the same knockdown in the other lines of the pool, over the 500
scored genes, NaN -> 0) and a one-hot code of the target line (6 lines). Network 2x512, ReLU, dropout 0.2,
corrected per-entry Pearson loss, AdamW lr 1e-3 / weight decay 1e-4, batch 64, 40 epochs, seed 8245. Trained on
every pool entry with at least one source (extra lines included), as in docs/assignment/q1_2.py.

The functions below are copied word for word from docs/assignment/q1_1.py and utils.py, so that the port does
not import from docs/. Plumbing: fit(pool) builds the sources and targets from the pool only, predict(queries)
builds the query sources from the pool. No early stopping: the model is always the one after epoch 40 (the
assignment's best epoch was picked on val labels).

    python -m src.models.a3_mlp     # reproduction check, official run (seed 8245), seed-noise runs (1, 2)
"""

import copy
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src import cv

NAME = "a3_mlp"
SEED = 8245
LINES = ["K562", "RPE1", "Jurkat", "HepG2", "HCT116", "HEK293T"]
HIDDEN = 512
DROPOUT = 0.2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
EPOCHS = 40
NOISE_SEEDS = (1, 2)
NOISE_FLAG = 0.003
ASSIGNMENT_BEST, ASSIGNMENT_LAST = 0.6089, 0.6051

CONFIG = {"hidden": HIDDEN, "layers": 2, "dropout": DROPOUT, "loss": "pearson (corrected, per entry)",
          "optimizer": "AdamW", "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE,
          "epochs": EPOCHS, "seed": SEED, "inputs": "source profile (500 scored genes) + line one-hot",
          "train_rows": "pool entries with >=1 source, extra lines included", "device": "cpu"}


# ------------------------------------------------------------- copied from docs/assignment/q1_1.py

class ProfileMLP(nn.Module):
    """Multilayer perceptron mapping network inputs to a predicted response profile."""

    def __init__(self, n_in, n_hidden, n_out, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


def pearson_loss(pred, target, eps=1e-8):
    """1 minus the mean per-entry Pearson correlation (corrected version: reduces along dim=1)."""
    mask = ~torch.isnan(target)
    m = mask.to(pred.dtype)
    y = torch.where(mask, target, torch.zeros_like(target))
    n = m.sum(dim=1, keepdim=True).clamp(min=1)
    p_c = (pred - (pred * m).sum(dim=1, keepdim=True) / n) * m
    y_c = (y - (y * m).sum(dim=1, keepdim=True) / n) * m
    r = (p_c * y_c).sum(dim=1) / torch.sqrt((p_c * p_c).sum(dim=1) * (y_c * y_c).sum(dim=1) + eps)
    return 1.0 - r.mean()


def train_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total, count = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        batch_size = xb.shape[0]
        total += loss.item() * batch_size
        count += batch_size
    return float(total / max(count, 1))


def predict(model, X, batch_size=1024):
    model.eval()
    dtype = next(model.parameters()).dtype
    outputs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.as_tensor(np.asarray(X[start:start + batch_size]), dtype=dtype)
            outputs.append(model(xb).cpu().numpy())
    if not outputs:
        n_out = model.net[-1].out_features
        return np.zeros((0, n_out), dtype=np.float32)
    return np.concatenate(outputs, axis=0)


# ------------------------------------------------------------- copied from docs/assignment/utils.py

def source_profiles(query_lines, query_genes, pool_lines, pool_genes, pool_Y):
    """Average response of the same knockdown in the other cell lines (NaN row when none)."""
    query_lines = np.asarray(query_lines)
    query_genes = np.asarray(query_genes)
    pool_lines = np.asarray(pool_lines)
    pool_Y = np.asarray(pool_Y, dtype=np.float32)
    rows_of_gene = pd.Series(np.arange(len(pool_genes))).groupby(np.asarray(pool_genes)).apply(list)
    profiles = np.full((len(query_lines), pool_Y.shape[1]), np.nan, dtype=np.float32)
    n_sources = np.zeros(len(query_lines), dtype=int)
    for i, (line, gene) in enumerate(zip(query_lines, query_genes)):
        rows = [j for j in rows_of_gene.get(gene, []) if pool_lines[j] != line]
        n_sources[i] = len(rows)
        if rows:
            block = pool_Y[rows]
            counts = (~np.isnan(block)).sum(axis=0)
            sums = np.nansum(block, axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                profiles[i] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return profiles, n_sources


def build_nn_inputs(profiles, lines):
    profiles = np.nan_to_num(np.asarray(profiles, dtype=np.float32), nan=0.0)
    one_hot = (np.asarray(lines)[:, None] == np.array(LINES)[None, :]).astype(np.float32)
    return np.hstack([profiles, one_hot])


# ------------------------------------------------------------------------------------ model

class A3MLP:
    """`dropout` and `epochs` default to the A3 values. `save_epochs`: epochs after which a copy of the weights
    is kept (step 3a); predict_epochs() predicts from each copy. Copying uses no RNG, so training is unchanged."""

    def __init__(self, seed=SEED, monitor=None, dropout=DROPOUT, epochs=EPOCHS, save_epochs=()):
        self.seed = seed
        self.monitor = monitor   # optional callable(epoch, model) -> None, used by the reproduction check only
        self.dropout = dropout
        self.epochs = epochs
        self.save_epochs = sorted(set(int(e) for e in save_epochs))
        if self.save_epochs and not 1 <= self.save_epochs[0] <= self.save_epochs[-1] <= epochs:
            raise ValueError(f"save_epochs must lie in 1..{epochs}")

    def fit(self, pool):
        self.Y = np.asarray(pool.Y, dtype=np.float32)
        self.lines = pool.meta["line"].to_numpy()
        self.genes = pool.meta["target_gene"].to_numpy()
        profiles, n_sources = source_profiles(self.lines, self.genes, self.lines, self.genes, self.Y)
        X = build_nn_inputs(profiles, self.lines)
        keep = n_sources > 0
        X_tr, Y_tr = X[keep], self.Y[keep]
        torch.manual_seed(self.seed)
        self.model = ProfileMLP(X_tr.shape[1], HIDDEN, Y_tr.shape[1], self.dropout)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        g = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)),
                            batch_size=BATCH_SIZE, shuffle=True, generator=g)
        self.train_losses = []
        self.snapshots = {}
        for epoch in range(1, self.epochs + 1):
            self.train_losses.append(train_epoch(self.model, loader, optimizer, pearson_loss))
            if epoch in self.save_epochs:
                self.snapshots[epoch] = copy.deepcopy(self.model.state_dict())
            if self.monitor is not None:
                self.monitor(epoch, self)
        self.n_train = int(keep.sum())
        return self

    def _query_inputs(self, queries):
        profiles, n_sources = source_profiles(queries["line"], queries["target_gene"], self.lines, self.genes, self.Y)
        if (n_sources == 0).any():
            raise ValueError(f"{int((n_sources == 0).sum())} queries have no source")
        return build_nn_inputs(profiles, queries["line"].to_numpy())

    def predict(self, queries):
        return predict(self.model, self._query_inputs(queries))

    def predict_epochs(self, queries):
        """{epoch: (n, 500) float32} from each saved snapshot; the trained network itself is not touched."""
        X = self._query_inputs(queries)
        net = copy.deepcopy(self.model)
        out = {}
        for epoch, state in self.snapshots.items():
            net.load_state_dict(state)
            out[epoch] = predict(net, X)
        return out


# ---------------------------------------------------------------------------- checks and runs

def reproduction_check():
    """Fit on the provided train fold, scoring the val fold after every epoch (val labels used for this
    check only). Returns (best, best_epoch, last)."""
    comp = cv.load_data()
    train = comp.train
    pool = train.subset(np.flatnonzero(comp.fold == "train"))
    val_rows = np.flatnonzero(comp.fold == "val")
    queries = cv.queries_of(train.meta, val_rows)
    Y_val = train.Y[val_rows]
    curve = []

    def monitor(epoch, m):
        curve.append(cv.mean_pearson(m.predict(queries), Y_val))
        print(f"  [repro] epoch {epoch:2d}  train loss {m.train_losses[-1]:.4f}  val {curve[-1]:.4f}", flush=True)

    started = time.time()
    model = A3MLP(monitor=monitor).fit(pool)
    best = int(np.argmax(curve))
    print(f"reproduction: {model.n_train} training entries, {len(val_rows)} val entries, "
          f"{time.time() - started:.0f}s; best {curve[best]:.4f} (epoch {best + 1}), epoch 40 {curve[-1]:.4f}; "
          f"assignment best {ASSIGNMENT_BEST}, epoch 40 {ASSIGNMENT_LAST}")
    return curve[best], best + 1, curve[-1]


def main():
    best, best_epoch, last = reproduction_check()
    repro_ok = abs(best - ASSIGNMENT_BEST) < 5e-4 and abs(last - ASSIGNMENT_LAST) < 5e-4
    if not repro_ok:
        print("REPRODUCTION MISMATCH: stopping before the CV run")
        sys.exit(1)

    def check(scores, _):
        same = abs(scores["val"] - last) < 1e-6
        if not same:
            print(f"WARNING: run_model val {scores['val']:.6f} differs from the check's epoch 40 {last:.6f}")
        return (f"port check passed: val best {best:.4f} (epoch {best_epoch}) / epoch 40 {last:.4f} vs assignment "
                f"{ASSIGNMENT_BEST} / {ASSIGNMENT_LAST}; run_model val {scores['val']:.4f}"
                + ("" if same else " [differs from check]"))

    notes = ["port of docs/assignment/q1_1.py + q1_2.py (corrected Pearson loss), unchanged; fixed 40 epochs"]
    scores, _ = cv.run_model(NAME, A3MLP, CONFIG, log=False, check=None)
    notes.append(check(scores, None))
    c = cv.compare(NAME, "sub2_transfer_knn")["CV all"]
    notes.append(f"vs sub2_transfer_knn: {c['diff']:+.4f} ± {c['se']:.4f} (gene bootstrap)")

    # Seed noise: CV folds only, stored under preds/a3_mlp/seed_k (not separate models).
    per_seed = {SEED: (scores, c)}
    for s in NOISE_SEEDS:
        name = f"{NAME}/seed_{s}"
        sc, _ = cv.run_model(name, lambda s=s: A3MLP(seed=s), {**CONFIG, "seed": s},
                             fit_val=False, fit_test=False, log=False)
        per_seed[s] = (sc, cv.compare(name, "sub2_transfer_knn", verbose=False)["CV all"])
    cvs = np.array([sc["cv"] for sc, _ in per_seed.values()])
    spread, sd = float(cvs.max() - cvs.min()), float(cvs.std(ddof=1))
    print("\nSeed noise (CV folds; difference vs sub2_transfer_knn, gene bootstrap):")
    for s, (sc, cc) in per_seed.items():
        print(f"  seed {s:>4}: CV {sc['cv']:.4f} (rep0 {sc['cv_rep0']:.4f}, rep1 {sc['cv_rep1']:.4f})  "
              f"vs sub2 {cc['diff']:+.4f} ± {cc['se']:.4f}")
    flag = spread > NOISE_FLAG
    print(f"  range {spread:.4f}, SD {sd:.4f}" + ("  SEED NOISE > 0.003: average seeds before blending (idea 1.4)"
                                                   if flag else "  (below the 0.003 flag)"))
    notes.append("seed noise (CV only): " + "; ".join(
        f"seed {s} CV {sc['cv']:.4f} (rep0 {sc['cv_rep0']:.4f}, rep1 {sc['cv_rep1']:.4f}) vs sub2 "
        f"{cc['diff']:+.4f} ± {cc['se']:.4f}" for s, (sc, cc) in per_seed.items())
        + f"; range {spread:.4f}, SD {sd:.4f}" + (" [FLAG > 0.003]" if flag else ""))
    cv.log_experiment(NAME, CONFIG, scores, notes="; ".join(notes))
    (cv.PREDS_DIR / NAME / "seed_noise.json").write_text(json.dumps(
        {"cv": {str(s): sc["cv"] for s, (sc, _) in per_seed.items()}, "range": spread, "sd": sd, "flag": flag},
        indent=2))


AVG_NAME = "a3_mlp_avg3"


def average_seeds(names, out_name, config, parts=("oof", "val", "test")):
    """preds/<out_name>/: mean of the members' row-standardised predictions, for each part in `parts` that
    every member has (oof is required)."""
    from src.blend import zrow
    out_dir = cv.PREDS_DIR / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for part in parts:
        paths = [cv.PREDS_DIR / n / f"{part}.npy" for n in names]
        if not all(p.exists() for p in paths):
            if part == "oof":
                raise FileNotFoundError(f"{out_name}: a member has no oof.npy")
            continue
        P = np.mean([zrow(np.load(p)) for p in paths], axis=0).astype(np.float32)
        if not np.isfinite(P).all() or (np.ptp(P, axis=1) == 0).any():
            raise ValueError(f"{out_name} {part}: non-finite or constant rows")
        np.save(out_dir / f"{part}.npy", P)
        written.append(part)
    for part in set(parts) - set(written):   # don't leave a stale file from an earlier build
        (out_dir / f"{part}.npy").unlink(missing_ok=True)
    (out_dir / "config.json").write_text(json.dumps({
        "model": out_name, "config": config, "folds": cv.folds_hash(), "repeats": [0, 1],
        "val": "val" in written, "test": "test" in written, "members": list(names)}, indent=2))
    return written


def seed_average():
    """Contingency for the seed-noise flag (decided in advance): val/test fits for seeds 1 and 2, then
    a3_mlp_avg3 = mean of the three seeds' row-standardised predictions (oof, val, test)."""
    names = [NAME] + [f"{NAME}/seed_{s}" for s in NOISE_SEEDS]
    for s, name in zip(NOISE_SEEDS, names[1:]):
        before = np.load(cv.PREDS_DIR / name / "oof.npy")
        cv.run_model(name, lambda s=s: A3MLP(seed=s), {**CONFIG, "seed": s}, log=False)
        after = np.load(cv.PREDS_DIR / name / "oof.npy")
        same = np.array_equal(before, after)
        print(f"{name}: OOF {'identical to' if same else 'DIFFERS FROM'} the seed-noise run "
              f"(max |diff| {np.max(np.abs(before - after)):.1e})")
    config = {**CONFIG, "seed": [SEED, *NOISE_SEEDS], "ensemble": "mean of row-standardised predictions"}
    average_seeds(names, AVG_NAME, config)
    scores = cv.score(AVG_NAME)
    c_sub2 = cv.compare(AVG_NAME, "sub2_transfer_knn")
    c_single = cv.compare(AVG_NAME, NAME)
    singles = {n: cv.score(n, verbose=False)["cv"] for n in names}
    notes = (f"seed ensemble (idea 1.4) built because the seed-noise flag triggered (range "
             f"{max(singles.values()) - min(singles.values()):.4f} > {NOISE_FLAG}); members "
             + ", ".join(f"{n} CV {v:.4f}" for n, v in singles.items())
             + f"; vs sub2_transfer_knn: {c_sub2['CV all']['diff']:+.4f} ± {c_sub2['CV all']['se']:.4f}"
             + f"; vs a3_mlp (seed 8245): {c_single['CV all']['diff']:+.4f} ± {c_single['CV all']['se']:.4f}"
             + f" (val {c_single['val']['diff']:+.4f} ± {c_single['val']['se']:.4f})")
    cv.log_experiment(AVG_NAME, config, scores, notes=notes)


if __name__ == "__main__":
    if "--avg3" in sys.argv[1:]:
        seed_average()
    else:
        main()
