"""Step 3d (docs/strategy.md §6): the training recipe of the A3 MLP, one change at a time.

Change (1), learning-rate schedule + averaging (pre-registered in docs/report_notes.md):
    python -m src.models.mlp_recipe unit                          # LR schedule unit check
    python -m src.models.mlp_recipe grid --schedule TAG --seed S  # one run, CV only (TAG: const100/cos60/cos100)
    python -m src.models.mlp_recipe grid-all                      # 9 runs, const100 / seed 8245 first
    python -m src.models.mlp_recipe check                         # plumbing check (bit-identity with M*)
    python -m src.models.mlp_recipe select                        # 12 candidates, K1-K3
    python -m src.models.mlp_recipe fresh                         # K4 on seeds 3-9 (only if K1-K3 pass)

RecipeMLP = A3's network, inputs, loss, seeding and optimiser. The constant schedule runs A3's own
train_epoch (no scheduler object), so its first 60 epochs are M*'s. Cosine: lr = 1e-3 * (1 + cos(pi t / T)) / 2,
stepped per batch, t = 0 .. T - 1. Nothing here is logged in experiments.csv (PROTOCOL.md rule 4).

Step 3f (post-hoc two-recipe ensemble, docs/report_notes.md -> step 3f):
    python -m src.models.mlp_recipe 3f-member      # val + test of the 10 donor-dropout seeds, a3_mlp_3e_dd_avg10
    python -m src.models.mlp_recipe 3f-ensemble    # mlp_ens_3d_dd, reproduction, win criteria vs the incumbent
    python -m src.models.mlp_recipe 3f-control20   # diagnostic: M* seeds 10-19, M*_avg20 vs the ensemble
"""

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import cv
from src.blend import zrow
from src.models.a3_mlp import (BATCH_SIZE, CONFIG, DROPOUT, HIDDEN, LEARNING_RATE, SEED, WEIGHT_DECAY, ProfileMLP,
                               build_nn_inputs, pearson_loss, predict, source_profiles, train_epoch)
from src.models.mlp_pool import blend_diagnostic, boot, fmt, gains, print_gains

OUT = cv.PREDS_DIR / "mlp_recipe" / "1_schedule"
SEEDS = (SEED, 1, 2)
FRESH_SEEDS = tuple(range(3, 10))
M_STAR = "a3_mlp_d020_w10to60_avg3"
M_STAR_SEED = "a3_mlp_d020_w10to60/seed_{}"
M_STAR_FRESH = "a3_mlp_d020_w10to60_new7"
FIRST_SAVED = 16
CV_TOL = 1e-4

# schedule tag -> (epochs, schedule, candidates). Candidate = (name, kind, epochs): kind 'avg' = mean of the
# row-standardised snapshot predictions, 'swa' = prediction of the averaged weights, 'final' = last epoch.
RUNS = {
    "const100": (100, ("constant",), [("w51-60", "avg", (51, 60)), ("w61-70", "avg", (61, 70)),
                                      ("w71-80", "avg", (71, 80)), ("w81-90", "avg", (81, 90)),
                                      ("w91-100", "avg", (91, 100)), ("swa51-60", "swa", (51, 60))]),
    "cos60": (60, ("cosine", 60), [("final", "final", (60, 60)), ("avg51-60", "avg", (51, 60)),
                                   ("swa51-60", "swa", (51, 60))]),
    "cos100": (100, ("cosine", 100), [("final", "final", (100, 100)), ("avg91-100", "avg", (91, 100)),
                                      ("swa91-100", "swa", (91, 100))]),
}
# the 12 candidates in tie-break order (M* first)
CANDIDATES = [(t, c[0]) for t in ("const100", "cos60", "cos100") for c in RUNS[t][2]]
M_STAR_CAND = ("const100", "w51-60")


def cname(c):
    return f"{c[0]} {c[1]}"


# ------------------------------------------------------------------------------------------ model

def cosine_factor(t, total):
    return 0.5 * (1.0 + math.cos(math.pi * t / total))


def weighted_pearson_loss(pred, target, w, eps=1e-8):
    """A3's corrected Pearson loss with per-row weights: 1 - mean(w * r). Weights have mean 1 per line."""
    mask = ~torch.isnan(target)
    m = mask.to(pred.dtype)
    y = torch.where(mask, target, torch.zeros_like(target))
    n = m.sum(dim=1, keepdim=True).clamp(min=1)
    p_c = (pred - (pred * m).sum(dim=1, keepdim=True) / n) * m
    y_c = (y - (y * m).sum(dim=1, keepdim=True) / n) * m
    r = (p_c * y_c).sum(dim=1) / torch.sqrt((p_c * p_c).sum(dim=1) * (y_c * y_c).sum(dim=1) + eps)
    return 1.0 - (w * r).mean()


N_GENES = 500
MAX_DONORS = 5


class RecipeMLP:
    """A3 MLP with step-3d options (all off by default = A3 / M*):
    schedule ('constant',) or ('cosine', T); hidden, weight_decay; input_std (per-gene z-score of the source
    profile over the pool's training rows, then one pool scalar restoring the raw mean row norm); target_c
    (Pearson-loss weights n/(n+c) from each training entry's own n_cells, mean 1 within each line); donor_p
    (each epoch, drop each donor of a training row independently with prob p, keeping >= 1; its own RNG).
    Snapshots after each epoch in save_epochs; predict_epochs() and predict_swa() use them."""

    def __init__(self, seed=SEED, epochs=60, schedule=("constant",), save_epochs=(), dropout=DROPOUT,
                 hidden=HIDDEN, weight_decay=WEIGHT_DECAY, input_std=False, target_c=None, donor_p=0.0):
        self.seed, self.epochs, self.schedule, self.dropout = seed, epochs, tuple(schedule), dropout
        self.hidden, self.weight_decay, self.input_std = hidden, weight_decay, input_std
        self.target_c, self.donor_p = target_c, donor_p
        self.save_epochs = sorted(set(int(e) for e in save_epochs))
        if self.save_epochs and not 1 <= self.save_epochs[0] <= self.save_epochs[-1] <= epochs:
            raise ValueError(f"save_epochs must lie in 1..{epochs}")
        if self.schedule[0] == "cosine" and self.schedule[1] != epochs:
            raise ValueError("cosine decays to 0 at the last epoch trained")

    # ---- inputs
    def _std(self, P):
        mu, sd, scale = self.std
        return ((P - mu) / sd * scale).astype(np.float32)

    def prepare(self, pool):
        self.Y = np.asarray(pool.Y, dtype=np.float32)
        self.lines = pool.meta["line"].to_numpy()
        self.genes = pool.meta["target_gene"].to_numpy()
        profiles, n_sources = source_profiles(self.lines, self.genes, self.lines, self.genes, self.Y)
        X = build_nn_inputs(profiles, self.lines)
        keep = n_sources > 0
        self.keep = keep
        self.X_tr, self.Y_tr = X[keep], self.Y[keep]
        self.std = None
        if self.input_std:
            P = self.X_tr[:, :N_GENES].astype(np.float64)
            mu, sd = P.mean(axis=0), P.std(axis=0)
            sd[sd == 0] = 1.0
            Z = (P - mu) / sd
            scale = np.linalg.norm(P, axis=1).mean() / np.linalg.norm(Z, axis=1).mean()
            self.std = (mu, sd, scale)
            self.X_tr = self.X_tr.copy()
            self.X_tr[:, :N_GENES] = self._std(P)
        self.W_tr = np.ones(int(keep.sum()), dtype=np.float32)
        if self.target_c is not None:
            n = pool.meta["n_cells"].to_numpy()[keep].astype(np.float64)
            w = n / (n + self.target_c)
            tl = self.lines[keep]
            for line in np.unique(tl):
                w[tl == line] /= w[tl == line].mean()
            self.W_tr = w.astype(np.float32)
        if self.donor_p > 0:
            rows_tr = np.flatnonzero(keep)
            by_gene = {}
            for j, gene in enumerate(self.genes):
                by_gene.setdefault(gene, []).append(j)
            D = np.full((len(rows_tr), MAX_DONORS), -1, dtype=np.int64)
            for i, j in enumerate(rows_tr):
                d = [k for k in by_gene[self.genes[j]] if self.lines[k] != self.lines[j]]
                D[i, :len(d)] = d
            self.donor_idx = torch.from_numpy(D)
            self.Ypool = torch.from_numpy(self.Y)
            self.onehot_tr = torch.from_numpy(np.ascontiguousarray(self.X_tr[:, N_GENES:]))
            self.gd = torch.Generator().manual_seed(self.seed + 7919)
            self.dd_counts = [0, 0]   # donors kept, donors available (over all batches)
        return self

    def donor_dropout_inputs(self, ib, p):
        di = self.donor_idx[ib]
        avail = di >= 0
        kept = avail & (torch.rand(di.shape, generator=self.gd) >= p)
        none = ~kept.any(dim=1)
        if none.any():   # keep one available donor, chosen at random
            r = torch.rand(di.shape, generator=self.gd)
            r[~avail] = -1.0
            kept[none] = torch.nn.functional.one_hot(r[none].argmax(dim=1), MAX_DONORS).bool()
        self.dd_counts[0] += int(kept.sum())
        self.dd_counts[1] += int(avail.sum())
        block = self.Ypool[di.clamp(min=0)]
        m = kept[..., None] & ~torch.isnan(block)
        s = torch.where(m, block, torch.zeros_like(block)).sum(dim=1)
        c = m.sum(dim=1)
        prof = torch.where(c > 0, s / c.clamp(min=1), torch.zeros_like(s))
        if self.std is not None:
            mu, sd, scale = self.std
            prof = ((prof.double() - torch.from_numpy(mu)) / torch.from_numpy(sd) * scale).float()
        return torch.cat([prof, self.onehot_tr[ib]], dim=1)

    # ---- training
    def fit(self, pool):
        self.prepare(pool)
        X_tr, Y_tr = self.X_tr, self.Y_tr
        torch.manual_seed(self.seed)
        self.model = ProfileMLP(X_tr.shape[1], self.hidden, Y_tr.shape[1], self.dropout)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE, weight_decay=self.weight_decay)
        g = torch.Generator().manual_seed(self.seed)
        plain = self.schedule[0] == "constant" and self.target_c is None and self.donor_p == 0
        tensors = [torch.from_numpy(X_tr), torch.from_numpy(Y_tr)]
        if not plain:
            tensors += [torch.from_numpy(self.W_tr), torch.arange(len(X_tr))]
        loader = DataLoader(TensorDataset(*tensors), batch_size=BATCH_SIZE, shuffle=True, generator=g)
        scheduler, self.lr_log = None, {}
        if self.schedule[0] == "cosine":
            total = self.schedule[1] * len(loader)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: cosine_factor(t, total))
            self.lr_log = {"steps": total, "check_at": [0, total // 2, total - 1], "lr": []}
        self.train_losses, self.snapshots, step = [], {}, 0
        for epoch in range(1, self.epochs + 1):
            if plain:
                self.train_losses.append(train_epoch(self.model, loader, optimizer, pearson_loss))
            else:   # A3's train_epoch body + the options
                self.model.train()
                tot, cnt = 0.0, 0
                for xb, yb, wb, ib in loader:
                    if scheduler is not None and step in self.lr_log["check_at"]:
                        self.lr_log["lr"].append(optimizer.param_groups[0]["lr"])
                    if self.donor_p > 0:
                        xb = self.donor_dropout_inputs(ib, self.donor_p)
                    optimizer.zero_grad()
                    out = self.model(xb)
                    loss = pearson_loss(out, yb) if self.target_c is None else weighted_pearson_loss(out, yb, wb)
                    loss.backward()
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    step += 1
                    tot += loss.item() * xb.shape[0]
                    cnt += xb.shape[0]
                self.train_losses.append(float(tot / max(cnt, 1)))
            if epoch in self.save_epochs:
                self.snapshots[epoch] = copy.deepcopy(self.model.state_dict())
        self.n_train = int(self.keep.sum())
        return self

    def _query_inputs(self, queries):
        profiles, n_sources = source_profiles(queries["line"], queries["target_gene"], self.lines, self.genes, self.Y)
        if (n_sources == 0).any():
            raise ValueError(f"{int((n_sources == 0).sum())} queries have no source")
        X = build_nn_inputs(profiles, queries["line"].to_numpy())
        if self.std is not None:
            X = X.copy()
            X[:, :N_GENES] = self._std(X[:, :N_GENES].astype(np.float64))
        return X

    def predict(self, queries):
        return predict(self.model, self._query_inputs(queries))

    def predict_epochs(self, queries):
        X = self._query_inputs(queries)
        net, out = copy.deepcopy(self.model), {}
        for epoch, state in self.snapshots.items():
            net.load_state_dict(state)
            out[epoch] = predict(net, X)
        return out

    def predict_swa(self, queries, epochs):
        """Prediction of the plain average of the snapshot weights at `epochs` (no BatchNorm: no BN update)."""
        states = [self.snapshots[e] for e in epochs]
        avg = {k: torch.stack([s[k] for s in states]).mean(dim=0) for k in states[0]}
        net = copy.deepcopy(self.model)
        net.load_state_dict(avg)
        return predict(net, self._query_inputs(queries))


def candidate_prediction(model, per, queries, kind, window):
    a, b = window
    if kind == "avg":   # exactly as a3_mlp_reg.A3MLPRecipe.predict
        return np.mean([zrow(per[e]) for e in range(a, b + 1)], axis=0).astype(np.float32)
    if kind == "final":
        return zrow(per[b]).astype(np.float32)
    return zrow(model.predict_swa(queries, range(a, b + 1))).astype(np.float32)


# ------------------------------------------------------------------------------------------- unit

def unit():
    """The LR schedule on a toy problem: 1e-3 at step 0, ~5e-4 at mid-training, ~0 at the last step."""
    total = 7
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: cosine_factor(t, total))
    lrs = []
    for _ in range(total):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    ok = (lrs[0] == LEARNING_RATE and abs(lrs[total // 2] - LEARNING_RATE * cosine_factor(total // 2, total)) < 1e-12
          and lrs[-1] < 0.06 * LEARNING_RATE and all(x > y for x, y in zip(lrs, lrs[1:])))
    print(f"unit: lr per step {['%.2e' % x for x in lrs]} -> {'OK' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit("LR schedule unit check failed")
    return lrs


# ------------------------------------------------------------------------------------------- grid

def run_dir(tag, s):
    return OUT / "grid" / tag / f"seed_{s}"


def lr_ok(log):
    lr = log.get("lr", [])
    return (len(lr) == 3 and lr[0] == LEARNING_RATE and abs(lr[1] - 0.5 * LEARNING_RATE) < 1e-5
            and lr[2] < 1e-8)


def run_grid(tag, s):
    epochs, schedule, cands = RUNS[tag]
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    train = comp.train
    Y = train.Y[folds["row"].to_numpy()]
    out = run_dir(tag, s)
    out.mkdir(parents=True, exist_ok=True)
    saved = tuple(range(FIRST_SAVED, epochs + 1))
    started = time.time()
    print(f"grid {tag} ({schedule}), seed {s}, {epochs} epochs", flush=True)
    C = np.zeros((len(cands), len(folds), len(train.scored_genes)), dtype=np.float32)
    curve = np.zeros((len(saved), len(folds)), dtype=np.float32)
    info = {"tag": tag, "epochs": epochs, "schedule": list(schedule), "seed": s, "candidates": [c[0] for c in cands],
            "saved_epochs": [saved[0], saved[-1]], "folds": cv.folds_hash(), "fits": {}}
    for (r, f), part in folds.groupby(["repeat", "fold"], sort=True):
        hidden = part["row"].to_numpy()
        qmeta = train.meta.iloc[hidden]
        P, _, model = cv._fit_predict(lambda: RecipeMLP(s, epochs, schedule, saved), train,
                                      np.setdiff1d(np.arange(len(train)), hidden), qmeta, f"rep {r} fold {f}")
        queries = cv.queries_of(qmeta)
        per = model.predict_epochs(queries)
        if not np.array_equal(per[epochs], P):
            raise RuntimeError("the last snapshot differs from the trained network")
        idx = part.index.to_numpy()
        for k, e in enumerate(saved):
            if not np.isfinite(per[e]).all() or (np.ptp(per[e], axis=1) == 0).any():
                raise ValueError(f"rep {r} fold {f} epoch {e}: non-finite or constant rows")
            curve[k, idx] = cv.row_pearson(per[e], Y[idx])
        for j, (_, kind, window) in enumerate(cands):
            C[j, idx] = candidate_prediction(model, per, queries, kind, window)
        if not np.isfinite(C[:, idx]).all():
            raise ValueError(f"rep {r} fold {f}: non-finite candidate")
        fit = {"train_losses": [round(x, 6) for x in model.train_losses]}
        if schedule[0] == "cosine":
            fit["lr_log"] = model.lr_log
            if not lr_ok(model.lr_log):
                raise SystemExit(f"LR check failed in fit rep {r} fold {f}: {model.lr_log}")
        info["fits"][f"rep{r}_fold{f}"] = fit
        del model, per
    np.save(out / "cands.npy", C)
    np.save(out / "curve.npy", curve)
    info["seconds"] = round(time.time() - started, 1)
    info["cv"] = {c[0]: cv.mean_pearson(C[j], Y) for j, c in enumerate(cands)}
    if tag == "const100":   # plumbing check (a): bit-identity with M*'s per-seed OOF
        ref_path = cv.PREDS_DIR / M_STAR_SEED.format(s) / "oof.npy"
        ref = np.load(ref_path)
        mine = C[[c[0] for c in cands].index(M_STAR_CAND[1])]
        info["bit_check"] = {"reference": str(ref_path.relative_to(cv.ROOT)),
                             "identical": bool(np.array_equal(mine, ref)),
                             "max_abs_diff": float(np.max(np.abs(mine - ref)))}
        print(f"bit check vs {info['bit_check']['reference']}: "
              f"{'IDENTICAL' if info['bit_check']['identical'] else 'DIFFERS'} "
              f"(max |diff| {info['bit_check']['max_abs_diff']:.1e})", flush=True)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(f"grid {tag} seed {s}: {info['seconds'] / 60:.1f} min; single-seed CV "
          + ", ".join(f"{k} {v:.4f}" for k, v in info["cv"].items()) + "\n", flush=True)
    if tag == "const100" and not info["bit_check"]["identical"]:
        raise SystemExit("PLUMBING CHECK FAILED: const100 w51-60 is not bit-identical to M*; stopping")


def grid_all(seeds=SEEDS, tags=tuple(RUNS)):
    order = [("const100", seeds[0])] + [(t, s) for t in tags for s in seeds if (t, s) != ("const100", seeds[0])]
    for t, s in order:
        if (run_dir(t, s) / "info.json").exists():
            print(f"grid {t} seed {s}: exists, skipped")
            continue
        run_grid(t, s)


# ------------------------------------------------------------------------------------------ check

def check():
    unit()
    bits = {s: json.loads((run_dir("const100", s) / "info.json").read_text())["bit_check"]["identical"]
            for s in SEEDS}
    comp, folds, Y, *_ = context()
    k = [c[0] for c in RUNS["const100"][2]].index(M_STAR_CAND[1])
    rebuilt = cv.mean_pearson(np.mean([zrow(np.load(run_dir("const100", s) / "cands.npy", mmap_mode="r")[k])
                                       for s in SEEDS], axis=0), Y)
    ref = cv.score(M_STAR, verbose=False)["cv"]
    lr_fits = all(lr_ok(f["lr_log"]) for t in ("cos60", "cos100") for s in SEEDS
                  for f in json.loads((run_dir(t, s) / "info.json").read_text())["fits"].values())
    res = {"bit_identical": {str(s): v for s, v in bits.items()}, "cv_rebuilt": rebuilt, "cv_m_star": ref,
           "abs_diff": abs(rebuilt - ref), "lr_checks_all_cosine_fits": lr_fits,
           "passed": all(bits.values()) and abs(rebuilt - ref) <= CV_TOL and lr_fits}
    (OUT / "plumbing_check.json").write_text(json.dumps(res, indent=2))
    print(f"plumbing: bit-identical {bits}; 3-seed CV {rebuilt:.6f} vs M* {ref:.6f}; LR checks {lr_fits} -> "
          f"{'PASSED' if res['passed'] else 'FAILED'}")
    if not res["passed"]:
        raise SystemExit("PLUMBING CHECK FAILED")
    return res


# ----------------------------------------------------------------------------------------- select

def context():
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    Y = comp.train.Y[folds["row"].to_numpy()]
    rep = folds["repeat"].to_numpy()
    return comp, folds, Y, folds["target_gene"].to_numpy(), np.flatnonzero(rep == 0), np.flatnonzero(rep == 1)


def seed_avg(c, seeds):
    tag, name = c
    j = [x[0] for x in RUNS[tag][2]].index(name)
    return np.mean([zrow(np.load(run_dir(tag, s) / "cands.npy", mmap_mode="r")[j]) for s in seeds],
                   axis=0).astype(np.float32)   # mean of row-standardised seed predictions, as M*


def curves(Y, seeds=SEEDS):
    """Mean over seeds of the single-epoch, single-seed CV, per schedule (diagnostic)."""
    out = {}
    for tag, (epochs, _, _) in RUNS.items():
        cur = np.mean([np.load(run_dir(tag, s) / "curve.npy").mean(axis=1) for s in seeds], axis=0)
        out[tag] = {str(e): float(v) for e, v in zip(range(FIRST_SAVED, epochs + 1), cur)}
    return out


def save_avg(c, seeds, label):
    name = f"mlp_recipe/1_schedule/{label}_{c[0]}_{c[1]}"
    d = cv.PREDS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "oof.npy", seed_avg(c, seeds))
    epochs, schedule, cands = RUNS[c[0]]
    (d / "config.json").write_text(json.dumps({
        "model": name, "config": {**CONFIG, "epochs": epochs, "schedule": list(schedule), "candidate": c[1],
                                  "candidate_def": [x for x in cands if x[0] == c[1]][0], "seed": list(seeds)},
        "folds": cv.folds_hash(), "repeats": [0, 1], "val": False, "test": False,
        "ensemble": "mean of row-standardised predictions"}, indent=2))
    return name


def select():
    comp, folds, Y, genes, r0, r1 = context()
    m = cv.row_pearson(np.load(cv.PREDS_DIR / M_STAR / "oof.npy"), Y)
    rows = {c: cv.row_pearson(seed_avg(c, SEEDS), Y) for c in CANDIDATES}
    mrow = rows[M_STAR_CAND]
    pick = lambda idx: CANDIDATES[int(np.argmax([rows[c][idx].mean() for c in CANDIDATES]))]

    c0 = pick(r0)
    k1 = boot(rows[c0][r1] - m[r1], genes[r1])
    cf, picks = np.full(len(folds), np.nan), []
    for train_idx, test_idx in cv.gene_splits(folds):
        c = pick(train_idx)
        picks.append(cname(c))
        cf[test_idx] = rows[c][test_idx]
    k2 = boot(cf - m, genes)
    k3 = {"rep0": boot(cf[r0] - m[r0], genes[r0]), "rep1": boot(cf[r1] - m[r1], genes[r1])}
    final = pick(np.arange(len(folds)))
    criteria = {"K1 rep1 c0 - M* > 2 SE": k1["z"] > 2, "K2 cross-fitted - M* > 2 SE": k2["z"] > 2,
                "K3 cross-fitted - M* > 0 each repeat": k3["rep0"]["diff"] > 0 and k3["rep1"]["diff"] > 0}
    flags = []
    if final != c0:
        flags.append(f"selection on all rows ({cname(final)}) differs from c0 ({cname(c0)})")
    if final[0] == "const100" and final[1].endswith("100"):
        flags.append("the chosen window ends at epoch 100, the last epoch trained")
    redundancy = {}
    for tag, fin, avg in (("cos60", "final", "avg51-60"), ("cos100", "final", "avg91-100")):
        d = boot(rows[(tag, fin)] - rows[(tag, avg)], genes)
        redundancy[tag] = d
        if abs(d["diff"]) <= 3e-4:
            flags.append(f"{tag}: final weights within ±0.0003 of the last-10 average ({d['diff']:+.4f})")

    name = save_avg(final, SEEDS, "avg3")
    res = {"date": time.strftime("%Y-%m-%d"), "reference": M_STAR, "seeds": list(SEEDS),
           "reference_cv": {"cv": float(m.mean()), "rep0": float(m[r0].mean()), "rep1": float(m[r1].mean())},
           "m_star_candidate_max_row_diff": float(np.max(np.abs(mrow - m))),
           "table": [{"name": cname(c), "cv": float(rows[c].mean()), "rep0": float(rows[c][r0].mean()),
                      "rep1": float(rows[c][r1].mean()), "vs_m_star": boot(rows[c] - m, genes)} for c in CANDIDATES],
           "c0": cname(c0), "K1": k1, "crossfit_picks": picks,
           "crossfit_cv": {"cv": float(cf.mean()), "rep0": float(cf[r0].mean()), "rep1": float(cf[r1].mean())},
           "K2": k2, "K3": k3, "criteria": criteria, "pass_K1_K3": all(criteria.values()),
           "final": cname(final), "final_candidate": list(final), "flags": flags,
           "final_minus_avg_cosine": redundancy, "avg3_name": name,
           "swa_minus_avg_const_51_60": boot(rows[("const100", "swa51-60")] - mrow, genes),
           "gains": gains("3d1", rows[final] - m, folds, genes),
           "curves": curves(Y)}
    res["blend_diagnostic"] = blend_diagnostic(name, M_STAR) if final != M_STAR_CAND else None
    (OUT / "selection.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "selection_rows.npz", crossfit=cf, reference=m, **{cname(c): rows[c] for c in CANDIDATES})

    print(f"\nM* {M_STAR}: CV {m.mean():.4f} (rep0 {m[r0].mean():.4f}, rep1 {m[r1].mean():.4f}); "
          f"const w51-60 candidate max |row diff| {res['m_star_candidate_max_row_diff']:.1e}")
    print(f"{'candidate':<22}{'CV':>8}{'rep0':>8}{'rep1':>8}   vs M* (all rows)")
    for t in res["table"]:
        print(f"{t['name']:<22}{t['cv']:>8.4f}{t['rep0']:>8.4f}{t['rep1']:>8.4f}   {fmt(t['vs_m_star'])}")
    print(f"c0 (repeat 0): {cname(c0)};  K1 repeat 1: {fmt(k1)}")
    print(f"cross-fit picks: {picks};  cross-fitted CV {cf.mean():.4f} (rep0 {cf[r0].mean():.4f}, rep1 {cf[r1].mean():.4f})")
    print(f"K2: {fmt(k2)};  K3: rep0 {fmt(k3['rep0'])}, rep1 {fmt(k3['rep1'])}")
    print(f"SWA - prediction average (const 51-60): {fmt(res['swa_minus_avg_const_51_60'])}")
    print("cosine final - last-10 average: " + ", ".join(f"{k} {fmt(v)}" for k, v in redundancy.items()))
    print_gains(res["gains"])
    print("criteria: " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in criteria.items()))
    print(f"final selection: {cname(final)}")
    for f in flags:
        print(f"FLAG: {f}")
    if res["blend_diagnostic"]:
        bd = res["blend_diagnostic"]
        print(f"blend diagnostic (3 seeds, cross-fitted): {bd['cv']:.4f} vs M* blend {bd['cv_ref']:.4f}: "
              f"{fmt(bd['diff'])}, w {bd['w']:.2f}")
    return res


# ------------------------------------------------------------------------------------------ fresh

def fresh():
    """K4: the chosen candidate on seeds 3-9 vs M*'s seeds 3-9; > 0 overall and on each repeat."""
    path = OUT / "selection.json"
    sel = json.loads(path.read_text())
    if not sel["pass_K1_K3"]:
        sel["kept"] = False
        path.write_text(json.dumps(sel, indent=1))
        print("K1-K3 not all met -> not kept (no fresh seeds)")
        return sel
    final = tuple(sel["final_candidate"])
    if final == M_STAR_CAND:
        raise SystemExit("the selection is M* itself: nothing to test")
    for s in FRESH_SEEDS:
        if not (run_dir(final[0], s) / "info.json").exists():
            run_grid(final[0], s)
    comp, folds, Y, genes, r0, r1 = context()
    mine = cv.row_pearson(seed_avg(final, FRESH_SEEDS), Y)
    ref = cv.row_pearson(np.load(cv.PREDS_DIR / M_STAR_FRESH / "oof.npy"), Y)
    diff = mine - ref
    k4 = boot(diff, genes)
    k4r = {"rep0": boot(diff[r0], genes[r0]), "rep1": boot(diff[r1], genes[r1])}
    kept = k4["diff"] > 0 and k4r["rep0"]["diff"] > 0 and k4r["rep1"]["diff"] > 0
    sel["K4_fresh"] = {**k4, **k4r, "seeds": list(FRESH_SEEDS), "cv": float(mine.mean()), "cv_ref": float(ref.mean()),
                       "gains": gains("3d1", diff, folds, genes)}
    sel["kept"] = bool(kept)
    if kept:
        sel["new_m_star"] = sel["avg3_name"]
        sel["new_m_star_fresh"] = save_avg(final, FRESH_SEEDS, "new7")
    path.write_text(json.dumps(sel, indent=1))
    print(f"K4 seeds 3-9: {cname(final)} CV {mine.mean():.4f} vs {M_STAR_FRESH} {ref.mean():.4f}: {fmt(k4)}; "
          f"rep0 {fmt(k4r['rep0'])}, rep1 {fmt(k4r['rep1'])} -> {'KEPT' if kept else 'NOT KEPT'}")
    print_gains(sel["K4_fresh"]["gains"])
    return sel


# ----------------------------------------------------------------------- changes (2)-(5) of step 3d

ROOT3D = cv.PREDS_DIR / "mlp_recipe"
STATE = ROOT3D / "state.json"
WIN3 = ((51, 60), (41, 50), (31, 40))
CHANGES = {   # pre-registered in docs/report_notes.md; settings and windows in tie-break order (after M*)
    "2_std": {"settings": [("std", {"input_std": True})], "windows": WIN3},
    "3_wd": {"settings": [(f"h{h}_wd{wd:g}", {"hidden": h, "weight_decay": wd})
                          for h in (512, 1024) for wd in (1e-2, 1e-1, 3e-1)], "windows": "base"},
    "4_ncells": {"settings": [("c30", {"target_c": 30})], "windows": WIN3},
    "5_donordrop": {"settings": [("p015", {"donor_p": 0.15}), ("p030", {"donor_p": 0.3})], "windows": WIN3},
    # step 3e (docs/strategy.md §6 row 3e, pre-registered in docs/report_notes.md)
    "3e_wd": {"settings": [(f"h{h}_wd{wd:g}", {"hidden": h, "weight_decay": wd})
                           for h in (1024, 2048) for wd in (0.3, 1, 3)],
              "windows": ((51, 60), (41, 50)),
              "exclude": [("h1024_wd0.3", (51, 60))],   # = M* itself (first in the tie-break as None)
              "edge_tags": ["h1024_wd3", "h2048_wd0.3", "h2048_wd1", "h2048_wd3"],
              "plumbing": {"tag": "h1024_wd0.3", "window": (51, 60), "ref_dir": "3_wd/grid/h1024_wd0.3",
                           "ref_avg": "mlp_recipe/3_wd/avg3_h1024_wd0.3_w51-60",
                           "requires_base": {"hidden": 1024, "weight_decay": 0.3}, "requires_window": [51, 60]}},
    "3e_donordrop": {"settings": [("p030", {"donor_p": 0.3})], "windows": "base",
                     "plumbing": {"tag": "p030", "window": (51, 60), "ref_dir": "5_donordrop/grid/p030",
                                  "requires_base": {"hidden": 1024, "weight_decay": 0.3},
                                  "requires_window": [51, 60]}},
}


class DegenerateRun(ValueError):
    """Non-finite predictions or a constant row in some fold / saved epoch (step 3e failure handling)."""


def failed_tags(change):
    return {tag for tag, _ in CHANGES[change]["settings"]
            if (ROOT3D / change / "grid" / tag / "failed.json").exists()}


def plumbing_seed(change, tag, s, st):
    """Bit-identity of a re-run with an earlier run of the same recipe (window `window`), when applicable.
    Appends to preds/mlp_recipe/<change>/plumbing_check.json; stops everything if it fails."""
    spec = CHANGES[change].get("plumbing")
    if not spec or tag != spec["tag"] or s not in SEEDS:
        return None
    path = ROOT3D / change / "plumbing_check.json"
    log = json.loads(path.read_text()) if path.exists() else {}
    if st["base_options"] != spec["requires_base"] or list(st["base_window"]) != spec["requires_window"]:
        log[f"seed_{s}"] = {"applicable": False, "base_options": st["base_options"], "base_window": st["base_window"]}
        path.write_text(json.dumps(log, indent=2))
        print(f"plumbing {change} seed {s}: not applicable (M* changed: {st['base_options']}, {st['base_window']})")
        return None
    mine_info = json.loads((change_dir(change, tag, s) / "info.json").read_text())
    ref_d = ROOT3D / spec["ref_dir"] / f"seed_{s}"
    ref_info = json.loads((ref_d / "info.json").read_text())
    w = list(spec["window"])
    mine = np.load(change_dir(change, tag, s) / "windows.npy")[[list(x) for x in mine_info["windows"]].index(w)]
    ref = np.load(ref_d / "windows.npy")[[list(x) for x in ref_info["windows"]].index(w)]
    same = bool(np.array_equal(mine, ref))
    log[f"seed_{s}"] = {"applicable": True, "reference": str(ref_d.relative_to(cv.ROOT)), "window": w,
                        "identical": same, "max_abs_diff": float(np.max(np.abs(mine - ref)))}
    path.write_text(json.dumps(log, indent=2))
    print(f"plumbing {change} {tag} seed {s} w{w[0]}-{w[1]} vs {log[f'seed_{s}']['reference']}: "
          f"{'IDENTICAL' if same else 'DIFFERS'} (max |diff| {log[f'seed_{s}']['max_abs_diff']:.1e})", flush=True)
    if not same:
        raise SystemExit(f"PLUMBING CHECK FAILED ({change} {tag} seed {s}); stopping")
    return same


def plumbing_avg(change, st):
    """The rebuilt 3-seed average of the plumbing setting must equal the saved reference average exactly."""
    spec = CHANGES[change].get("plumbing")
    if not spec or "ref_avg" not in spec:
        return None
    if st["base_options"] != spec["requires_base"] or list(st["base_window"]) != spec["requires_window"]:
        return None
    _, _, Y, *_ = context()
    mine = change_avg(change, (spec["tag"], tuple(spec["window"])), SEEDS, st)
    ref = np.load(cv.PREDS_DIR / spec["ref_avg"] / "oof.npy")
    cv_mine, cv_ref = cv.mean_pearson(mine, Y), cv.mean_pearson(ref, Y)
    ok = bool(np.array_equal(mine, ref)) and abs(cv_mine - cv_ref) <= CV_TOL
    path = ROOT3D / change / "plumbing_check.json"
    log = json.loads(path.read_text()) if path.exists() else {}
    log["avg3"] = {"reference": spec["ref_avg"], "identical": bool(np.array_equal(mine, ref)),
                   "cv_rebuilt": cv_mine, "cv_reference": cv_ref, "passed": ok}
    path.write_text(json.dumps(log, indent=2))
    print(f"plumbing {change} 3-seed average vs {spec['ref_avg']}: identical {log['avg3']['identical']}, "
          f"CV {cv_mine:.6f} vs {cv_ref:.6f} -> {'PASSED' if ok else 'FAILED'}", flush=True)
    if not ok:
        raise SystemExit(f"PLUMBING CHECK FAILED ({change} 3-seed average); stopping")
    return ok


def state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"base_options": {}, "base_window": [51, 60], "m_star": M_STAR, "m_star_fresh": M_STAR_FRESH,
            "history": []}


def windows_of(change, st):
    w = CHANGES[change]["windows"]
    return (tuple(st["base_window"]),) if w == "base" else w


def change_dir(change, tag, s):
    return ROOT3D / change / "grid" / tag / f"seed_{s}"


def run_change(change, tag, s, st=None):
    st = st or state()
    opts = {**st["base_options"], **dict(CHANGES[change]["settings"])[tag]}
    wins = windows_of(change, st)
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    train = comp.train
    Y = train.Y[folds["row"].to_numpy()]
    out = change_dir(change, tag, s)
    out.mkdir(parents=True, exist_ok=True)
    saved = tuple(range(min(a for a, _ in wins), 61))
    started = time.time()
    print(f"{change} {tag} seed {s}: options {opts}, windows {wins}", flush=True)
    Wn = np.zeros((len(wins), len(folds), len(train.scored_genes)), dtype=np.float32)
    curve = np.zeros((len(saved), len(folds)), dtype=np.float32)
    info = {"change": change, "tag": tag, "seed": s, "options": opts, "windows": [list(w) for w in wins],
            "folds": cv.folds_hash(), "fits": {}}
    for (r, f), part in folds.groupby(["repeat", "fold"], sort=True):
        hidden = part["row"].to_numpy()
        qmeta = train.meta.iloc[hidden]
        try:
            P, _, model = cv._fit_predict(lambda: RecipeMLP(s, 60, ("constant",), saved, **opts), train,
                                          np.setdiff1d(np.arange(len(train)), hidden), qmeta, f"rep {r} fold {f}")
        except ValueError as e:
            if "non-finite predictions" in str(e):
                raise DegenerateRun(f"rep {r} fold {f}: {e}") from e
            raise
        per = model.predict_epochs(cv.queries_of(qmeta))
        if not np.array_equal(per[60], P):
            raise RuntimeError("the last snapshot differs from the trained network")
        idx = part.index.to_numpy()
        for k, e in enumerate(saved):
            if not np.isfinite(per[e]).all() or (np.ptp(per[e], axis=1) == 0).any():
                raise DegenerateRun(f"rep {r} fold {f} epoch {e}: non-finite or constant rows")
            curve[k, idx] = cv.row_pearson(per[e], Y[idx])
        for j, (a, b) in enumerate(wins):
            Wn[j, idx] = np.mean([zrow(per[e]) for e in range(a, b + 1)], axis=0).astype(np.float32)
        fit = {"train_losses": [round(x, 6) for x in model.train_losses]}
        if model.donor_p > 0:
            fit["donors_kept_share"] = model.dd_counts[0] / max(model.dd_counts[1], 1)
        if model.std is not None:
            fit["std_scale"] = float(model.std[2])
        info["fits"][f"rep{r}_fold{f}"] = fit
        del model, per
    np.save(out / "windows.npy", Wn)
    np.save(out / "curve.npy", curve)
    info["seconds"] = round(time.time() - started, 1)
    info["cv"] = {f"w{a}-{b}": cv.mean_pearson(Wn[j], Y) for j, (a, b) in enumerate(wins)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(f"  done in {info['seconds'] / 60:.1f} min; single-seed CV "
          + ", ".join(f"{k} {v:.4f}" for k, v in info["cv"].items()) + "\n", flush=True)


def change_candidates(change, st):
    """Settings x windows in tie-break order, minus explicit exclusions (= M*) and failed settings."""
    excl = {(t, tuple(w)) for t, w in CHANGES[change].get("exclude", [])}
    bad = failed_tags(change)
    return [(tag, w) for tag, _ in CHANGES[change]["settings"] for w in windows_of(change, st)
            if (tag, tuple(w)) not in excl and tag not in bad]


def change_avg(change, c, seeds, st):
    tag, w = c
    j = list(windows_of(change, st)).index(tuple(w))
    return np.mean([zrow(np.load(change_dir(change, tag, s) / "windows.npy", mmap_mode="r")[j]) for s in seeds],
                   axis=0).astype(np.float32)   # mean of row-standardised seed predictions, as M*


def ccname(c):
    return f"{c[0]} w{c[1][0]}-{c[1][1]}"


def grid_change(change, seeds=SEEDS):
    """All settings x seeds, in order. Plumbing checks (if the change defines one) right after each relevant
    run and on the rebuilt 3-seed average; a degenerate setting is recorded in failed.json and skipped."""
    st = state()
    for tag, _ in CHANGES[change]["settings"]:
        for s in seeds:
            if tag in failed_tags(change):
                print(f"{change} {tag}: failed earlier, seed {s} skipped")
                continue
            if (change_dir(change, tag, s) / "info.json").exists():
                print(f"{change} {tag} seed {s}: exists, skipped")
            else:
                try:
                    run_change(change, tag, s, st)
                except DegenerateRun as e:
                    rec = {"change": change, "tag": tag, "seed": s, "reason": str(e), "date": time.strftime("%Y-%m-%d")}
                    (ROOT3D / change / "grid" / tag / "failed.json").write_text(json.dumps(rec, indent=1))
                    print(f"FAILED SETTING {change} {tag} (seed {s}): {e}; excluded, grid continues", flush=True)
                    continue
            plumbing_seed(change, tag, s, st)
    spec = CHANGES[change].get("plumbing")
    if spec and all((change_dir(change, spec["tag"], s) / "info.json").exists() for s in SEEDS):
        plumbing_avg(change, st)


def save_change_avg(change, c, seeds, label, st):
    name = f"mlp_recipe/{change}/{label}_{c[0]}_w{c[1][0]}-{c[1][1]}"
    d = cv.PREDS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "oof.npy", change_avg(change, c, seeds, st))
    opts = {**st["base_options"], **dict(CHANGES[change]["settings"])[c[0]]}
    (d / "config.json").write_text(json.dumps({
        "model": name, "config": {**CONFIG, "epochs": 60, **opts, "predict_epochs": list(range(c[1][0], c[1][1] + 1)),
                                  "seed": list(seeds)},
        "folds": cv.folds_hash(), "repeats": [0, 1], "val": False, "test": False,
        "ensemble": "mean of row-standardised snapshot and seed predictions"}, indent=2))
    return name


def select_change(change):
    st = state()
    comp, folds, Y, genes, r0, r1 = context()
    m = cv.row_pearson(np.load(cv.PREDS_DIR / st["m_star"] / "oof.npy"), Y)
    cands = [None] + change_candidates(change, st)   # None = M*, first in the tie-break order
    rows = {None: m, **{c: cv.row_pearson(change_avg(change, c, SEEDS, st), Y) for c in cands[1:]}}
    name_of = lambda c: "M*" if c is None else ccname(c)
    pick = lambda idx: cands[int(np.argmax([rows[c][idx].mean() for c in cands]))]
    c0 = pick(r0)
    k1 = boot(rows[c0][r1] - m[r1], genes[r1])
    cf, picks = np.full(len(folds), np.nan), []
    for train_idx, test_idx in cv.gene_splits(folds):
        c = pick(train_idx)
        picks.append(name_of(c))
        cf[test_idx] = rows[c][test_idx]
    k2 = boot(cf - m, genes)
    k3 = {"rep0": boot(cf[r0] - m[r0], genes[r0]), "rep1": boot(cf[r1] - m[r1], genes[r1])}
    final = pick(np.arange(len(folds)))
    criteria = {"K1 rep1 c0 - M* > 2 SE": k1["z"] > 2, "K2 cross-fitted - M* > 2 SE": k2["z"] > 2,
                "K3 cross-fitted - M* > 0 each repeat": k3["rep0"]["diff"] > 0 and k3["rep1"]["diff"] > 0}
    flags = []
    if final != c0:
        flags.append(f"selection on all rows ({name_of(final)}) differs from c0 ({name_of(c0)})")
    edge = CHANGES[change].get("edge_tags", [])
    if final is not None and final[0] in edge:
        flags.append(f"the selection ({name_of(final)}) is at an edge of the grid")
    bad = sorted(failed_tags(change))
    if bad:
        flags.append(f"failed settings (excluded): {bad}")
    best_var = max(cands[1:], key=lambda c: rows[c].mean())
    res = {"date": time.strftime("%Y-%m-%d"), "change": change, "reference": st["m_star"],
           "failed_settings": bad, "excluded": [list(map(str, x)) for x in CHANGES[change].get("exclude", [])],
           "base_options": st["base_options"], "seeds": list(SEEDS),
           "reference_cv": {"cv": float(m.mean()), "rep0": float(m[r0].mean()), "rep1": float(m[r1].mean())},
           "table": [{"name": name_of(c), "cv": float(rows[c].mean()), "rep0": float(rows[c][r0].mean()),
                      "rep1": float(rows[c][r1].mean()), "vs_m_star": boot(rows[c] - m, genes)} for c in cands],
           "c0": name_of(c0), "K1": k1, "crossfit_picks": picks,
           "crossfit_cv": {"cv": float(cf.mean()), "rep0": float(cf[r0].mean()), "rep1": float(cf[r1].mean())},
           "K2": k2, "K3": k3, "criteria": criteria, "pass_K1_K3": all(criteria.values()),
           "final": name_of(final), "final_candidate": None if final is None else [final[0], list(final[1])],
           "flags": flags, "best_variant_all_rows": ccname(best_var),
           "gains_best_variant": gains("3d", rows[best_var] - m, folds, genes),
           "curves": {tag: {str(e): float(v) for e, v in zip(
               range(min(a for a, _ in windows_of(change, st)), 61),
               np.mean([np.load(change_dir(change, tag, s) / "curve.npy").mean(axis=1) for s in SEEDS], axis=0))}
               for tag, _ in CHANGES[change]["settings"] if tag not in bad},
           "single_seed_cv": {tag: {str(s): json.loads((change_dir(change, tag, s) / "info.json").read_text())["cv"]
                                    for s in SEEDS}
                              for tag, _ in CHANGES[change]["settings"] if tag not in bad}}
    name = save_change_avg(change, best_var, SEEDS, "avg3", st)
    res["avg3_best_variant"] = name
    res["blend_diagnostic"] = blend_diagnostic(name, st["m_star"])
    (ROOT3D / change / "selection.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(ROOT3D / change / "selection_rows.npz", crossfit=cf, reference=m,
                        **{name_of(c): rows[c] for c in cands[1:]})
    print(f"\n{change} vs M* {st['m_star']}: CV {m.mean():.4f} (rep0 {m[r0].mean():.4f}, rep1 {m[r1].mean():.4f})")
    print(f"{'candidate':<22}{'CV':>8}{'rep0':>8}{'rep1':>8}   vs M* (all rows)")
    for t in res["table"]:
        print(f"{t['name']:<22}{t['cv']:>8.4f}{t['rep0']:>8.4f}{t['rep1']:>8.4f}   {fmt(t['vs_m_star'])}")
    print(f"c0 (repeat 0): {name_of(c0)};  K1 repeat 1: {fmt(k1)}")
    print(f"cross-fit picks: {picks};  cross-fitted CV {cf.mean():.4f} (rep0 {cf[r0].mean():.4f}, rep1 {cf[r1].mean():.4f})")
    print(f"K2: {fmt(k2)};  K3: rep0 {fmt(k3['rep0'])}, rep1 {fmt(k3['rep1'])}")
    print(f"best variant on all rows: {ccname(best_var)}")
    print_gains(res["gains_best_variant"])
    print("criteria: " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in criteria.items()))
    print(f"final selection: {name_of(final)}")
    for f in flags:
        print(f"FLAG: {f}")
    bd = res["blend_diagnostic"]
    print(f"blend diagnostic ({ccname(best_var)}, 3 seeds, cross-fitted): {bd['cv']:.4f} vs M* blend {bd['cv_ref']:.4f}: "
          f"{fmt(bd['diff'])}, w {bd['w']:.2f}")
    return res


def fresh_change(change):
    """K4 (only if K1-K3 pass and the selection is not M*): seeds 3-9 vs the current M*'s seeds 3-9, > 0 overall
    and on each repeat. Kept -> state.json: the change's options join the base, its averages become M*."""
    st = state()
    path = ROOT3D / change / "selection.json"
    sel = json.loads(path.read_text())
    entry = {"change": change, "kept": False}
    if not sel["pass_K1_K3"] or sel["final_candidate"] is None:
        print(f"{change}: K1-K3 not all met (or selection = M*) -> not kept, no fresh seeds")
    else:
        tag, w = sel["final_candidate"][0], tuple(sel["final_candidate"][1])
        for s in FRESH_SEEDS:
            if not (change_dir(change, tag, s) / "info.json").exists():
                run_change(change, tag, s, st)
        comp, folds, Y, genes, r0, r1 = context()
        mine = cv.row_pearson(change_avg(change, (tag, w), FRESH_SEEDS, st), Y)
        ref = cv.row_pearson(np.load(cv.PREDS_DIR / st["m_star_fresh"] / "oof.npy"), Y)
        diff = mine - ref
        k4 = boot(diff, genes)
        k4r = {"rep0": boot(diff[r0], genes[r0]), "rep1": boot(diff[r1], genes[r1])}
        kept = k4["diff"] > 0 and k4r["rep0"]["diff"] > 0 and k4r["rep1"]["diff"] > 0
        sel["K4_fresh"] = {**k4, **k4r, "seeds": list(FRESH_SEEDS), "cv": float(mine.mean()),
                           "cv_ref": float(ref.mean()), "reference": st["m_star_fresh"],
                           "gains": gains("3d", diff, folds, genes)}
        print(f"K4 seeds 3-9: {tag} w{w[0]}-{w[1]} CV {mine.mean():.4f} vs {st['m_star_fresh']} {ref.mean():.4f}: "
              f"{fmt(k4)}; rep0 {fmt(k4r['rep0'])}, rep1 {fmt(k4r['rep1'])} -> {'KEPT' if kept else 'NOT KEPT'}")
        print_gains(sel["K4_fresh"]["gains"])
        if kept:
            entry.update(kept=True, options=dict(CHANGES[change]["settings"])[tag], window=list(w))
            st["base_options"] = {**st["base_options"], **entry["options"]}
            st["base_window"] = list(w)
            st["m_star"] = save_change_avg(change, (tag, w), SEEDS, "avg3", st)
            st["m_star_fresh"] = save_change_avg(change, (tag, w), FRESH_SEEDS, "new7", st)
            st["m_star_seed_runs"] = {"change": change, "tag": tag}
    sel["kept"] = entry["kept"]
    path.write_text(json.dumps(sel, indent=1))
    st["history"].append(entry)
    STATE.write_text(json.dumps(st, indent=1))
    return sel


def retest_change(change):
    """Step 3e (2): one pre-registered candidate (the change's single setting at M*'s window). Primary test on
    fresh seeds 3-9 vs M*'s seeds 3-9: kept if > 2 SE overall and > 0 on each repeat. The 3-seed result vs M*
    (seeds 8245, 1, 2) is reported, not decisive. Kept -> state.json as in fresh_change."""
    st = state()
    if len(CHANGES[change]["settings"]) != 1 or CHANGES[change]["windows"] != "base":
        raise SystemExit(f"{change}: a re-test has exactly one setting at M*'s window")
    tag = CHANGES[change]["settings"][0][0]
    w = tuple(st["base_window"])
    grid_change(change, seeds=(SEED,) + FRESH_SEEDS + SEEDS[1:])
    entry = {"change": change, "kept": False}
    res = {"date": time.strftime("%Y-%m-%d"), "change": change, "candidate": [tag, list(w)],
           "base_options": st["base_options"], "reference": st["m_star"], "reference_fresh": st["m_star_fresh"]}
    if tag in failed_tags(change):
        res.update(failed=True, kept=False)
        print(f"{change}: the setting failed (degenerate) -> not kept")
    else:
        comp, folds, Y, genes, r0, r1 = context()
        m3 = cv.row_pearson(np.load(cv.PREDS_DIR / st["m_star"] / "oof.npy"), Y)
        m7 = cv.row_pearson(np.load(cv.PREDS_DIR / st["m_star_fresh"] / "oof.npy"), Y)
        x3 = cv.row_pearson(change_avg(change, (tag, w), SEEDS, st), Y)
        x7 = cv.row_pearson(change_avg(change, (tag, w), FRESH_SEEDS, st), Y)
        d7, d3 = x7 - m7, x3 - m3
        prim = {"all": boot(d7, genes), "rep0": boot(d7[r0], genes[r0]), "rep1": boot(d7[r1], genes[r1]),
                "cv": float(x7.mean()), "cv_ref": float(m7.mean()), "seeds": list(FRESH_SEEDS)}
        side = {"all": boot(d3, genes), "rep0": boot(d3[r0], genes[r0]), "rep1": boot(d3[r1], genes[r1]),
                "cv": float(x3.mean()), "cv_ref": float(m3.mean()), "seeds": list(SEEDS)}
        kept = prim["all"]["z"] > 2 and prim["rep0"]["diff"] > 0 and prim["rep1"]["diff"] > 0
        n3 = save_change_avg(change, (tag, w), SEEDS, "avg3", st)
        n7 = save_change_avg(change, (tag, w), FRESH_SEEDS, "new7", st)
        singles = {str(s): json.loads((change_dir(change, tag, s) / "info.json").read_text())["cv"][f"w{w[0]}-{w[1]}"]
                   for s in SEEDS + FRESH_SEEDS}
        res.update(primary_fresh7=prim, side_3seed=side, kept=bool(kept), avg3=n3, new7=n7, single_seed_cv=singles,
                   criteria={"7-seed diff > 2 SE": prim["all"]["z"] > 2,
                             "7-seed diff > 0 each repeat": prim["rep0"]["diff"] > 0 and prim["rep1"]["diff"] > 0},
                   gains_fresh7=gains("3e", d7, folds, genes), gains_3seed=gains("3e", d3, folds, genes),
                   blend_diagnostic_3seed=blend_diagnostic(n3, st["m_star"]),
                   blend_diagnostic_fresh7=blend_diagnostic(n7, st["m_star_fresh"]))
        print(f"\n{change} {tag} w{w[0]}-{w[1]} on top of {st['base_options']}")
        print(f"PRIMARY seeds 3-9: CV {x7.mean():.4f} vs {st['m_star_fresh']} {m7.mean():.4f}: {fmt(prim['all'])}; "
              f"rep0 {fmt(prim['rep0'])}, rep1 {fmt(prim['rep1'])}")
        print(f"side, seeds 8245/1/2: CV {x3.mean():.4f} vs {st['m_star']} {m3.mean():.4f}: {fmt(side['all'])}; "
              f"rep0 {fmt(side['rep0'])}, rep1 {fmt(side['rep1'])}")
        print("single seeds: " + ", ".join(f"{k} {v:.4f}" for k, v in singles.items()))
        print_gains(res["gains_fresh7"])
        for k in ("blend_diagnostic_3seed", "blend_diagnostic_fresh7"):
            bd = res[k]
            print(f"{k}: {bd['cv']:.4f} vs {bd['cv_ref']:.4f}: {fmt(bd['diff'])}, w {bd['w']:.2f}")
        print(f"-> {'KEPT' if kept else 'NOT KEPT'}")
        if kept:
            entry.update(kept=True, options=dict(CHANGES[change]["settings"])[tag], window=list(w))
            st["base_options"] = {**st["base_options"], **entry["options"]}
            st["m_star"], st["m_star_fresh"] = n3, n7
            st["m_star_seed_runs"] = {"change": change, "tag": tag}
    (ROOT3D / change / "selection.json").write_text(json.dumps(res, indent=1))
    st["history"].append(entry)
    STATE.write_text(json.dumps(st, indent=1))
    return res


def unit_options():
    """Checks before changes (2)-(5): defaults reproduce M* bit for bit on one fold; input_std keeps the mean
    row norm and equalises the per-gene SDs; target weights have mean 1 per line; donor dropout at p = 0
    rebuilds the source profiles, and at p > 0 keeps >= 1 donor per row."""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    train = comp.train
    part = folds[(folds["repeat"] == 0) & (folds["fold"] == 0)]
    hidden = part["row"].to_numpy()
    pool_rows = np.setdiff1d(np.arange(len(train)), hidden)
    pool = train.subset(pool_rows)
    queries = cv.queries_of(train.meta.iloc[hidden])
    res = {}
    m = RecipeMLP(SEED, 60, ("constant",), range(51, 61)).fit(pool)
    per = m.predict_epochs(queries)
    mine = np.mean([zrow(per[e]) for e in range(51, 61)], axis=0).astype(np.float32)
    ref = np.load(cv.PREDS_DIR / M_STAR_SEED.format(SEED) / "oof.npy")[part.index.to_numpy()]
    res["defaults_bit_identical_rep0_fold0"] = bool(np.array_equal(mine, ref))
    a = RecipeMLP(SEED, input_std=True).prepare(pool)
    b = RecipeMLP(SEED).prepare(pool)
    Pa, Pb = a.X_tr[:, :N_GENES].astype(np.float64), b.X_tr[:, :N_GENES].astype(np.float64)
    sds = Pa.std(axis=0)
    res["std_norm_ratio"] = float(np.linalg.norm(Pa, axis=1).mean() / np.linalg.norm(Pb, axis=1).mean())
    res["std_sd_spread"] = [float(sds.min()), float(sds.max())]
    res["std_abs_mean_max"] = float(np.abs(Pa.mean(axis=0)).max())
    res["raw_per_gene_rms_median"] = float(np.median(np.sqrt((Pb ** 2).mean(axis=0))))
    c = RecipeMLP(SEED, target_c=30).prepare(pool)
    tl = c.lines[c.keep]
    res["weights_mean_per_line"] = {l: float(c.W_tr[tl == l].mean()) for l in np.unique(tl)}
    res["weights_range"] = [float(c.W_tr.min()), float(c.W_tr.max())]
    d = RecipeMLP(SEED, donor_p=0.3).prepare(pool)
    ib = torch.arange(len(d.X_tr))
    x0 = d.donor_dropout_inputs(ib, 0.0).numpy()
    res["donordrop_p0_max_abs_diff"] = float(np.max(np.abs(x0 - d.X_tr)))
    d.dd_counts = [0, 0]
    x3 = d.donor_dropout_inputs(ib, 0.3).numpy()
    res["donordrop_p03_kept_share"] = d.dd_counts[0] / d.dd_counts[1]
    res["donordrop_p03_all_rows_nonzero"] = bool((np.abs(x3[:, :N_GENES]).sum(axis=1) > 0).all())
    e = RecipeMLP(SEED, donor_p=0.3, input_std=True).prepare(pool)
    res["donordrop_std_p0_max_abs_diff"] = float(np.max(np.abs(e.donor_dropout_inputs(ib, 0.0).numpy() - e.X_tr)))
    ok = (res["defaults_bit_identical_rep0_fold0"] and abs(res["std_norm_ratio"] - 1) < 1e-6
          and res["std_sd_spread"][1] - res["std_sd_spread"][0] < 1e-4 * res["std_sd_spread"][1]
          and all(abs(v - 1) < 1e-5 for v in res["weights_mean_per_line"].values())
          and res["donordrop_p0_max_abs_diff"] < 1e-5 and res["donordrop_std_p0_max_abs_diff"] < 1e-4
          and res["donordrop_p03_all_rows_nonzero"])
    res["passed"] = bool(ok)
    ROOT3D.mkdir(parents=True, exist_ok=True)
    (ROOT3D / "unit_options.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    if not ok:
        raise SystemExit("OPTION UNIT CHECKS FAILED")
    return res


# ---------------------------------------------------------------------------- end of step 3d: final

FINAL_NAME = "a3_mlp_3d"
ALL_SEEDS = SEEDS + FRESH_SEEDS


class RecipeWindow:
    """The final recipe: RecipeMLP with `options`, 60 epochs, predicting the mean of the row-standardised
    snapshot predictions over `window`."""

    def __init__(self, seed, options, window):
        self.window = tuple(window)
        self.net = RecipeMLP(seed, 60, ("constant",), range(window[0], window[1] + 1), **options)

    def fit(self, pool):
        self.net.fit(pool)
        return self

    def predict(self, queries):
        per = self.net.predict_epochs(queries)
        return np.mean([zrow(per[e]) for e in range(self.window[0], self.window[1] + 1)], axis=0).astype(np.float32)


def final(final_name=FINAL_NAME, compare="a3_mlp_d020_w10to60_avg10", require=None, step="3d"):
    """10 seeds of the final recipe: CV OOF taken from the grid runs (deterministic; one fold refitted and
    checked bit for bit), val + test fitted here; then the 10-seed average, logged in experiments.csv.
    `require`: change-name prefix (e.g. '3e'); refuse unless a change with it was kept."""
    from src.models.a3_mlp import average_seeds
    st = state()
    if not any(h["kept"] and (require is None or h["change"].startswith(require)) for h in st["history"]):
        raise SystemExit(f"no {require or '3d'} change was kept: M* and the final network stay")
    change, tag = st["m_star_seed_runs"]["change"], st["m_star_seed_runs"]["tag"]
    window, opts = tuple(st["base_window"]), st["base_options"]
    names, config = build_seeds(change, tag, opts, window, final_name, step)
    for n_seeds in (3, 10):
        average_seeds(names[:n_seeds], f"{final_name}_avg{n_seeds}",
                      {**config, "seed": list(ALL_SEEDS[:n_seeds]), "ensemble": "mean of row-standardised predictions"})
    scores = cv.score(f"{final_name}_avg10")
    c_old = cv.compare(f"{final_name}_avg10", compare)["CV all"]
    singles = {s: cv.score(n, verbose=False)["cv"] for s, n in zip(ALL_SEEDS, names)}
    notes = (f"step {step} final recipe (changes kept: {[h['change'] for h in st['history'] if h['kept']]}), "
             f"options {opts}, prediction average of epochs {window[0]}-{window[1]}, seeds {list(ALL_SEEDS)}; "
             f"CV OOF from preds/mlp_recipe grid runs (refit check bit-identical), val/test refitted; "
             f"single-seed CV {min(singles.values()):.4f}-{max(singles.values()):.4f}; "
             f"vs {compare}: {c_old['diff']:+.4f} ± {c_old['se']:.4f}")
    cv.log_experiment(f"{final_name}_avg10", {**config, "seed": list(ALL_SEEDS),
                                              "ensemble": "mean of row-standardised predictions"}, scores, notes=notes)
    print(notes)
    if step != "3d":   # diagnostic only: cross-fitted blend with sub 2 vs the blend with `compare` (no preds/, no submission, no decision)
        bd = blend_diagnostic(f"{final_name}_avg10", compare)
        (ROOT3D / f"final_{final_name}_blend_diagnostic.json").write_text(json.dumps(bd, indent=1))
        print(f"blend diagnostic (10 seeds, cross-fitted, sub 2 as is): {bd['cv']:.4f} vs {compare} blend "
              f"{bd['cv_ref']:.4f}: {fmt(bd['diff'])}, w {bd['w']:.2f}")


def build_seeds(change, tag, opts, window, final_name, step, seeds=ALL_SEEDS):
    """Per seed: CV OOF from the grid run preds/mlp_recipe/<change>/grid/<tag>/seed_s (window `window`), val +
    test fitted here with RecipeWindow(seed, opts, window). Before anything, seed 8245 is refitted on repeat 0 /
    fold 0 and must reproduce the grid rows bit for bit (else stop). Returns (member names, config)."""
    window = tuple(window)
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    train = comp.train

    def grid_oof(s):
        d = change_dir(change, tag, s)
        info = json.loads((d / "info.json").read_text())
        j = [tuple(w) for w in info["windows"]].index(window)
        if info["options"] != opts:
            raise RuntimeError(f"{d}: options {info['options']} differ from the final recipe {opts}")
        return np.load(d / "windows.npy")[j]

    # consistency: refit seed 8245 on repeat 0 / fold 0 with RecipeWindow, compare with the grid rows
    part = folds[(folds["repeat"] == 0) & (folds["fold"] == 0)]
    hidden = part["row"].to_numpy()
    P, _, _ = cv._fit_predict(lambda: RecipeWindow(SEED, opts, window), train,
                              np.setdiff1d(np.arange(len(train)), hidden), train.meta.iloc[hidden], "refit check")
    same = bool(np.array_equal(P, grid_oof(SEED)[part.index.to_numpy()]))
    print(f"refit check (seed {SEED}, rep 0 fold 0): {'IDENTICAL' if same else 'DIFFERS'} to the grid rows")
    if not same:
        raise SystemExit("REFIT CHECK FAILED")

    config = {**CONFIG, "epochs": 60, **opts, "predict_epochs": list(range(window[0], window[1] + 1)),
              "ensemble_epochs": "mean of row-standardised snapshot predictions", "step": f"{step} final recipe"}
    names = []
    for s in seeds:
        name = f"{final_name}/seed_{s}"
        names.append(name)
        out = cv.PREDS_DIR / name
        if (out / "config.json").exists() and json.loads((out / "config.json").read_text()).get("test"):
            print(f"{name}: exists, skipped")
            continue
        out.mkdir(parents=True, exist_ok=True)
        started = time.time()
        np.save(out / "oof.npy", grid_oof(s))
        val_rows = np.flatnonzero(comp.fold == "val")
        Pv, cv_, _ = cv._fit_predict(lambda: RecipeWindow(s, opts, window), train,
                                     np.flatnonzero(comp.fold == "train"), train.meta.iloc[val_rows], "val")
        np.save(out / "val.npy", Pv)
        Pt, ct, _ = cv._fit_predict(lambda: RecipeWindow(s, opts, window), train, np.arange(len(train)), comp.test, "test")
        if ct:
            raise ValueError("constant test rows")
        np.save(out / "test.npy", Pt)
        (out / "config.json").write_text(json.dumps({
            "model": name, "config": {**config, "seed": s}, "folds": cv.folds_hash(), "repeats": [0, 1],
            "val": True, "test": True, "oof_source": str(change_dir(change, tag, s).relative_to(cv.ROOT)),
            "seconds": round(time.time() - started, 1), "date": time.strftime("%Y-%m-%d")}, indent=2))
        print(f"{name}: CV {cv.score(name, verbose=False)['cv']:.4f}", flush=True)
    return names, config


# ------------------------------------------------------------- step 3f: post-hoc two-recipe ensemble

ROOT3F = ROOT3D / "3f"
DD_NAME = "a3_mlp_3e_dd"
ENS_NAME = "mlp_ens_3d_dd"
ENS_BLEND = "blend_sub2_mlpens"
INCUMBENT_BLEND = "blend_sub2_a3mlp_3d_avg10"
NET_3D = "a3_mlp_3d_avg10"
REVIEWER = {"cv": 0.6634, "diff": 0.0019, "w": 0.75}   # reviewer's OOF numbers (docs/report_notes.md, step 3f)
CONTROL_SEEDS = tuple(range(10, 20))


def _jsonable(x):
    return bool(x) if isinstance(x, np.bool_) else float(x)


def member():
    """Step 3f piece 1a: val + test for the 10 donor-dropout seeds (p 0.3, w51-60 on M*), their 10-seed
    average, checked against the reviewer's construction (3e's avg3 and new7 weighted 3/10 and 7/10)."""
    from src.models.a3_mlp import average_seeds
    st = state()
    opts = {**st["base_options"], **dict(CHANGES["3e_donordrop"]["settings"])["p030"]}
    window = tuple(st["base_window"])
    names, config = build_seeds("3e_donordrop", "p030", opts, window, DD_NAME, "3f member (3e donor dropout)")
    average_seeds(names, f"{DD_NAME}_avg10", {**config, "seed": list(ALL_SEEDS),
                                               "ensemble": "mean of row-standardised predictions"})
    mine = np.load(cv.PREDS_DIR / f"{DD_NAME}_avg10" / "oof.npy").astype(np.float64)
    # avg3 / new7 are already means of row-standardised seeds: combine them as they are (no second zrow)
    a3 = np.load(cv.PREDS_DIR / "mlp_recipe/3e_donordrop/avg3_p030_w51-60" / "oof.npy").astype(np.float64)
    n7 = np.load(cv.PREDS_DIR / "mlp_recipe/3e_donordrop/new7_p030_w51-60" / "oof.npy").astype(np.float64)
    weighted, equal = 0.3 * a3 + 0.7 * n7, 0.5 * zrow(a3) + 0.5 * zrow(n7)
    rec = {"max_abs_diff_vs_3_7_weighted": float(np.max(np.abs(mine - weighted))),
           "allclose_3_7_weighted": bool(np.allclose(mine, weighted, atol=1e-5)),
           "max_abs_diff_vs_equal": float(np.max(np.abs(mine - equal)))}
    _, _, Y, *_ = context()
    rec.update(cv_avg10=cv.mean_pearson(mine, Y), cv_equal_avg3_new7=cv.mean_pearson(equal, Y))
    ROOT3F.mkdir(parents=True, exist_ok=True)
    (ROOT3F / "member_check.json").write_text(json.dumps(rec, indent=1))
    print(f"{DD_NAME}_avg10 vs 0.3·avg3 + 0.7·new7: max |diff| {rec['max_abs_diff_vs_3_7_weighted']:.1e} "
          f"({'same' if rec['allclose_3_7_weighted'] else 'DIFFERENT'}); CV {rec['cv_avg10']:.4f} "
          f"(equal-weight avg3/new7 variant {rec['cv_equal_avg3_new7']:.4f})")
    cv.score(f"{DD_NAME}_avg10")


def ensemble():
    """Step 3f piece 1b: the equal-weight ensemble, the reproduction of the reviewer's numbers (stop if not),
    the three win criteria of its blend with sub 2 vs the incumbent, diagnostics."""
    from src.blend import against_incumbent, analyse
    from src.models.a3_mlp import average_seeds
    members = [NET_3D, f"{DD_NAME}_avg10"]
    cfg = {"members": members, "weights": [0.5, 0.5], "ensemble": "mean of row-standardised predictions",
           "step": "3f (post-hoc, not pre-registered by origin)"}
    average_seeds(members, ENS_NAME, cfg)
    comp, folds, Y, genes, r0, r1 = context()
    scores = cv.score(ENS_NAME)
    net = cv.compare(ENS_NAME, NET_3D)
    o = analyse(ENS_NAME, verbose=True)
    inc = against_incumbent(o, INCUMBENT_BLEND, verbose=True)
    repro = {"cv": inc["cv_new"], "diff": inc["all"]["diff"], "split_w": o["split_w"],
             "cv_ok": abs(inc["cv_new"] - REVIEWER["cv"]) <= 1e-4,
             "diff_ok": abs(inc["all"]["diff"] - REVIEWER["diff"]) <= 1e-4,
             "repeats_ok": inc["rep0"]["diff"] > 0 and inc["rep1"]["diff"] > 0,
             "w_ok": all(abs(w - REVIEWER["w"]) < 1e-9 for w in o["split_w"])}
    repro["passed"] = all(repro[k] for k in ("cv_ok", "diff_ok", "repeats_ok", "w_ok"))
    d_net = cv.row_pearson(np.load(cv.PREDS_DIR / ENS_NAME / "oof.npy"), Y) - \
        cv.row_pearson(np.load(cv.PREDS_DIR / NET_3D / "oof.npy"), Y)
    blend_gain = o["cf_rows"] - analyse(NET_3D, verbose=False)["cf_rows"]
    res = {"date": time.strftime("%Y-%m-%d"), "members": members, "scores": scores,
           "network_vs_3d": {"all": boot(d_net, genes), "rep0": boot(d_net[r0], genes[r0]),
                             "rep1": boot(d_net[r1], genes[r1])},
           "network_gains_vs_3d": gains("3f", d_net, folds, genes),
           "blend_gains_vs_incumbent": gains("3f", blend_gain, folds, genes),
           "blend": {"cv": float(o["cf_rows"].mean()), "rep0": float(o["cf_rows"][r0].mean()),
                     "rep1": float(o["cf_rows"][r1].mean()), "w0": o["rule5"]["w0"], "split_w": o["split_w"],
                     "w_final": o["w_final"], "val": o["val"]},
           "vs_incumbent": {k: inc[k] for k in ("all", "rep0", "rep1", "rep1_w0", "cv_new", "cv_incumbent", "win", "won")},
           "reproduction": repro, "kept": bool(inc["won"]) and repro["passed"]}
    print(f"\nreproduction of the reviewer's numbers: CV {repro['cv']:.4f} (target {REVIEWER['cv']}), "
          f"diff {repro['diff']:+.4f} (target +{REVIEWER['diff']}), split w {repro['split_w']} -> "
          f"{'PASSED' if repro['passed'] else 'FAILED'}")
    print_gains(res["network_gains_vs_3d"])
    print("blend gain vs incumbent by line / donors:")
    print_gains(res["blend_gains_vs_incumbent"])
    # diagnostic (no decision): third member = width 2048 avg3 (equal thirds), OOF only
    h2048 = "mlp_recipe/3e_wd/avg3_h2048_wd0.3_w51-60"
    d3 = "mlp_recipe/3f/diag_ens3_h2048"
    average_seeds(members + [h2048], d3, {**cfg, "members": members + [h2048], "weights": "1/3 each",
                                         "diagnostic": "not a candidate"}, parts=("oof",))
    bd = blend_diagnostic(d3, ENS_NAME)
    res["diag_3member"] = bd
    print(f"diagnostic, 3 members (+ width 2048 avg3): blend {bd['cv']:.4f} vs {bd['cv_ref']:.4f}: {fmt(bd['diff'])}")
    ROOT3F.mkdir(parents=True, exist_ok=True)
    (ROOT3F / "ensemble.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    if not repro["passed"]:
        raise SystemExit("REPRODUCTION FAILED: stopping before 3c")
    print(f"-> 3f {'KEPT' if res['kept'] else 'NOT KEPT'}")
    if res["kept"]:
        cv.log_experiment(ENS_NAME, cfg, scores, notes=(
            f"step 3f post-hoc ensemble (proposed after 3e results; equal weights, not fitted) of {members}; "
            f"vs {NET_3D}: {fmt(res['network_vs_3d']['all'])}; blend with sub 2 cross-fitted {inc['cv_new']:.4f}, "
            f"vs incumbent {INCUMBENT_BLEND} {fmt(inc['all'])}, three win criteria met"))
    return res


def control20():
    """Step 3f diagnostic (no decision): M* seeds 10-19 (CV only), M*_avg20 (seeds 8245, 1-19), its network CV
    and its blend with sub 2 vs the ensemble's blend. Separates recipe diversity from seed count."""
    from src.models.a3_mlp import average_seeds
    st = state()
    for s in CONTROL_SEEDS:
        if (change_dir("3_wd", "h1024_wd0.3", s) / "info.json").exists():
            print(f"3_wd h1024_wd0.3 seed {s}: exists, skipped")
        else:
            run_change("3_wd", "h1024_wd0.3", s, st)
    comp, folds, Y, genes, r0, r1 = context()
    seeds20 = ALL_SEEDS + CONTROL_SEEDS
    name = "mlp_recipe/3f/avg20_h1024_wd0.3_w51-60"
    d = cv.PREDS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "oof.npy", change_avg("3_wd", ("h1024_wd0.3", (51, 60)), seeds20, st))
    (d / "config.json").write_text(json.dumps({
        "model": name, "config": {**CONFIG, "epochs": 60, **st["base_options"], "predict_epochs": list(range(51, 61)),
                                  "seed": list(seeds20)}, "folds": cv.folds_hash(), "repeats": [0, 1],
        "val": False, "test": False, "ensemble": "mean of row-standardised snapshot and seed predictions"}, indent=2))
    # sanity: the first 10 seeds of the same construction are a3_mlp_3d_avg10's OOF
    first10 = change_avg("3_wd", ("h1024_wd0.3", (51, 60)), ALL_SEEDS, st)
    same10 = bool(np.allclose(first10, np.load(cv.PREDS_DIR / NET_3D / "oof.npy"), atol=1e-6))
    m20 = cv.row_pearson(np.load(d / "oof.npy"), Y)
    m10 = cv.row_pearson(np.load(cv.PREDS_DIR / NET_3D / "oof.npy"), Y)
    ens = cv.row_pearson(np.load(cv.PREDS_DIR / ENS_NAME / "oof.npy"), Y)
    singles = {str(s): json.loads((change_dir("3_wd", "h1024_wd0.3", s) / "info.json").read_text())["cv"]["w51-60"]
               for s in CONTROL_SEEDS}
    res = {"date": time.strftime("%Y-%m-%d"), "seeds": list(seeds20), "first10_equals_3d_avg10": same10,
           "single_seed_cv_10_19": singles,
           "network": {"cv_avg20": float(m20.mean()), "cv_avg10": float(m10.mean()), "cv_ens": float(ens.mean()),
                       "avg20_minus_avg10": boot(m20 - m10, genes), "ens_minus_avg20": boot(ens - m20, genes),
                       "ens_minus_avg20_rep0": boot(ens[r0] - m20[r0], genes[r0]),
                       "ens_minus_avg20_rep1": boot(ens[r1] - m20[r1], genes[r1])},
           "blend_avg20_vs_incumbent": blend_diagnostic(name, NET_3D),
           "blend_ens_vs_avg20": blend_diagnostic(ENS_NAME, name)}
    (ROOT3F / "control20.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    n, b1, b2 = res["network"], res["blend_avg20_vs_incumbent"], res["blend_ens_vs_avg20"]
    print(f"first 10 seeds = {NET_3D}: {same10}; single seeds 10-19: "
          f"{min(singles.values()):.4f}-{max(singles.values()):.4f}")
    print(f"network: avg20 {n['cv_avg20']:.4f}, avg10 {n['cv_avg10']:.4f}, ensemble {n['cv_ens']:.4f}; "
          f"avg20 - avg10 {fmt(n['avg20_minus_avg10'])}; ensemble - avg20 {fmt(n['ens_minus_avg20'])} "
          f"(rep0 {n['ens_minus_avg20_rep0']['diff']:+.4f}, rep1 {n['ens_minus_avg20_rep1']['diff']:+.4f})")
    print(f"blend: avg20 {b1['cv']:.4f} vs avg10 {b1['cv_ref']:.4f}: {fmt(b1['diff'])} (w {b1['w']:.2f}); "
          f"ensemble {b2['cv']:.4f} vs avg20 {b2['cv_ref']:.4f}: {fmt(b2['diff'])}")
    return res


# ------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("unit")
    g = sub.add_parser("grid")
    g.add_argument("--schedule", choices=tuple(RUNS), required=True)
    g.add_argument("--seed", type=int, required=True)
    sub.add_parser("grid-all")
    sub.add_parser("check")
    sub.add_parser("select")
    sub.add_parser("fresh")
    sub.add_parser("unit-options")
    fp = sub.add_parser("final")
    fp.add_argument("--name", default=FINAL_NAME)
    fp.add_argument("--compare", default="a3_mlp_d020_w10to60_avg10")
    fp.add_argument("--require", default=None, help="change-name prefix that must have been kept, e.g. 3e")
    fp.add_argument("--step", default="3d")
    sub.add_parser("retest-change").add_argument("change", choices=tuple(CHANGES))
    for cmd in ("grid-change", "select-change", "fresh-change"):
        sub.add_parser(cmd).add_argument("change", choices=tuple(CHANGES))
    for cmd in ("3f-member", "3f-ensemble", "3f-control20"):
        sub.add_parser(cmd)
    a = parser.parse_args(argv)
    if a.command == "3f-member":
        return member()
    if a.command == "3f-ensemble":
        return ensemble()
    if a.command == "3f-control20":
        return control20()
    if a.command == "unit":
        unit()
    elif a.command == "grid":
        run_grid(a.schedule, a.seed)
    elif a.command == "grid-all":
        unit()
        grid_all()
        check()
    elif a.command == "check":
        check()
    elif a.command == "select":
        select()
    elif a.command == "fresh":
        fresh()
    elif a.command == "final":
        final(a.name, a.compare, a.require, a.step)
    elif a.command == "retest-change":
        retest_change(a.change)
    elif a.command == "unit-options":
        unit_options()
    elif a.command == "grid-change":
        grid_change(a.change)
    elif a.command == "select-change":
        select_change(a.change)
    elif a.command == "fresh-change":
        fresh_change(a.change)


if __name__ == "__main__":
    main()
