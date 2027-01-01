"""Step 4: a network that sees both halves of the problem at once.

The step-3 network (`a3_mlp_3d`) only sees the donor profile: the mean response of the same knockdown in
the other lines. Everything the target line itself says about the knockdown (submission 2's KNN term, and
the kernel ridge of `src/models/feat.py`) enters only afterwards, through one scalar blend weight shared by
every entry. This model gives the network both channels as inputs, so the combination is learned per entry
and can be non-linear:

    inputs = [donor profile (500, raw, as A3)                         cross-line channel
              in-line kernel-ridge prediction (500, row-standardised) in-line channel
              line one-hot (6)
              extras: donor counts, donor cells, channel norms, the first components of the donor latent]

The in-line channel of a *training* row is its exact leave-one-out kernel-ridge prediction, so the row's own
response never enters its own input: training rows and test rows see the same thing. Everything else (2x1024,
ReLU, dropout 0.2, AdamW lr 1e-3 / weight decay 0.3, batch 64, 60 epochs, mean of the row-standardised
snapshots of epochs 51-60, per-entry Pearson loss) is step 3d's recipe, unchanged.

    python -m src.models.mlp2 seed <name> <seed> [threads]
    python -m src.models.mlp2 average <name> [n_seeds]
"""

import copy
import json
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import cv
from src.blend import zrow
from src.models.a3_mlp import (BATCH_SIZE, LEARNING_RATE, ProfileMLP, pearson_loss, predict, source_profiles,
                               train_epoch)
from src.models.feat import ALL_LINES, PoolIndex, channel_model, donor_latent, latents

LINES = ["K562", "RPE1", "Jurkat", "HepG2", "HCT116", "HEK293T"]
N_GENES = 500
SEEDS = (8245, 1, 2, 3, 4, 5, 6, 7, 8, 9)
EPS = 1e-8


def row_standardise(P, eps=1e-6):
    P = np.asarray(P, dtype=np.float32)
    P = P - P.mean(axis=1, keepdims=True)
    return P / (P.std(axis=1, keepdims=True) + eps)


class KRRMLP:
    """A3's network on the two channels (see the module docstring)."""

    def __init__(self, seed=8245, hidden=1024, weight_decay=0.3, dropout=0.2, epochs=60, window=(51, 60),
                 n_latent=64, krr=None, use_krr=True, use_cache=True, kind="krr", c_donor=20.0, p_donor=2.0,
                 residual=0.0):
        self.seed, self.hidden, self.weight_decay, self.dropout = seed, hidden, weight_decay, dropout
        self.epochs, self.window, self.n_latent = epochs, tuple(window), n_latent
        self.krr_options = dict(krr or {})
        self.kind, self.c_donor, self.p_donor = kind, c_donor, p_donor
        self.use_krr, self.use_cache = use_krr, use_cache
        self.residual = residual   # > 0: the network corrects the channel, output = z(channel) + r * net(x)
        self.save_epochs = list(range(self.window[0], self.window[1] + 1))

    def config(self):
        return {"hidden": self.hidden, "weight_decay": self.weight_decay, "dropout": self.dropout,
                "epochs": self.epochs, "window": list(self.window), "n_latent": self.n_latent,
                "krr": self.krr_options, "use_krr": self.use_krr, "seed": self.seed,
                "channel": self.kind, "residual": self.residual,
                "lr": LEARNING_RATE, "batch_size": BATCH_SIZE, "loss": "pearson (corrected, per entry)",
                "inputs": "donor profile + in-line kernel ridge (LOO on train rows) + line one-hot + extras"}

    # ---------------------------------------------------------------- inputs
    def _extras(self, profile, inline, n_scored, n_extra, cells, latent):
        rms_p = np.sqrt(np.mean(profile.astype(np.float64) ** 2, axis=1))
        rms_i = np.sqrt(np.mean(inline.astype(np.float64) ** 2, axis=1))
        parts = [n_scored, n_extra, np.log1p(cells), np.log(rms_p + 1e-4), np.log(rms_i + 1e-4)]
        E = np.column_stack(parts).astype(np.float32)
        if self.n_latent:
            E = np.hstack([E, latent[:, :self.n_latent]])
        return E

    def _inputs(self, profile, inline, lines, n_scored, n_extra, cells, latent, train=False):
        profile = np.nan_to_num(np.asarray(profile, dtype=np.float32), nan=0.0)
        inline = np.nan_to_num(np.asarray(inline, dtype=np.float32), nan=0.0)
        E = self._extras(profile, inline, n_scored, n_extra, cells, latent)
        if train:
            self.scale0 = float(np.sqrt(np.mean(profile.astype(np.float64) ** 2)))
            self.e_mu, self.e_sd = E.mean(axis=0), E.std(axis=0)
            self.e_sd[self.e_sd == 0] = 1.0
        E = (E - self.e_mu) / self.e_sd * self.scale0
        one_hot = (np.asarray(lines)[:, None] == np.array(LINES)[None, :]).astype(np.float32)
        blocks = [profile]
        if self.use_krr:
            blocks.append(row_standardise(inline) * self.scale0)
        blocks += [one_hot, E.astype(np.float32)]
        return np.hstack(blocks).astype(np.float32)

    def _pool_features(self, pool):
        self.Y = np.asarray(pool.Y, dtype=np.float32)
        self.lines = pool.meta["line"].to_numpy()
        self.genes = pool.meta["target_gene"].to_numpy()
        self.idx = PoolIndex(pool)
        self.Z = latents(pool, self.krr_options.get("rank", 512), self.use_cache)
        n = self.idx.n_cells
        self.w_donor = ((n / (n + self.c_donor)) ** self.p_donor).astype(np.float32)
        self.channel = channel_model(pool, self.kind, self.krr_options, self.use_cache)
        loo, has = self.channel.pool_predictions()
        D = self.idx.donors(list(zip(self.lines, self.genes)))
        scored = np.array([line in cv.SCORED_LINES for line in ALL_LINES])
        n_scored = ((D >= 0) & scored[None, :]).sum(axis=1)
        n_extra = ((D >= 0) & ~scored[None, :]).sum(axis=1)
        cells = np.where(D >= 0, self.idx.n_cells[np.clip(D, 0, None)], 0.0).sum(axis=1)
        profiles, n_sources = source_profiles(self.lines, self.genes, self.lines, self.genes, self.Y)
        return profiles, loo, has, n_scored, n_extra, cells, n_sources

    def _query_inputs(self, queries):
        lines = queries["line"].to_numpy()
        genes = queries["target_gene"].to_numpy()
        profiles, n_sources = source_profiles(lines, genes, self.lines, self.genes, self.Y)
        if (n_sources == 0).any():
            raise ValueError(f"{int((n_sources == 0).sum())} queries have no donor")
        inline = self.channel.predict_entries(list(zip(lines, genes)))
        D = self.idx.donors(list(zip(lines, genes)))
        scored = np.array([line in cv.SCORED_LINES for line in ALL_LINES])
        n_scored = ((D >= 0) & scored[None, :]).sum(axis=1)
        n_extra = ((D >= 0) & ~scored[None, :]).sum(axis=1)
        cells = np.where(D >= 0, self.idx.n_cells[np.clip(D, 0, None)], 0.0).sum(axis=1)
        latent = self.donor_code(D)
        return self._inputs(profiles, inline, lines, n_scored, n_extra, cells, latent)

    def donor_code(self, D):
        z, _, _ = donor_latent(self.Z, D, self.w_donor)
        return (z * 10.0).astype(np.float32)

    # ---------------------------------------------------------------- training
    def fit(self, pool):
        profiles, loo, has, n_scored, n_extra, cells, n_sources = self._pool_features(pool)
        D = self.idx.donors(list(zip(self.lines, self.genes)))
        latent = self.donor_code(D)
        keep = (n_sources > 0) & has
        X = self._inputs(profiles[keep], loo[keep], self.lines[keep], n_scored[keep], n_extra[keep],
                         cells[keep], latent[keep], train=True)
        Y_tr = self.Y[keep]
        B_tr = row_standardise(loo[keep]) if self.residual else None
        self.n_train = int(keep.sum())
        torch.manual_seed(self.seed)
        self.model = ProfileMLP(X.shape[1], self.hidden, Y_tr.shape[1], self.dropout)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE, weight_decay=self.weight_decay)
        g = torch.Generator().manual_seed(self.seed)
        tensors = [torch.from_numpy(X), torch.from_numpy(Y_tr)]
        if self.residual:
            tensors.append(torch.from_numpy(B_tr))
        loader = DataLoader(TensorDataset(*tensors), batch_size=BATCH_SIZE, shuffle=True, generator=g)
        self.snapshots, self.train_losses = {}, []
        for epoch in range(1, self.epochs + 1):
            if not self.residual:
                self.train_losses.append(train_epoch(self.model, loader, optimizer, pearson_loss))
            else:
                self.model.train()
                total, count = 0.0, 0
                for xb, yb, bb in loader:
                    optimizer.zero_grad()
                    loss = pearson_loss(bb + self.residual * self.model(xb), yb)
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * xb.shape[0]
                    count += xb.shape[0]
                self.train_losses.append(float(total / max(count, 1)))
            if epoch in self.save_epochs:
                self.snapshots[epoch] = copy.deepcopy(self.model.state_dict())
        return self

    def predict(self, queries):
        X = self._query_inputs(queries)
        base = (row_standardise(self.channel.predict_entries(
            list(zip(queries["line"].to_numpy(), queries["target_gene"].to_numpy()))))
            if self.residual else None)
        net = copy.deepcopy(self.model)
        out = []
        for epoch in self.save_epochs:
            net.load_state_dict(self.snapshots[epoch])
            P = predict(net, X)
            out.append(zrow(base + self.residual * P) if self.residual else zrow(P))
        return np.mean(out, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------------------------- runs

VARIANTS = {
    "mlp2": {"kind": "gkrr", "krr": {"beta": 0.3}},
    "mlp2_krr": {},
    "mlp2_nokrr": {"use_krr": False},                      # control: the same code without the in-line channel
    "mlp2_g02": {"krr": {"gamma": 0.2}},
    "mlp2_h2048": {"hidden": 2048},
}


def run_seed(variant, seed, threads=2):
    torch.set_num_threads(threads)
    options = VARIANTS[variant]
    name = f"{variant}/seed_{seed}"
    out = cv.PREDS_DIR / name
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()).get("test"):
        print(f"{name}: exists, skipped")
        return
    started = time.time()
    cv.run_model(name, lambda: KRRMLP(seed=seed, **options), KRRMLP(seed=seed, **options).config(),
                 notes=f"step 4 two-channel network, variant {variant}", log=False)
    print(f"{name}: {(time.time() - started) / 60:.1f} min", flush=True)


def average(variant, n_seeds=10):
    from src.models.a3_mlp import average_seeds
    names = [f"{variant}/seed_{s}" for s in SEEDS[:n_seeds]]
    average_seeds(names, f"{variant}_avg{n_seeds}",
                  {**KRRMLP(**VARIANTS[variant]).config(), "seed": list(SEEDS[:n_seeds]),
                   "ensemble": "mean of row-standardised predictions"})
    cv.score(f"{variant}_avg{n_seeds}")


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif sys.argv[1] == "average":
        average(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
