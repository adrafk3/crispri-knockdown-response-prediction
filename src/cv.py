"""Cross-validation foundation: data, exact metric, test-shaped folds, fold runner, paired comparisons.

    python -m src.cv check-metric                # metric vs docs/assignment/utils.py::mean_pearson
    python -m src.cv make-folds [--force]        # writes cv/folds.csv and prints the fold check
    python -m src.cv check-folds                 # held-out distributions next to the test's
    python -m src.cv score NAME [--repeat R]     # CV (mean and per repeat) and val of preds/NAME
    python -m src.cv compare A B [--repeat R]    # paired difference A - B, gene-level bootstrap SE
    python -m src.cv check-splits                # gene-grouped splits of the OOF rows (for blend weights)

Folds (PROTOCOL.md rule 1). Train genes have already lost 1-3 scored lines to the test, so hiding k lines
per gene cannot reproduce the test. Instead one scored-line entry is hidden per selected gene, and the
genes are chosen so that the held-out entries match the test's per-entry distributions of scored-line
donors, extra-line donors and target line. A hidden entry vanishes completely from its fold: the model
only ever receives the pool (every other train entry, extra lines included).

Model protocol (see run_model):
    model = make_model()
    model.fit(pool)              # pool: Dataset, the only responses the model may see
    P = model.predict(queries)   # queries: DataFrame with id, line, target_gene, target_symbol
                                 # P: (len(queries), 500), scored genes in submission order
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import functools
import hashlib
import importlib.util
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FOLDS_PATH = ROOT / "cv" / "folds.csv"
PREDS_DIR = ROOT / "preds"
EXPERIMENTS_PATH = ROOT / "experiments.csv"
REFERENCE_UTILS = ROOT / "docs" / "assignment" / "utils.py"

SCORED_LINES = ["K562", "RPE1", "Jurkat", "HepG2"]
EXTRA_LINES = ["HCT116", "HEK293T"]
PARTNER = {"K562": "Jurkat", "Jurkat": "K562", "RPE1": "HepG2", "HepG2": "RPE1"}
META_COLS = ["id", "line", "target_gene", "target_symbol", "n_cells", "fold", "extra_line"]
QUERY_COLS = ["id", "line", "target_gene", "target_symbol"]
FOLD_COLS = ["repeat", "fold", "row", "id", "line", "target_gene",
             "n_scored_donors", "n_extra_donors", "hidden_lines", "partner_donor"]
EXPERIMENT_COLS = ["date", "model", "config", "cv", "cv_rep0", "cv_rep1", "val", "public", "folds", "notes"]
SEED = 8245
N_FOLDS = 5
N_REPEATS = 2
N_BOOT = 2000


# ----------------------------------------------------------------------------------------------- data

@dataclass(frozen=True)
class Dataset:
    """Entries and their responses. A model's fit() receives one restricted to its pool."""
    meta: pd.DataFrame        # id, line, target_gene, target_symbol, n_cells, extra_line
    R: np.ndarray             # (n, 6546) float32 responses of all measured genes, NaN where missing
    genes: list               # the measured genes, columns of R
    scored_genes: list        # the 500 scored genes, in submission order
    scored_idx: np.ndarray    # positions of scored_genes in genes
    baseline: pd.DataFrame    # control expression (CP10K), one row per line, columns = genes

    def __len__(self):
        return len(self.meta)

    @property
    def Y(self):
        """Responses of the scored genes, (n, 500); NaN for the knocked-down gene."""
        return self.R[:, self.scored_idx]

    def subset(self, rows):
        """The entries at `rows`, in their original order (copies)."""
        rows = np.sort(np.asarray(rows, dtype=int))
        return Dataset(self.meta.iloc[rows].reset_index(drop=True), self.R[rows], self.genes,
                       self.scored_genes, self.scored_idx, self.baseline)


@dataclass(frozen=True)
class Competition:
    train: Dataset            # all released entries
    fold: np.ndarray          # the provided split of train: "train" or "val"
    test: pd.DataFrame        # the entries to predict (QUERY_COLS), in sample-submission order


@functools.lru_cache(maxsize=1)
def load_data() -> Competition:
    """Load the competition files once and check their layout."""
    genes_table = pd.read_csv(DATA_DIR / "genes.csv")
    genes = genes_table["gene_id"].tolist()
    scored_genes = genes_table.loc[genes_table["scored"], "gene_id"].tolist()
    table = pd.read_parquet(DATA_DIR / "train.parquet")
    if [c for c in table.columns if c not in META_COLS] != genes:
        raise ValueError("train.parquet gene columns differ from genes.csv")
    meta = table[META_COLS].reset_index(drop=True)
    R = table[genes].to_numpy(dtype=np.float32)
    del table
    R.flags.writeable = False  # the shared copy; models get subsets
    sample_path = DATA_DIR / "sample_submission.csv"
    if pd.read_csv(sample_path, nrows=0).columns.tolist() != ["id"] + scored_genes:
        raise ValueError("sample_submission columns differ from the scored genes of genes.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")[QUERY_COLS]
    if not np.array_equal(test["id"].to_numpy(), pd.read_csv(sample_path, usecols=["id"])["id"].to_numpy()):
        raise ValueError("test.csv ids are not in sample_submission order")
    train_keys = set(zip(meta["line"], meta["target_gene"]))
    if meta["id"].duplicated().any() or len(train_keys) != len(meta):
        raise ValueError("duplicate train entries")
    if any(key in train_keys for key in zip(test["line"], test["target_gene"])):
        raise ValueError("a test entry is also in train")
    baseline = pd.read_csv(DATA_DIR / "baseline_expression.csv", index_col="line")[genes]
    position = {gene: i for i, gene in enumerate(genes)}
    scored_idx = np.array([position[gene] for gene in scored_genes])
    train = Dataset(meta.drop(columns="fold"), R, genes, scored_genes, scored_idx, baseline)
    return Competition(train, meta["fold"].to_numpy(), test)


def queries_of(meta, rows=None):
    """What a model may know about the entries to predict: the columns of test.csv only."""
    table = meta if rows is None else meta.iloc[np.asarray(rows)]
    return table[QUERY_COLS].reset_index(drop=True)


# --------------------------------------------------------------------------------------------- metric

def row_pearson(P, Y):
    """Per-entry score: Pearson between P[i] and Y[i] over the genes where Y is not NaN (the knocked-down
    gene is NaN); a row with zero variance scores 0. Same formula as docs/assignment/utils.py::mean_pearson,
    before its mean over rows."""
    P = np.asarray(P, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mask = ~np.isnan(Y)
    n = mask.sum(axis=1)
    P = np.where(mask, P, 0.0)
    Y = np.where(mask, Y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(mask, P - (P.sum(axis=1) / n)[:, None], 0.0)
        Y = np.where(mask, Y - (Y.sum(axis=1) / n)[:, None], 0.0)
        denominator = np.sqrt((P * P).sum(axis=1) * (Y * Y).sum(axis=1))
        r = (P * Y).sum(axis=1) / denominator
    return np.where(denominator > 0, r, 0.0)


def mean_pearson(P, Y):
    """Competition metric: mean over entries of row_pearson."""
    return float(np.mean(row_pearson(P, Y)))


def _reference_mean_pearson():
    spec = importlib.util.spec_from_file_location("assignment_utils", REFERENCE_UTILS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.mean_pearson


def check_metric(seed=SEED, tolerance=1e-12):
    """Compare mean_pearson and row_pearson with the reference on random data."""
    reference = _reference_mean_pearson()
    rng = np.random.default_rng(seed)
    n, g = 300, 500
    Y0 = rng.normal(size=(n, g))
    P0 = 0.4 * Y0 + rng.normal(size=(n, g))

    def knocked_down(Y):  # one NaN per row, like the knocked-down gene's own column
        Y = Y.copy()
        Y[np.arange(n), rng.integers(0, g, n)] = np.nan
        return Y

    def random_nans(Y, rate=0.1):
        Y = Y.copy()
        Y[rng.random(Y.shape) < rate] = np.nan
        return Y

    def degenerate(P, Y):  # constant predictions, constant truth, a single observed gene, nothing observed
        P, Y = P.copy(), Y.copy()
        P[:20] = 3.0
        Y[20:40] = np.where(np.isnan(Y[20:40]), np.nan, 1.5)
        Y[40, 1:] = np.nan
        Y[41, :] = np.nan
        return P, Y

    scale = 10.0 ** rng.uniform(-3, 3, size=(n, 1))
    cases = [
        ("no NaN", P0, Y0),
        ("one NaN per row (knocked-down gene)", P0, knocked_down(Y0)),
        ("+ 10% random NaN", P0, random_nans(knocked_down(Y0))),
        ("constant / single / empty rows", *degenerate(P0, knocked_down(Y0))),
        ("float32 inputs", P0.astype(np.float32), knocked_down(Y0).astype(np.float32)),
        ("rows rescaled 1e-3..1e3 and shifted", P0 * scale + 7.0, knocked_down(Y0) * scale - 2.0),
        ("independent noise", rng.normal(size=(n, g)), random_nans(Y0, 0.3)),
    ]
    worst = 0.0
    print(f"{'case':<40} {'ours':>10} {'reference':>10} {'max |diff| (mean, rows)':>24}")
    with np.errstate(all="ignore"):
        for label, P, Y in cases:
            ours, ref = mean_pearson(P, Y), reference(P, Y)
            rows_ref = np.array([reference(P[i:i + 1], Y[i:i + 1]) for i in range(n)])
            diff = max(abs(ours - ref), float(np.max(np.abs(row_pearson(P, Y) - rows_ref))))
            worst = max(worst, diff)
            print(f"{label:<40} {ours:>10.6f} {ref:>10.6f} {diff:>24.1e}")
    Y = knocked_down(Y0)
    base = mean_pearson(P0, Y)
    shifted = mean_pearson(P0 * scale + 3.0, Y)
    flipped = mean_pearson(-P0, Y)
    print(f"pattern only: positive rescaling changes the score by {abs(shifted - base):.1e}; "
          f"negation gives {flipped:+.6f} vs {base:+.6f}")
    if worst > tolerance or abs(shifted - base) > 1e-9 or abs(flipped + base) > 1e-12:
        raise AssertionError(f"metric mismatch: max |diff| {worst:.2e}")
    print(f"OK: metric matches the reference (max |diff| {worst:.1e} <= {tolerance:.0e})")


# ---------------------------------------------------------------------------------------------- folds

def gene_counts(meta):
    """Per knocked-down gene: m = scored-line entries and e = extra-line entries in `meta`."""
    scored = meta["line"].isin(SCORED_LINES).to_numpy()
    m = meta.loc[scored].groupby("target_gene").size()
    e = meta.loc[~scored].groupby("target_gene").size().reindex(m.index, fill_value=0)
    return m, e


def donor_stats(queries, pool_keys):
    """For each query (line, gene): scored-line donors, extra-line donors and whether the partner line
    (K562<->Jurkat, RPE1<->HepG2) is a donor, given the (line, gene) pairs of the pool."""
    scored, extra, partner = [], [], []
    for line, gene in zip(queries["line"], queries["target_gene"]):
        scored.append(sum((other, gene) in pool_keys for other in SCORED_LINES if other != line))
        extra.append(sum((other, gene) in pool_keys for other in EXTRA_LINES))
        partner.append((PARTNER[line], gene) in pool_keys)
    return np.array(scored), np.array(extra), np.array(partner)


def _largest_remainder(weights, total):
    """Integers proportional to `weights` (a Series) that sum to `total`."""
    raw = weights / weights.sum() * total
    out = np.floor(raw).astype(int)
    short = int(round(total)) - int(out.sum())
    if short:
        out.iloc[np.argsort(-(raw - out).to_numpy(), kind="stable")[:short]] += 1
    return out


def make_folds(comp, seed=SEED, n_folds=N_FOLDS, n_repeats=N_REPEATS):
    """Test-shaped folds: one hidden scored-line entry per selected gene (PROTOCOL.md rule 1).

    A gene with m scored train lines leaves d = m - 1 scored donors when one of them is hidden. Per repeat,
    the number of held-out entries per (d, extra donors) cell follows the test's per-entry joint
    distribution, scaled so that the scarcest stratum (3 donors: only genes with 4 train lines) is used in
    full. Genes are cycled through in a fixed random order, so the second repeat uses first the genes the
    first one skipped. Within each d, the share of entries whose partner line (the closest one) is a donor
    also follows the test: for 1 donor by choosing genes whose two train lines are partners at the test's
    rate, for 2 donors by hiding the partner of the gene's test-hidden line at the test's rate. The hidden
    line balances the four target lines and, in later repeats, avoids lines the gene already hid. Folds
    are dealt round-robin within (d, extra, line), so every fold has the same mix.
    """
    meta = comp.train.meta
    rng = np.random.default_rng(seed)
    m, e = gene_counts(meta)
    row_of = {key: i for i, key in enumerate(zip(meta["line"], meta["target_gene"]))}
    train_lines = {gene: [line for line in SCORED_LINES if (line, gene) in row_of] for gene in m.index}

    test_d, test_x, test_partner = donor_stats(comp.test, row_of)
    partner_share = pd.Series(test_partner).groupby(test_d).mean()   # per number of scored donors
    joint = pd.crosstab(test_d, test_x, normalize=True)   # index: scored donors, columns: extra donors
    p_d, p_x = joint.sum(axis=1), joint.sum(axis=0)
    cells = {(d, x): np.array(sorted(m.index[(m == d + 1) & (e == x)]))
             for d in joint.index for x in joint.columns}
    supply = {d: sum(len(cells[d, x]) for x in joint.columns) for d in joint.index}
    binding = min(joint.index, key=lambda d: supply[d] / p_d[d])
    n_total = supply[binding] / p_d[binding]
    n_d = {d: supply[d] if d == binding else int(round(n_total * p_d[d])) for d in joint.index}

    counts = {}
    for d in joint.index:
        per_x = (pd.Series({x: len(cells[d, x]) for x in joint.columns}) if d == binding
                 else _largest_remainder(joint.loc[d], n_d[d]))
        counts.update({(d, x): int(per_x[x]) for x in joint.columns})
    # The binding stratum is used in full, so its extra-donor mix is fixed: make up the difference in the
    # other strata, moving one entry at a time where it costs their own (d, extra) match the least.
    target_x = _largest_remainder(p_x, sum(n_d.values()))
    adjustable = [d for d in joint.index if d != binding]
    for _ in range(10_000):
        gap = target_x - pd.Series({x: sum(counts[d, x] for d in joint.index) for x in joint.columns})
        if (gap == 0).all():
            break
        need, spare = gap.idxmax(), gap.idxmin()
        options = [d for d in adjustable if counts[d, spare] > 0 and counts[d, need] < len(cells[d, need])]
        if not options:
            break

        def excess(d):
            cond = joint.loc[d] / p_d[d]
            return (counts[d, spare] - n_d[d] * cond[spare]) - (counts[d, need] - n_d[d] * cond[need])

        d = max(options, key=excess)
        counts[d, spare] -= 1
        counts[d, need] += 1
    for key, k in counts.items():
        if k > len(cells[key]):
            raise ValueError(f"not enough genes for cell {key}: need {k}, have {len(cells[key])}")

    # Gene lists, permuted once. With 1 donor, whether that donor is the partner of the hidden line is a
    # property of the gene (are its two train lines partners?), so those cells are split by it.
    order = {}
    for (d, x), genes in sorted(cells.items()):
        if d == 1:
            pair = np.array([PARTNER[train_lines[g][0]] == train_lines[g][1] for g in genes], dtype=bool)
            order[d, x, True] = rng.permutation(genes[pair])
            order[d, x, False] = rng.permutation(genes[~pair])
        else:
            order[d, x, None] = rng.permutation(genes)

    def take(key, k, r):
        genes = order[key]
        if k > len(genes):
            raise ValueError(f"not enough genes for {key}: need {k}, have {len(genes)}")
        return list(genes[(r * k + np.arange(k)) % len(genes)]) if k else []

    hidden_before = defaultdict(set)
    parts = []
    for r in range(n_repeats):
        entries = []
        for d in sorted(joint.index):
            chosen = []
            for x in sorted(joint.columns):
                k = counts[d, x]
                if d == 1:
                    k_pair = int(round(k * partner_share[1]))
                    chosen += take((d, x, True), k_pair, r) + take((d, x, False), k - k_pair, r)
                else:
                    chosen += take((d, x, None), k, r)
            allowed = {gene: list(train_lines[gene]) for gene in chosen}
            if d == 2:
                # Hiding the partner of the gene's test-hidden line leaves no partner donor: do it for the
                # test's share of entries, preferring genes that have not hidden that line already.
                blocked = {g: PARTNER[next(l for l in SCORED_LINES if l not in train_lines[g])] for g in chosen}
                fresh = [g for g in chosen if blocked[g] not in hidden_before[g]]
                stale = [g for g in chosen if blocked[g] in hidden_before[g]]
                ranked = list(rng.permutation(fresh)) + list(rng.permutation(stale))
                without = set(ranked[:int(round(len(chosen) * (1 - partner_share[2])))])
                for g in chosen:
                    allowed[g] = [blocked[g]] if g in without else [l for l in train_lines[g] if l != blocked[g]]
            per_line = dict.fromkeys(SCORED_LINES, 0)
            sequence = sorted(rng.permutation(len(chosen)), key=lambda i: len(allowed[chosen[i]]))
            for i in sequence:  # most constrained genes first, then line balancing has room
                gene = chosen[i]
                options = [l for l in allowed[gene] if l not in hidden_before[gene]] or allowed[gene]
                fewest = min(per_line[l] for l in options)
                best = [l for l in options if per_line[l] == fewest]
                line = best[rng.integers(len(best))]
                per_line[line] += 1
                entries.append((gene, line, d, int(e[gene])))
        for gene, line, _, _ in entries:
            hidden_before[gene].add(line)
        part = pd.DataFrame(entries, columns=["target_gene", "line", "d", "x"])
        part["key"] = rng.random(len(part))
        part = part.sort_values(["d", "x", "line", "key"], kind="stable").reset_index(drop=True)
        part["fold"] = np.arange(len(part)) % n_folds
        part["repeat"] = r
        parts.append(part)
    folds = pd.concat(parts, ignore_index=True)
    folds["row"] = [row_of[key] for key in zip(folds["line"], folds["target_gene"])]
    folds["id"] = meta["id"].to_numpy()[folds["row"]]

    # Donor counts from each fold's actual pool (all train entries except that fold's hidden ones).
    for (r, f), part in folds.groupby(["repeat", "fold"]):
        pool_keys = set(row_of) - set(zip(part["line"], part["target_gene"]))
        d, x, partner = donor_stats(part, pool_keys)
        folds.loc[part.index, "n_scored_donors"] = d
        folds.loc[part.index, "n_extra_donors"] = x
        folds.loc[part.index, "partner_donor"] = partner
    folds = folds.astype({"n_scored_donors": int, "n_extra_donors": int, "partner_donor": bool})
    if not ((folds["n_scored_donors"] == folds["d"]) & (folds["n_extra_donors"] == folds["x"])).all():
        raise AssertionError("donor counts in the fold pools differ from the design")
    folds["hidden_lines"] = len(SCORED_LINES) - folds["n_scored_donors"]
    folds = folds.sort_values(["repeat", "fold", "row"]).reset_index(drop=True)[FOLD_COLS]
    validate_folds(comp, folds)
    return folds


def validate_folds(comp, folds):
    """Checks that hold for any valid fold file."""
    meta = comp.train.meta
    rows = folds["row"].to_numpy()
    if not np.array_equal(meta["id"].to_numpy()[rows], folds["id"].to_numpy()):
        raise AssertionError("fold ids do not match train.parquet rows")
    if not meta["line"].iloc[rows].isin(SCORED_LINES).all():
        raise AssertionError("a hidden entry is not in a scored line")
    if folds.duplicated(["repeat", "target_gene"]).any():
        raise AssertionError("a gene is hidden more than once in a repeat")
    all_keys = set(zip(meta["line"], meta["target_gene"]))
    for (r, f), part in folds.groupby(["repeat", "fold"]):
        pool_keys = all_keys - set(zip(part["line"], part["target_gene"]))
        d, x, partner = donor_stats(part, pool_keys)
        if not (np.array_equal(d, part["n_scored_donors"]) and np.array_equal(x, part["n_extra_donors"])
                and np.array_equal(partner, part["partner_donor"])):
            raise AssertionError(f"repeat {r} fold {f}: donor counts differ from the pool")
        if d.min() < 1:
            raise AssertionError(f"repeat {r} fold {f}: an entry has no scored-line donor")


def folds_hash(path=FOLDS_PATH):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:10]


def load_folds(comp=None):
    comp = comp or load_data()
    if not FOLDS_PATH.exists():
        raise FileNotFoundError("cv/folds.csv is missing: run `python -m src.cv make-folds`")
    folds = pd.read_csv(FOLDS_PATH)
    if folds.columns.tolist() != FOLD_COLS:
        raise ValueError("cv/folds.csv has unexpected columns")
    rows = folds["row"].to_numpy()
    if not np.array_equal(comp.train.meta["id"].to_numpy()[rows], folds["id"].to_numpy()):
        raise ValueError("cv/folds.csv ids do not match train.parquet rows")
    return folds


def _shares(values, levels):
    values = np.asarray(values)
    return "/".join(f"{100 * np.mean(values == level):4.1f}" for level in levels)


def fold_report(comp, folds):
    """Print the held-out entries' distributions next to the test's (and the provided val fold's)."""
    meta = comp.train.meta
    all_keys = set(zip(meta["line"], meta["target_gene"]))
    test_d, test_x, test_p = donor_stats(comp.test, all_keys)
    val_rows = np.flatnonzero(comp.fold == "val")
    train_fold = meta.iloc[np.flatnonzero(comp.fold == "train")]
    val_meta = meta.iloc[val_rows]
    val_d, val_x, val_p = donor_stats(val_meta, set(zip(train_fold["line"], train_fold["target_gene"])))

    def row(label, d, x, lines, partner):
        print(f"{label:<14}{len(d):>6}   {_shares(d, (1, 2, 3)):<16} {_shares(x, (0, 1, 2)):<16} "
              f"{_shares(lines, SCORED_LINES):<24} {100 * np.mean(partner):>6.1f}")

    print("Held-out entries vs test: per-entry shares (%)")
    print(f"{'':<14}{'n':>6}   {'donors 1/2/3':<16} {'extra 0/1/2':<16} {'K562/RPE1/Jurkat/HepG2':<24} {'partner':>7}")
    for r, rep in folds.groupby("repeat"):
        for f, part in rep.groupby("fold"):
            row(f"rep {r} fold {f}", part["n_scored_donors"], part["n_extra_donors"], part["line"],
                part["partner_donor"])
        row(f"rep {r} all", rep["n_scored_donors"], rep["n_extra_donors"], rep["line"], rep["partner_donor"])
        print()
    row("CV all", folds["n_scored_donors"], folds["n_extra_donors"], folds["line"], folds["partner_donor"])
    row("test", test_d, test_x, comp.test["line"], test_p)
    row("val (given)", val_d, val_x, val_meta["line"], val_p)
    print("donors = scored-line donors left in the pool (hidden scored lines = 4 - donors = 3/2/1); "
          "extra = HCT116/HEK293T donors;\npartner = the closest line (K562<->Jurkat, RPE1<->HepG2) is a donor. "
          "val (given) uses the provided train fold as its pool.\n")

    test_h = comp.test.groupby("target_gene").size()
    print(f"Per gene, hidden scored lines 1/2/3 (%): test {_shares(test_h, (1, 2, 3))} "
          f"({len(test_h)} genes) | CV {_shares(folds['hidden_lines'], (1, 2, 3))} ({len(folds)} gene-repeats)")
    print("  A test gene hidden in h lines contributes h entries; a CV gene contributes one. Per-gene and "
          "per-entry\n  shares cannot both match; the metric averages over entries, so the entries match.\n")

    print("Joint donors x extra (% of entries): CV | test")
    for d in (1, 2, 3):
        cells = [f"{100 * np.mean((folds['n_scored_donors'] == d) & (folds['n_extra_donors'] == x)):4.1f} | "
                 f"{100 * np.mean((test_d == d) & (test_x == x)):4.1f}" for x in (0, 1, 2)]
        print(f"  donors {d}:  " + "    ".join(f"extra {x}: {c}" for x, c in zip((0, 1, 2), cells)))
    cv_share = folds.groupby("n_scored_donors")["partner_donor"].mean()
    test_share = pd.Series(test_p).groupby(test_d).mean()
    print("Partner donor share by scored donors 1/2/3 (%): CV "
          + "/".join(f"{100 * cv_share[d]:.1f}" for d in (1, 2, 3)) + " | test "
          + "/".join(f"{100 * test_share[d]:.1f}" for d in (1, 2, 3)))
    genes_3 = folds.loc[folds["n_scored_donors"] == 3, "target_gene"].nunique()
    print(f"\nAll 3-donor entries come from the same {genes_3} genes (the only ones with 4 train lines); "
          f"each repeat hides a different line of them.")


# ------------------------------------------------------------------------------ gene-grouped splitter

def gene_groups(folds, n_splits=N_FOLDS, seed=SEED):
    """One group per knocked-down gene of `folds` (PROTOCOL.md rule 3). Genes recur across repeats (all
    3-donor genes are in both), so anything fitted on OOF rows (blend weights, meta-models) is validated
    across gene groups, never across rows. Genes are stratified by the donor stratum of their first row,
    shuffled with `seed` and dealt round-robin. Returns an int array over the rows of `folds`."""
    first = folds.drop_duplicates("target_gene").set_index("target_gene")["n_scored_donors"]
    rng = np.random.default_rng(seed)
    group_of = {}
    for d in sorted(first.unique()):
        genes = np.sort(first.index[first == d].to_numpy())
        for i, gene in enumerate(rng.permutation(genes)):
            group_of[gene] = i % n_splits
    return folds["target_gene"].map(group_of).to_numpy()


def gene_splits(folds, n_splits=N_FOLDS, seed=SEED):
    """(train_idx, test_idx) over the rows of `folds`; all rows of a gene (both repeats) are on one side."""
    groups = gene_groups(folds, n_splits, seed)
    genes = folds["target_gene"].to_numpy()
    held = np.zeros(len(folds), dtype=int)
    for k in range(n_splits):
        test_idx, train_idx = np.flatnonzero(groups == k), np.flatnonzero(groups != k)
        if set(genes[test_idx]) & set(genes[train_idx]):
            raise AssertionError(f"split {k}: a gene is on both sides")
        held[test_idx] += 1
        yield train_idx, test_idx
    if not (held == 1).all():
        raise AssertionError("a row is not held out exactly once")


def check_splits(n_splits=N_FOLDS, seed=SEED):
    folds = load_folds()
    print(f"Gene-grouped splits over {len(folds)} OOF rows, {folds['target_gene'].nunique()} genes")
    print(f"{'split':<7}{'rows':>6}{'genes':>7}   {'donors 1/2/3 (%)':<18}{'rep0/rep1 rows':>15}")
    for k, (_, test_idx) in enumerate(gene_splits(folds, n_splits, seed)):
        part = folds.iloc[test_idx]
        reps = part["repeat"].value_counts().reindex([0, 1], fill_value=0)
        print(f"{k:<7}{len(part):>6}{part['target_gene'].nunique():>7}   "
              f"{_shares(part['n_scored_donors'], (1, 2, 3)):<18}{reps[0]:>7}/{reps[1]:<7}")
    print("OK: no gene on both sides; every row held out exactly once")


# --------------------------------------------------------------------------------------------- runner

def _fit_predict(make_model, train, pool_rows, query_meta, label):
    """Fit a fresh model on the pool only and predict the queries; checks isolation and the output."""
    pool = train.subset(pool_rows)
    queries = queries_of(query_meta)
    pool_keys = set(zip(pool.meta["line"], pool.meta["target_gene"]))
    if len(pool) != len(np.unique(pool_rows)) or any(k in pool_keys for k in zip(queries["line"],
                                                                                    queries["target_gene"])):
        raise RuntimeError(f"{label}: a query entry is in the pool")
    started = time.time()
    model = make_model()
    model.fit(pool)
    P = np.asarray(model.predict(queries), dtype=np.float32)
    if P.shape != (len(queries), len(train.scored_genes)):
        raise ValueError(f"{label}: predictions have shape {P.shape}")
    if not np.isfinite(P).all():
        raise ValueError(f"{label}: non-finite predictions")
    n_constant = int((np.ptp(P, axis=1) == 0).sum())
    print(f"  {label:<14} pool {len(pool):>5}  queries {len(queries):>5}  constant rows {n_constant}  "
          f"{time.time() - started:6.1f}s", flush=True)
    return P, n_constant, model


def run_model(name, make_model, config, public=None, notes="", repeats=None, fit_val=True, fit_test=True,
              compare_with=None, check=None, log=True):
    """Out-of-fold, val and test predictions of a model, written to preds/<name>/.

    CV: for each (repeat, fold) in `repeats` (default all), fit on every train entry except the fold's
    hidden ones and predict those. Val: fit on the provided train fold, predict the val fold. Test: fit on
    all train entries, predict test.csv. `check(scores, test_model)` may return a string added to the notes
    (e.g. a port check). The run is appended to experiments.csv. Returns (scores, test_model).
    """
    comp = load_data()
    folds = load_folds(comp)
    train = comp.train
    n_train = len(train)
    repeats = sorted(int(r) for r in (folds["repeat"].unique() if repeats is None else repeats))
    out_dir = PREDS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"{name}: repeats {repeats}, val {fit_val}, test {fit_test}", flush=True)

    oof = np.full((len(folds), len(train.scored_genes)), np.nan, dtype=np.float32)
    constant = {}
    for (r, f), part in folds.groupby(["repeat", "fold"], sort=True):
        if r not in repeats:
            continue
        hidden = part["row"].to_numpy()
        pool_rows = np.setdiff1d(np.arange(n_train), hidden)
        if len(pool_rows) != n_train - len(hidden):
            raise RuntimeError("hidden rows are not unique")
        P, constant[f"rep{r}_fold{f}"], _ = _fit_predict(make_model, train, pool_rows,
                                                         train.meta.iloc[hidden], f"rep {r} fold {f}")
        oof[part.index.to_numpy()] = P
    np.save(out_dir / "oof.npy", oof)

    test_model = None
    if fit_val:
        val_rows = np.flatnonzero(comp.fold == "val")
        P, constant["val"], _ = _fit_predict(make_model, train, np.flatnonzero(comp.fold == "train"),
                                             train.meta.iloc[val_rows], "val")
        np.save(out_dir / "val.npy", P)
    if fit_test:
        P, constant["test"], test_model = _fit_predict(make_model, train, np.arange(n_train), comp.test, "test")
        if constant["test"]:
            raise ValueError(f"{constant['test']} constant test rows: fall back to the donor mean")
        np.save(out_dir / "test.npy", P)

    seconds = time.time() - started
    (out_dir / "config.json").write_text(json.dumps({
        "model": name, "config": config, "folds": folds_hash(), "repeats": [int(r) for r in repeats],
        "val": fit_val, "test": fit_test, "constant_rows": constant, "seconds": round(seconds, 1),
        "date": dt.date.today().isoformat()}, indent=2))
    print(f"{name}: done in {seconds / 60:.1f} min\n", flush=True)

    scores = score(name)
    extra_notes = [notes]
    if compare_with is not None:
        c = compare(name, compare_with)["CV all"]
        extra_notes.append(f"vs {compare_with}: {c['diff']:+.4f} ± {c['se']:.4f} (gene bootstrap)")
    if check is not None:
        extra_notes.append(check(scores, test_model))
    if any(constant.values()):
        extra_notes.append(f"constant rows {constant}")
    if log:
        log_experiment(name, config, scores, public, "; ".join(n for n in extra_notes if n), repeats)
    return scores, test_model


def log_experiment(name, config, scores, public=None, notes="", repeats=None):
    """Append one run to experiments.csv (PROTOCOL.md rule 4)."""
    def fmt(value):
        return "" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.5f}"

    if repeats is not None and len(repeats) < N_REPEATS:
        notes = f"repeats {list(map(int, repeats))} only; {notes}" if notes else f"repeats {list(map(int, repeats))} only"
    row = {"date": dt.date.today().isoformat(), "model": name,
           "config": json.dumps(config, separators=(",", ":"), sort_keys=True),
           "cv": fmt(scores.get("cv")), "cv_rep0": fmt(scores.get("cv_rep0")), "cv_rep1": fmt(scores.get("cv_rep1")),
           "val": fmt(scores.get("val")), "public": fmt(public), "folds": folds_hash(), "notes": notes}
    new = not EXPERIMENTS_PATH.exists()
    with EXPERIMENTS_PATH.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT_COLS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(f"logged {name} in experiments.csv")


# ------------------------------------------------------------------------------- scores and comparisons

def _oof_rows(name, comp, folds, repeat=None):
    """Per-entry scores of preds/<name>/oof.npy (NaN where the model has no prediction)."""
    config = json.loads((PREDS_DIR / name / "config.json").read_text())
    if config["folds"] != folds_hash():
        raise ValueError(f"{name} was run on another cv/folds.csv: re-run it")
    P = np.load(PREDS_DIR / name / "oof.npy")
    if P.shape[0] != len(folds):
        raise ValueError(f"{name}: oof.npy does not match cv/folds.csv")
    has = np.isfinite(P).all(axis=1)
    if repeat is not None:
        has &= folds["repeat"].to_numpy() == repeat
    r = np.full(len(folds), np.nan)
    r[has] = row_pearson(P[has], comp.train.Y[folds["row"].to_numpy()[has]])
    return r


def _val_rows(name, comp):
    path = PREDS_DIR / name / "val.npy"
    if not path.exists():
        return None
    return row_pearson(np.load(path), comp.train.Y[np.flatnonzero(comp.fold == "val")])


def score(name, repeat=None, verbose=True):
    """Mean CV, CV of each repeat, per-fold range, by scored donors and by line, and val."""
    comp = load_data()
    folds = load_folds(comp)
    r = _oof_rows(name, comp, folds, repeat)
    ok = ~np.isnan(r)
    out = {"cv": float(r[ok].mean()) if ok.any() else np.nan}
    for rep in sorted(folds["repeat"].unique()):
        sel = ok & (folds["repeat"].to_numpy() == rep)
        out[f"cv_rep{rep}"] = float(r[sel].mean()) if sel.any() else None
    per_fold = pd.Series(r[ok]).groupby([folds["repeat"].to_numpy()[ok], folds["fold"].to_numpy()[ok]]).mean()
    out["fold_min"], out["fold_max"] = float(per_fold.min()), float(per_fold.max())
    out["by_donors"] = {int(d): float(r[ok & (folds["n_scored_donors"].to_numpy() == d)].mean()) for d in (1, 2, 3)}
    out["by_line"] = {line: float(r[ok & (folds["line"].to_numpy() == line)].mean()) for line in SCORED_LINES}
    val = _val_rows(name, comp)
    out["val"] = float(val.mean()) if val is not None else None
    if verbose:
        reps = ", ".join(f"rep{k[6:]} {v:.4f}" for k, v in out.items() if k.startswith("cv_rep") and v is not None)
        print(f"{name}: CV {out['cv']:.4f} ({reps}; folds {out['fold_min']:.4f}-{out['fold_max']:.4f}, "
              f"{ok.sum()} entries)" + (f" | val {out['val']:.4f}" if out["val"] is not None else ""))
        print("  by scored donors 1/2/3: " + "/".join(f"{v:.4f}" for v in out["by_donors"].values())
              + "   by line K562/RPE1/Jurkat/HepG2: " + "/".join(f"{v:.4f}" for v in out["by_line"].values()))
    return out


def gene_bootstrap(diff, genes, n_boot=N_BOOT, seed=SEED):
    """Mean of `diff` and its SE when genes (not rows) are resampled; a gene's rows stay together."""
    diff = np.asarray(diff, dtype=np.float64)
    codes, _ = pd.factorize(np.asarray(genes))
    sums = np.bincount(codes, weights=diff)
    counts = np.bincount(codes).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(diff.mean()), float(boot.std(ddof=1))


def compare(a, b, repeat=None, verbose=True):
    """Paired difference a - b on the same rows, with a gene-level bootstrap SE.
    A difference counts as real only if it is larger than 2 SE."""
    comp = load_data()
    folds = load_folds(comp)
    ra, rb = _oof_rows(a, comp, folds, repeat), _oof_rows(b, comp, folds, repeat)
    both = ~np.isnan(ra) & ~np.isnan(rb)
    genes = folds["target_gene"].to_numpy()
    results = {}

    def paired(label, diff, gene_ids):
        mean, se = gene_bootstrap(diff, gene_ids)
        results[label] = {"diff": mean, "se": se, "z": mean / se if se > 0 else np.inf, "n": len(diff),
                          "real": abs(mean) > 2 * se}

    if repeat is None:
        paired("CV all", ra[both] - rb[both], genes[both])
    for rep in sorted(folds["repeat"].unique()):
        sel = both & (folds["repeat"].to_numpy() == rep)
        if sel.any():
            paired(f"CV rep{rep}", ra[sel] - rb[sel], genes[sel])
    va, vb = _val_rows(a, comp), _val_rows(b, comp)
    if va is not None and vb is not None:
        paired("val", va - vb, comp.train.meta["target_gene"].to_numpy()[comp.fold == "val"])
    if verbose:
        print(f"{a} - {b}: paired difference, gene-level bootstrap SE (B={N_BOOT}); real if > 2 SE")
        for label, res in results.items():
            print(f"  {label:<8} {res['diff']:+.4f} ± {res['se']:.4f}  ({res['z']:+.1f} SE, {res['n']} entries)  "
                  f"{'real' if res['real'] else 'not clear'}")
    return results


def compare_to_csv(P, path):
    """Agreement between test predictions P (test.csv order) and a submission file."""
    comp = load_data()
    sub = pd.read_csv(path).set_index("id").loc[comp.test["id"], comp.train.scored_genes]
    S = sub.to_numpy(dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    r = row_pearson(P, S)
    return {"mean_row_pearson": float(r.mean()), "min_row_pearson": float(r.min()),
            "max_abs_diff": float(np.max(np.abs(P - S)))}


# ------------------------------------------------------------------------------------------------ CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-metric")
    make = commands.add_parser("make-folds")
    make.add_argument("--force", action="store_true", help="overwrite a different cv/folds.csv")
    commands.add_parser("check-folds")
    commands.add_parser("check-splits")
    sc = commands.add_parser("score")
    sc.add_argument("name")
    sc.add_argument("--repeat", type=int)
    cp = commands.add_parser("compare")
    cp.add_argument("a")
    cp.add_argument("b")
    cp.add_argument("--repeat", type=int)
    args = parser.parse_args(argv)

    if args.command == "check-metric":
        check_metric()
    elif args.command == "make-folds":
        comp = load_data()
        folds = make_folds(comp)
        text = folds.to_csv(index=False)
        if FOLDS_PATH.exists() and FOLDS_PATH.read_text() != text and not args.force:
            raise SystemExit("cv/folds.csv exists and differs; predictions in preds/ refer to it. "
                             "Use --force to overwrite.")
        FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        FOLDS_PATH.write_text(text)
        print(f"wrote {FOLDS_PATH.relative_to(ROOT)}: {len(folds)} held-out entries, hash {folds_hash()}\n")
        fold_report(comp, folds)
    elif args.command == "check-folds":
        comp = load_data()
        folds = load_folds(comp)
        validate_folds(comp, folds)
        fold_report(comp, folds)
    elif args.command == "check-splits":
        check_splits()
    elif args.command == "score":
        score(args.name, args.repeat)
    elif args.command == "compare":
        compare(args.a, args.b, args.repeat)


if __name__ == "__main__":
    main()
