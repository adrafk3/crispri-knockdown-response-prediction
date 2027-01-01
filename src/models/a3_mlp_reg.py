"""Step 3a (docs/strategy.md §6): regularisation pass on the A3 MLP, then seed scaling.

    python -m src.models.a3_mlp_reg grid --dropout D --seed S   # 60 epochs, OOF saved at epochs 16-60
    python -m src.models.a3_mlp_reg grid-all                    # the 9 runs, d 0.2 / seed 8245 first
    python -m src.models.a3_mlp_reg check                       # plumbing check on the d 0.2 runs
    python -m src.models.a3_mlp_reg select                      # the pre-registered selection

Grid runs: a custom loop over cv.load_folds that reuses cv._fit_predict (isolation, finiteness, constant
rows). Per-epoch OOF predictions are row-standardised, then stored in float16 under
preds/a3_mlp_reg/grid/d{020,035,050}/seed_{S}/oof_epochs.npy, shape (45, n_oof, 500), epochs 16..60.
Nothing here is logged in experiments.csv (PROTOCOL.md rule 4): results go to selection.json and the report.
"""

import argparse
import json
import sys
import time

import numpy as np

from src import cv
from src.blend import zrow
from src.models.a3_mlp import A3MLP, CONFIG, NAME as BASE_NAME, SEED

REG_DIR = cv.PREDS_DIR / "a3_mlp_reg"
GRID_DIR = REG_DIR / "grid"
DROPOUTS = (0.2, 0.35, 0.5)
SEEDS = (SEED, 1, 2)
MAX_EPOCH = 60
SAVED = tuple(range(16, MAX_EPOCH + 1))
LISTED = (25, 33, 40, 50, 60)
WINDOWS = (5, 10)
BASELINE = (0.2, 40)
BASE_CV = 0.6409          # a3_mlp_avg3 (experiments.csv: 0.64089)
CV_TOL = 1e-4


def tag(d):
    return f"d{int(round(d * 100)):03d}"


def run_dir(d, s):
    return GRID_DIR / tag(d) / f"seed_{s}"


def existing_oof(s):
    """The stored dropout-0.2 / epoch-40 OOF of seed s (step 2)."""
    name = BASE_NAME if s == SEED else f"{BASE_NAME}/seed_{s}"
    return cv.PREDS_DIR / name / "oof.npy"


# ------------------------------------------------------------------------------------------- grid

def run_grid(d, s):
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    train = comp.train
    n_train = len(train)
    out = run_dir(d, s)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"grid: dropout {d}, seed {s}, {MAX_EPOCH} epochs, saving {SAVED[0]}..{SAVED[-1]}", flush=True)
    oof = np.zeros((len(SAVED), len(folds), len(train.scored_genes)), dtype=np.float16)
    oof40 = np.full((len(folds), len(train.scored_genes)), np.nan, dtype=np.float32)
    losses = {}
    for (r, f), part in folds.groupby(["repeat", "fold"], sort=True):
        hidden = part["row"].to_numpy()
        pool_rows = np.setdiff1d(np.arange(n_train), hidden)
        query_meta = train.meta.iloc[hidden]
        P, _, model = cv._fit_predict(lambda: A3MLP(seed=s, dropout=d, epochs=MAX_EPOCH, save_epochs=SAVED),
                                      train, pool_rows, query_meta, f"rep {r} fold {f}")
        per = model.predict_epochs(cv.queries_of(query_meta))
        if not np.array_equal(per[MAX_EPOCH], P):
            raise RuntimeError("the epoch-60 snapshot differs from the trained network")
        idx = part.index.to_numpy()
        for k, e in enumerate(SAVED):
            Pe = per[e]
            if not np.isfinite(Pe).all() or (np.ptp(Pe, axis=1) == 0).any():
                raise ValueError(f"rep {r} fold {f} epoch {e}: non-finite or constant rows")
            oof[k, idx] = zrow(Pe).astype(np.float16)
        oof40[idx] = per[40]
        losses[f"rep{r}_fold{f}"] = [round(x, 6) for x in model.train_losses]
    np.save(out / "oof_epochs.npy", oof)
    info = {"dropout": d, "seed": s, "epochs": list(SAVED), "max_epoch": MAX_EPOCH, "folds": cv.folds_hash(),
            "storage": "row-standardised, float16", "config": {**CONFIG, "dropout": d, "seed": s,
                                                                "epochs": MAX_EPOCH},
            "seconds": round(time.time() - started, 1), "train_losses": losses}
    if d == 0.2:   # plumbing check (a): float32 epoch 40, before the cast, vs the step-2 OOF
        ref = np.load(existing_oof(s))
        same = bool(np.array_equal(oof40, ref, equal_nan=True))
        info["bit_check_epoch40"] = {"reference": str(existing_oof(s).relative_to(cv.ROOT)), "identical": same,
                                     "max_abs_diff": float(np.nanmax(np.abs(oof40 - ref)))}
        print(f"bit check, epoch 40 vs {existing_oof(s).relative_to(cv.ROOT)}: "
              f"{'IDENTICAL' if same else 'DIFFERS'} (max |diff| {info['bit_check_epoch40']['max_abs_diff']:.1e})")
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(f"grid {tag(d)} seed {s}: done in {info['seconds'] / 60:.1f} min\n", flush=True)
    if d == 0.2 and not info["bit_check_epoch40"]["identical"]:
        raise SystemExit("PLUMBING CHECK FAILED: epoch-40 OOF is not bit-identical; stopping")


def grid_all():
    order = [(0.2, s) for s in SEEDS] + [(d, s) for d in DROPOUTS if d != 0.2 for s in SEEDS]
    for d, s in order:
        if (run_dir(d, s) / "info.json").exists():
            print(f"grid {tag(d)} seed {s}: exists, skipped")
            continue
        run_grid(d, s)
    check()


# ------------------------------------------------------------------------------------------ check

def load_epochs(d):
    """(n_seeds, n_epochs, n_oof, 500) float32 of one dropout value."""
    return np.stack([np.load(run_dir(d, s) / "oof_epochs.npy").astype(np.float32) for s in SEEDS])


def check():
    """Plumbing check (b): 3-seed CV at d 0.2 / epoch 40 rebuilt from the float16 files."""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    Y = comp.train.Y[folds["row"].to_numpy()]
    bits = {s: json.loads((run_dir(0.2, s) / "info.json").read_text())["bit_check_epoch40"]["identical"]
            for s in SEEDS}
    k = SAVED.index(40)
    avg = np.mean([np.load(run_dir(0.2, s) / "oof_epochs.npy")[k].astype(np.float32) for s in SEEDS], axis=0)
    rebuilt = cv.mean_pearson(avg, Y)
    ref = cv.score("a3_mlp_avg3", verbose=False)["cv"]
    ok_cv = abs(rebuilt - ref) <= CV_TOL
    result = {"bit_identical_epoch40": {str(s): v for s, v in bits.items()}, "cv_rebuilt_float16": rebuilt,
              "cv_a3_mlp_avg3": ref, "abs_diff": abs(rebuilt - ref), "passed": all(bits.values()) and ok_cv}
    REG_DIR.mkdir(parents=True, exist_ok=True)
    (REG_DIR / "plumbing_check.json").write_text(json.dumps(result, indent=2))
    print(f"plumbing check: bit-identical epoch 40 {bits}; 3-seed CV from float16 {rebuilt:.6f} vs "
          f"a3_mlp_avg3 {ref:.6f} (|diff| {abs(rebuilt - ref):.1e}, tol {CV_TOL:.0e}) -> "
          f"{'PASSED' if result['passed'] else 'FAILED'}")
    if not result["passed"]:
        raise SystemExit("PLUMBING CHECK FAILED")
    return result


# ----------------------------------------------------------------------------------------- select

def cname(d, e=None, window=None):
    """Candidate name: 'd0.20 e40' or 'd0.35 w10->50'."""
    return f"d{d:.2f} e{e}" if window is None else f"d{d:.2f} w{window[1]}->{window[0]}"


def window_epochs(b, k):
    return tuple(range(b - k + 1, b + 1))


def candidate_scores(Y):
    """Per-row scores of the 3-seed averages: curve[d][e] for every saved epoch, win[d][(b, k)] for every
    listed end epoch b and window length k. Loads one dropout value at a time."""
    curve, win = {}, {}
    for d in DROPOUTS:
        A = None
        for s in SEEDS:   # mean over seeds of the row-standardised predictions, (n_epochs, n_oof, 500)
            E = np.load(run_dir(d, s) / "oof_epochs.npy").astype(np.float32)
            A = E if A is None else A + E
            del E
        A /= len(SEEDS)
        curve[d] = {e: cv.row_pearson(A[k], Y) for k, e in enumerate(SAVED)}
        win[d] = {}
        for b in LISTED:
            for k in WINDOWS:
                idx = [SAVED.index(e) for e in window_epochs(b, k)]
                win[d][b, k] = cv.row_pearson(A[idx].mean(axis=0), Y)
        del A
        print(f"  scored dropout {d}", flush=True)
    return curve, win


def make_selector(curve, win):
    """select(rows) -> (name, recipe, candidate list) following the pre-registered order: baseline, the other
    14 listed (dropout, epoch), then per dropout the last-5 / last-10 windows ending at its best listed epoch
    (best chosen on the same rows). First max wins ties."""
    def candidates(rows):
        out = [(cname(*BASELINE), {"dropout": BASELINE[0], "epochs": [BASELINE[1]]}, curve[BASELINE[0]][BASELINE[1]])]
        for d in DROPOUTS:
            for e in LISTED:
                if (d, e) != BASELINE:
                    out.append((cname(d, e), {"dropout": d, "epochs": [e]}, curve[d][e]))
        for d in DROPOUTS:
            b = LISTED[int(np.argmax([curve[d][e][rows].mean() for e in LISTED]))]
            for k in WINDOWS:
                out.append((cname(d, window=(b, k)), {"dropout": d, "epochs": list(window_epochs(b, k))},
                            win[d][b, k]))
        return out

    def select_on(rows):
        cands = candidates(rows)
        i = int(np.argmax([c[2][rows].mean() for c in cands]))
        return cands[i][0], cands[i][1], cands

    return select_on


def boot(diff, genes):
    mean, se = cv.gene_bootstrap(diff, genes)
    return {"diff": mean, "se": se, "z": mean / se if se > 0 else 0.0}


def fmt(b):
    return f"{b['diff']:+.4f} ± {b['se']:.4f} ({b['z']:+.1f} SE)"


def select():
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    Y = comp.train.Y[folds["row"].to_numpy()]
    genes = folds["target_gene"].to_numpy()
    rep = folds["repeat"].to_numpy()
    r0, r1 = np.flatnonzero(rep == 0), np.flatnonzero(rep == 1)
    every = np.arange(len(folds))
    curve, win = candidate_scores(Y)
    base = curve[BASELINE[0]][BASELINE[1]]
    select_on = make_selector(curve, win)

    def row(label, r):
        return {"name": label, "cv": float(r.mean()), "rep0": float(r[r0].mean()), "rep1": float(r[r1].mean()),
                "vs_baseline": boot(r - base, genes)}

    # Tables for the report: every listed epoch and every window, scored on all rows.
    table = [row(cname(d, e), curve[d][e]) for d in DROPOUTS for e in LISTED]
    table += [row(cname(d, window=(b, k)), win[d][b, k]) for d in DROPOUTS for b in LISTED for k in WINDOWS]
    curves = {f"{d:.2f}": {str(e): {"cv": float(curve[d][e].mean()), "rep0": float(curve[d][e][r0].mean()),
                                    "rep1": float(curve[d][e][r1].mean())} for e in SAVED} for d in DROPOUTS}

    # Rule 5: choose on repeat 0, confirm on repeat 1.
    c0, recipe0, cands0 = select_on(r0)
    s0 = {c[0]: c[2] for c in cands0}[c0]
    k1 = boot(s0[r1] - base[r1], genes[r1])
    rep0_table = [{"name": c[0], "rep0": float(c[2][r0].mean())} for c in cands0]

    # Rule 3/5: the selection cross-fitted over gene-grouped splits.
    cf = np.full(len(folds), np.nan)
    picks = []
    for train_idx, test_idx in cv.gene_splits(folds):
        name, _, cands = select_on(train_idx)
        picks.append(name)
        cf[test_idx] = {c[0]: c[2] for c in cands}[name][test_idx]
    k2 = boot(cf - base, genes)
    k3 = {"rep0": boot(cf[r0] - base[r0], genes[r0]), "rep1": boot(cf[r1] - base[r1], genes[r1])}
    final, recipe_final, _ = select_on(every)

    criteria = {"K1 rep1 c0 - baseline > 2 SE": k1["z"] > 2, "K2 cross-fitted - baseline > 2 SE": k2["z"] > 2,
                "K3 cross-fitted - baseline > 0 on each repeat": k3["rep0"]["diff"] > 0 and k3["rep1"]["diff"] > 0}
    kept = all(criteria.values())
    chosen = recipe_final if kept else {"dropout": BASELINE[0], "epochs": [BASELINE[1]]}
    flags = []
    if final != c0:
        flags.append(f"final selection on all rows ({final}) differs from c0 on repeat 0 ({c0})")
    if kept and chosen["dropout"] == BASELINE[0] and chosen["epochs"] == [BASELINE[1]]:
        flags.append("kept, but the selection is the baseline itself")

    result = {"date": time.strftime("%Y-%m-%d"), "folds": cv.folds_hash(), "seeds": list(SEEDS),
              "baseline": cname(*BASELINE), "baseline_cv": {"cv": float(base.mean()), "rep0": float(base[r0].mean()),
                                                            "rep1": float(base[r1].mean())},
              "c0": c0, "c0_recipe": recipe0, "rep0_candidates": rep0_table, "K1_rep1": k1,
              "crossfit_picks": picks, "crossfit_cv": {"cv": float(cf.mean()), "rep0": float(cf[r0].mean()),
                                                       "rep1": float(cf[r1].mean())},
              "K2_crossfit": k2, "K3_by_repeat": k3, "criteria": criteria, "kept": kept,
              "final_selection": final, "final_recipe": recipe_final, "chosen_recipe": chosen, "flags": flags,
              "table": table, "curves": curves}
    (REG_DIR / "selection.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(REG_DIR / "selection_rows.npz", crossfit=cf, baseline=base,
                        **{f"{cname(d, e)}": curve[d][e] for d in DROPOUTS for e in SAVED},
                        **{cname(d, window=(b, k)): win[d][b, k] for d in DROPOUTS for b in LISTED for k in WINDOWS})

    print(f"\nbaseline {cname(*BASELINE)}: CV {base.mean():.4f} (rep0 {base[r0].mean():.4f}, rep1 {base[r1].mean():.4f})")
    print(f"{'candidate':<16}{'CV':>8}{'rep0':>8}{'rep1':>8}   vs baseline (all rows)")
    for t in table:
        print(f"{t['name']:<16}{t['cv']:>8.4f}{t['rep0']:>8.4f}{t['rep1']:>8.4f}   {fmt(t['vs_baseline'])}")
    print(f"\nrepeat-0 candidate set ({len(cands0)}): " + ", ".join(f"{c['name']} {c['rep0']:.4f}" for c in rep0_table))
    print(f"c0 (best on repeat 0): {c0}")
    print(f"K1 repeat 1, c0 - baseline: {fmt(k1)}")
    print(f"cross-fit picks per gene split: {picks}")
    print(f"cross-fitted CV {cf.mean():.4f} (rep0 {cf[r0].mean():.4f}, rep1 {cf[r1].mean():.4f})")
    print(f"K2 cross-fitted - baseline: {fmt(k2)};  K3 rep0 {fmt(k3['rep0'])}, rep1 {fmt(k3['rep1'])}")
    print("criteria: " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in criteria.items()))
    print(f"final selection (all rows): {final}")
    for f in flags:
        print(f"FLAG: {f}")
    print(f"-> {'KEPT' if kept else 'NOT KEPT'}: recipe = dropout {chosen['dropout']}, epochs {chosen['epochs']}")
    return result


# ----------------------------------------------------------------------------------------- recipe

class A3MLPRecipe:
    """The A3 MLP trained at `dropout` for max(epochs) epochs; predicts the mean of the row-standardised
    predictions of the snapshots at `epochs` (one epoch, or a checkpoint-averaging window)."""

    def __init__(self, seed, dropout, epochs):
        self.epochs = tuple(int(e) for e in epochs)
        self.net = A3MLP(seed=seed, dropout=dropout, epochs=max(self.epochs), save_epochs=self.epochs)

    def fit(self, pool):
        self.net.fit(pool)
        return self

    def predict(self, queries):
        per = self.net.predict_epochs(queries)
        return np.mean([zrow(per[e]) for e in self.epochs], axis=0).astype(np.float32)


def is_baseline(recipe):
    return recipe["dropout"] == BASELINE[0] and list(recipe["epochs"]) == [BASELINE[1]]


def recipe_name(recipe):
    if is_baseline(recipe):
        return BASE_NAME
    d, ep = recipe["dropout"], recipe["epochs"]
    return f"{BASE_NAME}_{tag(d)}_e{ep[0]}" if len(ep) == 1 else f"{BASE_NAME}_{tag(d)}_w{len(ep)}to{ep[-1]}"


def seed_name(recipe, s):
    """preds/ name of one seed of a recipe. The baseline keeps the step-2 layout (a3_mlp, a3_mlp/seed_s)."""
    if is_baseline(recipe) and s == SEED:
        return BASE_NAME
    return f"{recipe_name(recipe)}/seed_{s}"


def recipe_config(recipe, s):
    return {**CONFIG, "dropout": recipe["dropout"], "epochs": max(recipe["epochs"]),
            "predict_epochs": list(recipe["epochs"]), "ensemble_epochs": "mean of row-standardised snapshot "
            "predictions" if len(recipe["epochs"]) > 1 else None, "seed": s}


def chosen_recipe():
    return json.loads((REG_DIR / "selection.json").read_text())["chosen_recipe"]


def refit_chosen():
    """CV + val + test of the chosen recipe for seeds 8245/1/2 (nothing to do for the baseline). The CV OOF must
    match the grid's float16 OOF (consistency check)."""
    recipe = chosen_recipe()
    if is_baseline(recipe):
        print("chosen recipe is the baseline: val/test of seeds 8245/1/2 already exist")
        return
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    Y = comp.train.Y[folds["row"].to_numpy()]
    report = {}
    for s in SEEDS:
        name = seed_name(recipe, s)
        cv.run_model(name, lambda s=s: A3MLPRecipe(s, recipe["dropout"], recipe["epochs"]),
                     recipe_config(recipe, s), log=False)
        P = zrow(np.load(cv.PREDS_DIR / name / "oof.npy"))
        E = np.load(run_dir(recipe["dropout"], s) / "oof_epochs.npy")
        G = np.mean([E[SAVED.index(e)].astype(np.float32) for e in recipe["epochs"]], axis=0)
        G = zrow(G)
        report[s] = {"max_abs_diff_vs_grid": float(np.max(np.abs(P - G))),
                     "cv": cv.mean_pearson(P, Y), "cv_grid": cv.mean_pearson(G, Y)}
        print(f"{name}: CV {report[s]['cv']:.5f} vs grid (float16) {report[s]['cv_grid']:.5f}, "
              f"max |z diff| {report[s]['max_abs_diff_vs_grid']:.1e}")
    (REG_DIR / "refit_check.json").write_text(json.dumps({"recipe": recipe, "seeds": report}, indent=2))


# ------------------------------------------------------------------------------------ seed scaling

NEW_SEEDS = tuple(range(3, 10))
ALL_SEEDS = SEEDS + NEW_SEEDS          # order fixed: each N-seed set contains the smaller ones
PREDICTED = {3: 0.6409, 5: 0.6443, 10: 0.6469}   # 1/N model, docs/report_notes.md (baseline recipe)
N_TOL = 0.0015


def _done(name, need_test):
    path = cv.PREDS_DIR / name / "config.json"
    if not path.exists():
        return False
    cfg = json.loads(path.read_text())
    return cfg.get("folds") == cv.folds_hash() and cfg.get("repeats") == [0, 1] and (cfg.get("test") or not need_test)


def run_seeds():
    """Seeds 3-9: the chosen recipe with CV + val + test, the baseline recipe with CV only (both, if the
    chosen recipe is the baseline, collapse into one full run). Nothing is logged (rule 4)."""
    from src.models.a3_mlp import average_seeds
    recipe = chosen_recipe()
    base_recipe = {"dropout": BASELINE[0], "epochs": [BASELINE[1]]}
    recipes = [recipe] if is_baseline(recipe) else [recipe, base_recipe]
    for s in NEW_SEEDS:
        for rcp in recipes:
            full = rcp is recipe
            name = seed_name(rcp, s)
            if _done(name, full):
                print(f"{name}: exists, skipped")
                continue
            make = ((lambda s=s: A3MLP(seed=s)) if is_baseline(rcp)
                    else (lambda s=s, rcp=rcp: A3MLPRecipe(s, rcp["dropout"], rcp["epochs"])))
            cfg = {**CONFIG, "seed": s} if is_baseline(rcp) else recipe_config(rcp, s)
            cv.run_model(name, make, cfg, fit_val=full, fit_test=full, log=False)

    comp = cv.load_data()
    folds = cv.load_folds(comp)
    Y = comp.train.Y[folds["row"].to_numpy()]
    summary = {"recipe": recipe, "seeds": list(ALL_SEEDS), "predicted_baseline": PREDICTED}
    for rcp in recipes:
        label = "chosen" if rcp is recipe else "baseline"
        members = [seed_name(rcp, s) for s in ALL_SEEDS]
        root = recipe_name(rcp)
        info = {"single_cv": {str(s): cv.score(n, verbose=False)["cv"] for s, n in zip(ALL_SEEDS, members)}}
        for n_seeds in (3, 5, 10):
            out = f"{root}_avg{n_seeds}"
            if not (is_baseline(rcp) and n_seeds == 3):   # a3_mlp_avg3 is step 2's model: never rebuilt
                average_seeds(members[:n_seeds], out, {**recipe_config(rcp, list(ALL_SEEDS[:n_seeds])),
                                                       "ensemble": "mean of row-standardised predictions"})
            info[f"avg{n_seeds}"] = cv.score(out, verbose=False)
        new7 = f"{root}_new7"
        average_seeds(members[3:], new7, {**recipe_config(rcp, list(NEW_SEEDS)),
                                          "ensemble": "mean of row-standardised predictions"}, parts=("oof",))
        info["new7"] = cv.score(new7, verbose=False)
        Z = {s: zrow(np.load(cv.PREDS_DIR / n / "oof.npy")) for s, n in zip(ALL_SEEDS, members)}
        sets3 = [ALL_SEEDS[0:3], ALL_SEEDS[3:6], ALL_SEEDS[6:9]]
        sets5 = [ALL_SEEDS[0:5], ALL_SEEDS[5:10]]
        info["disjoint3"] = {str(list(g)): cv.mean_pearson(np.mean([Z[s] for s in g], axis=0), Y) for g in sets3}
        info["disjoint5"] = {str(list(g)): cv.mean_pearson(np.mean([Z[s] for s in g], axis=0), Y) for g in sets5}
        summary[label] = info
    if len(recipes) == 2:
        root, broot = recipe_name(recipe), recipe_name(base_recipe)
        summary["recipe_effect"] = {
            f"avg{n}": cv.compare(f"{root}_avg{n}", f"{broot}_avg{n}", verbose=False)["CV all"] for n in (3, 5, 10)}
        summary["recipe_effect"]["new7 (fresh seeds)"] = cv.compare(f"{root}_new7", f"{broot}_new7",
                                                                    verbose=False)["CV all"]
    ch = summary["chosen"]
    span3 = max(ch["disjoint3"].values()) - min(ch["disjoint3"].values())
    span5 = max(ch["disjoint5"].values()) - min(ch["disjoint5"].values())
    summary["N_rule"] = {"span3": span3, "span5": span5,
                         "N": 3 if span3 <= N_TOL else (5 if span5 <= N_TOL else 10), "tol": N_TOL}
    (REG_DIR / "seed_scaling.json").write_text(json.dumps(summary, indent=1, default=float))

    for label in ("chosen", "baseline"):
        if label not in summary:
            continue
        info = summary[label]
        print(f"\n{label} recipe: single-seed CV " + ", ".join(f"{s}: {v:.4f}" for s, v in info["single_cv"].items()))
        for n_seeds in (3, 5, 10):
            sc = info[f"avg{n_seeds}"]
            pred = f" (1/N prediction {PREDICTED[n_seeds]:.4f})" if label == "baseline" or is_baseline(recipe) else ""
            print(f"  avg{n_seeds}: CV {sc['cv']:.4f} (rep0 {sc['cv_rep0']:.4f}, rep1 {sc['cv_rep1']:.4f})"
                  + (f" val {sc['val']:.4f}" if sc["val"] is not None else "") + pred)
        print(f"  new7 (seeds 3-9): CV {info['new7']['cv']:.4f}")
        print("  disjoint 3-seed sets: " + ", ".join(f"{k} {v:.4f}" for k, v in info["disjoint3"].items()))
        print("  disjoint 5-seed sets: " + ", ".join(f"{k} {v:.4f}" for k, v in info["disjoint5"].items()))
    for k, c in summary.get("recipe_effect", {}).items():
        print(f"recipe - baseline, {k}: {c['diff']:+.4f} ± {c['se']:.4f} ({c['z']:+.1f} SE)")
    print(f"N rule: 3-seed span {span3:.4f}, 5-seed span {span5:.4f} (tol {N_TOL}) -> N = {summary['N_rule']['N']}")
    return summary


# -------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--dropout", type=float, required=True)
    g.add_argument("--seed", type=int, required=True)
    sub.add_parser("grid-all")
    sub.add_parser("check")
    sub.add_parser("select")
    sub.add_parser("refit")
    sub.add_parser("seeds")
    args = parser.parse_args(argv)
    if args.command == "grid":
        run_grid(args.dropout, args.seed)
    elif args.command == "grid-all":
        grid_all()
    elif args.command == "check":
        check()
    elif args.command == "select":
        select()
    elif args.command == "refit":
        refit_chosen()
    elif args.command == "seeds":
        run_seeds()


if __name__ == "__main__":
    main()
