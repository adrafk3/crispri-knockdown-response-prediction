"""Two-model blend: sub 2 + an MLP, rows standardised, one weight (strategy idea 1.1).

    blend(w) = (1 - w) * zrow(sub2) + w * zrow(mlp),   w in {0, 0.05, ..., 1}

Validation of the weight:
  - rule 5: w0 = best w on repeat 0; confirmed on repeat 1 (blend(w0) - sub 2, paired, gene bootstrap);
  - rule 3: w cross-fitted over gene-grouped splits of the OOF rows (cv.gene_splits); the cross-fitted OOF
    is the blend's honest CV and is what preds/<name>/oof.npy holds;
  - the weight used for val and test is the best w on all OOF rows (the procedure the cross-fit validates).
Win criterion (fixed before seeing results): cross-fitted blend - sub 2 > 2 SE overall, positive on each
repeat, and blend(w0) - sub 2 > 2 SE on repeat 1.

    python -m src.blend --mlp a3_mlp --seeds a3_mlp/seed_1 a3_mlp/seed_2 --save [--write-submission PATH]
"""

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from src import cv

BASE = "sub2_transfer_knn"
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


def zrow(P):
    """Each row standardised over its columns (mean 0, SD 1)."""
    P = np.asarray(P, dtype=np.float64)
    mu = P.mean(axis=1, keepdims=True)
    sd = P.std(axis=1, keepdims=True)
    if (sd == 0).any():
        raise ValueError("constant row: cannot standardise")
    return (P - mu) / sd


def mix(Za, Zb, w):
    return (1 - w) * Za + w * Zb


def load(name, part):
    path = cv.PREDS_DIR / name / f"{part}.npy"
    return np.load(path) if path.exists() else None


def boot(diff, genes):
    mean, se = cv.gene_bootstrap(diff, genes)
    z = mean / se if se > 0 else (0.0 if mean == 0 else np.sign(mean) * np.inf)
    return {"diff": mean, "se": se, "z": z}


def fmt(d):
    return f"{d['diff']:+.4f} ± {d['se']:.4f} ({d['z']:+.1f} SE)"


def analyse(mlp, verbose=True):
    """All the numbers for blending BASE with `mlp`. Returns a dict (incl. the cross-fitted OOF blend)."""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    Y = comp.train.Y[folds["row"].to_numpy()]
    genes = folds["target_gene"].to_numpy()
    rep = folds["repeat"].to_numpy()
    Za, Zb = zrow(load(BASE, "oof")), zrow(load(mlp, "oof"))
    S = np.stack([cv.row_pearson(mix(Za, Zb, w), Y) for w in GRID])   # (n_w, n_rows) per-row scores
    best = lambda rows: int(np.argmax(S[:, rows].mean(axis=1)))       # first max: smallest w on ties

    r0, r1 = rep == 0, rep == 1
    i0, i1, i_all = best(r0), best(r1), best(np.ones(len(folds), bool))
    rule5 = {"w0": float(GRID[i0]), "w_rep1": float(GRID[i1]),
             "rep1_vs_base": boot(S[i0, r1] - S[0, r1], genes[r1]),
             "rep1_vs_mlp": boot(S[i0, r1] - S[-1, r1], genes[r1])}

    cf_rows = np.full(len(folds), np.nan)
    cf_pred = np.full(Za.shape, np.nan)
    split_w = []
    for train_idx, test_idx in cv.gene_splits(folds):
        k = best(train_idx)
        split_w.append(float(GRID[k]))
        cf_rows[test_idx] = S[k, test_idx]
        cf_pred[test_idx] = mix(Za[test_idx], Zb[test_idx], GRID[k])

    base_r, mlp_r = S[0], S[-1]
    diffs = {}
    for label, a, b in [("blend - sub2", cf_rows, base_r), ("blend - mlp", cf_rows, mlp_r),
                        ("mlp - sub2", mlp_r, base_r)]:
        diffs[label] = {"all": boot(a - b, genes), "rep0": boot(a[r0] - b[r0], genes[r0]),
                        "rep1": boot(a[r1] - b[r1], genes[r1])}
    win = {"cf > 2 SE": diffs["blend - sub2"]["all"]["z"] > 2,
           "positive each repeat": diffs["blend - sub2"]["rep0"]["diff"] > 0 and diffs["blend - sub2"]["rep1"]["diff"] > 0,
           "rep1 w0 > 2 SE": rule5["rep1_vs_base"]["z"] > 2}
    w_final = float(GRID[i_all])

    def summary(r):
        return {"cv": r.mean(), "rep0": r[r0].mean(), "rep1": r[r1].mean(),
                "donors": [r[folds["n_scored_donors"].to_numpy() == d].mean() for d in (1, 2, 3)],
                "lines": [r[folds["line"].to_numpy() == l].mean() for l in cv.SCORED_LINES]}

    val = {}
    va, vb = load(BASE, "val"), load(mlp, "val")
    if va is not None and vb is not None:
        Yv = comp.train.Y[np.flatnonzero(comp.fold == "val")]
        Zva, Zvb = zrow(va), zrow(vb)
        val = {"sub2": cv.mean_pearson(Zva, Yv), "mlp": cv.mean_pearson(Zvb, Yv),
               "blend": cv.mean_pearson(mix(Zva, Zvb, w_final), Yv)}
    out = {"mlp": mlp, "S": S, "i0": i0, "cf_rows": cf_rows, "rule5": rule5, "split_w": split_w, "w_final": w_final, "diffs": diffs,
           "win": win, "won": all(win.values()), "cf_pred": cf_pred, "val": val,
           "summ": {"sub2": summary(base_r), "mlp": summary(mlp_r), "blend (cross-fitted)": summary(cf_rows)},
           "score_corr": float(np.corrcoef(base_r, mlp_r)[0, 1]),
           "curve": {"all": S.mean(axis=1), "rep0": S[:, r0].mean(axis=1), "rep1": S[:, r1].mean(axis=1)}}
    if abs(w_final - rule5["w0"]) > 0.05 + 1e-9:
        out["w_flag"] = f"final w {w_final:.2f} differs from w0 {rule5['w0']:.2f} by more than one grid step"
    if verbose:
        report(out)
    return out


def against_incumbent(o, incumbent, verbose=True):
    """The three win criteria of `o` against an incumbent blend (preds/<incumbent>, made by this script):
    cross-fitted new - cross-fitted incumbent > 2 SE overall and > 0 on each repeat, and on repeat 1 the new
    blend at its repeat-0 weight beats the incumbent at its own repeat-0 weight by > 2 SE. Both cross-fits use
    the same gene splits; the incumbent is recomputed from its MLP and checked against its saved OOF."""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    inc_cfg = json.loads((cv.PREDS_DIR / incumbent / "config.json").read_text())["config"]
    if inc_cfg.get("base") != BASE:
        raise ValueError(f"{incumbent} is not a {BASE} blend")
    inc = analyse(inc_cfg["mlp"], verbose=False)
    saved = load(incumbent, "oof")
    if not np.allclose(inc["cf_pred"], saved, atol=1e-5):
        raise ValueError(f"{incumbent}: recomputed cross-fitted OOF differs from the saved one")
    genes = folds["target_gene"].to_numpy()
    rep = folds["repeat"].to_numpy()
    r0, r1 = rep == 0, rep == 1
    d = o["cf_rows"] - inc["cf_rows"]
    res = {"incumbent": incumbent, "all": boot(d, genes), "rep0": boot(d[r0], genes[r0]),
           "rep1": boot(d[r1], genes[r1]),
           "rep1_w0": boot(o["S"][o["i0"], r1] - inc["S"][inc["i0"], r1], genes[r1]),
           "cv_new": float(o["cf_rows"].mean()), "cv_incumbent": float(inc["cf_rows"].mean())}
    res["win"] = {"cf > 2 SE": res["all"]["z"] > 2,
                  "positive each repeat": res["rep0"]["diff"] > 0 and res["rep1"]["diff"] > 0,
                  "rep1 w0 > 2 SE": res["rep1_w0"]["z"] > 2}
    res["won"] = all(res["win"].values())
    if verbose:
        print(f"\nvs incumbent {incumbent} (cross-fitted CV {res['cv_new']:.4f} vs {res['cv_incumbent']:.4f}):")
        print(f"  all {fmt(res['all'])}   rep0 {fmt(res['rep0'])}   rep1 {fmt(res['rep1'])}")
        print(f"  repeat 1 at each blend's w0: {fmt(res['rep1_w0'])}")
        print("  win criteria: " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in res["win"].items())
              + f"  ->  {'WINS CLEARLY' if res['won'] else 'does not win clearly'}")
    return res


def per_line_test(o, verbose=True):
    """Side test (step 3a.3): one weight per target line, chosen on the training genes of each gene split,
    against the single cross-fitted weight. Kept if > 2 SE overall and > 0 on each repeat."""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    S = o["S"]
    lines = folds["line"].to_numpy()
    genes = folds["target_gene"].to_numpy()
    rep = folds["repeat"].to_numpy()
    r0, r1 = rep == 0, rep == 1
    cf = np.full(len(folds), np.nan)
    split_w = []
    for train_idx, test_idx in cv.gene_splits(folds):
        ws = {}
        for line in cv.SCORED_LINES:
            tr = train_idx[lines[train_idx] == line]
            te = test_idx[lines[test_idx] == line]
            k = int(np.argmax(S[:, tr].mean(axis=1)))
            ws[line] = float(GRID[k])
            cf[te] = S[k, te]
        split_w.append(ws)
    d = cf - o["cf_rows"]
    res = {"split_w": split_w, "cv": float(cf.mean()), "all": boot(d, genes), "rep0": boot(d[r0], genes[r0]),
           "rep1": boot(d[r1], genes[r1]), "cf_rows": cf}
    res["kept"] = res["all"]["z"] > 2 and res["rep0"]["diff"] > 0 and res["rep1"]["diff"] > 0
    if verbose:
        print(f"\nper-line weights (cross-fitted CV {res['cv']:.4f} vs single weight {o['cf_rows'].mean():.4f}):")
        for k, ws in enumerate(split_w):
            print(f"  split {k}: " + ", ".join(f"{l} {w:.2f}" for l, w in ws.items()))
        print(f"  per-line - single: all {fmt(res['all'])}   rep0 {fmt(res['rep0'])}   rep1 {fmt(res['rep1'])}"
              f"  ->  {'KEPT' if res['kept'] else 'not kept'}")
    return res


def report(o):
    print(f"\n=== blend {BASE} + {o['mlp']} ===")
    print(f"{'model':<22}{'CV':>8}{'rep0':>8}{'rep1':>8}{'val':>8}   donors 1/2/3            K562/RPE1/Jurkat/HepG2")
    for label, s in o["summ"].items():
        v = o["val"].get(label.split()[0])
        print(f"{label:<22}{s['cv']:>8.4f}{s['rep0']:>8.4f}{s['rep1']:>8.4f}{(f'{v:.4f}' if v else '-'):>8}   "
              + "/".join(f"{x:.4f}" for x in s["donors"]) + "   " + "/".join(f"{x:.4f}" for x in s["lines"]))
    print(f"(val of the blend uses the final w {o['w_final']:.2f}; per-entry score correlation sub2 vs mlp "
          f"{o['score_corr']:.3f})")
    print("score vs w (all / rep0 / rep1):")
    for w, a, b, c in zip(GRID, o["curve"]["all"], o["curve"]["rep0"], o["curve"]["rep1"]):
        print(f"  w {w:.2f}  {a:.4f}  {b:.4f}  {c:.4f}")
    r5 = o["rule5"]
    print(f"rule 5: w0 (repeat 0) = {r5['w0']:.2f}; best on repeat 1 alone = {r5['w_rep1']:.2f}")
    print(f"  repeat 1, blend(w0) - sub2: {fmt(r5['rep1_vs_base'])};  blend(w0) - mlp: {fmt(r5['rep1_vs_mlp'])}")
    print(f"rule 3: gene-grouped split weights {o['split_w']}; final w (all OOF rows) {o['w_final']:.2f}")
    if "w_flag" in o:
        print(f"  FLAG: {o['w_flag']}")
    print("paired differences (gene bootstrap SE), blend = cross-fitted:")
    for label, d in o["diffs"].items():
        print(f"  {label:<13} all {fmt(d['all'])}   rep0 {fmt(d['rep0'])}   rep1 {fmt(d['rep1'])}")
    print("win criteria: " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in o["win"].items())
          + f"  ->  {'WINS CLEARLY' if o['won'] else 'does not win clearly'}")


def save(o, name):
    """preds/<name>/: oof = cross-fitted blend, val/test with the final weight."""
    out_dir = cv.PREDS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "oof.npy", o["cf_pred"].astype(np.float32))
    for part in ("val", "test"):
        a, b = load(BASE, part), load(o["mlp"], part)
        P = mix(zrow(a), zrow(b), o["w_final"]).astype(np.float32)
        if not np.isfinite(P).all() or (np.ptp(P, axis=1) == 0).any():
            raise ValueError(f"{part}: non-finite or constant rows")
        np.save(out_dir / f"{part}.npy", P)
    config = blend_config(o)
    (out_dir / "config.json").write_text(json.dumps({
        "model": name, "config": config, "folds": cv.folds_hash(), "repeats": [0, 1], "val": True, "test": True,
        "date": dt.date.today().isoformat()}, indent=2))
    return config


def blend_config(o):
    return {"base": BASE, "mlp": o["mlp"], "rows": "z-scored over 500 columns", "grid": "0:1:0.05",
            "w_final": o["w_final"], "w0_rep0": o["rule5"]["w0"], "split_w": o["split_w"],
            "oof": "cross-fitted over 5 gene-grouped splits"}


def check_submission(path):
    """Format checks (PROTOCOL.md hard rules)."""
    comp = cv.load_data()
    sample = pd.read_csv(cv.DATA_DIR / "sample_submission.csv", nrows=0).columns.tolist()
    sub = pd.read_csv(path)
    ids = pd.read_csv(cv.DATA_DIR / "sample_submission.csv", usecols=["id"])["id"]
    checks = {
        "3,278 rows": len(sub) == 3278,
        "columns = id + 500 scored genes, sample order": sub.columns.tolist() == sample,
        "ids = sample_submission ids, same order": np.array_equal(sub["id"].to_numpy(), ids.to_numpy()),
        "ids = test.csv ids": np.array_equal(sub["id"].to_numpy(), comp.test["id"].to_numpy()),
        "no duplicate ids": not sub["id"].duplicated().any(),
        "all finite": np.isfinite(sub[sample[1:]].to_numpy(dtype=np.float64)).all(),
        "no constant rows": not (np.ptp(sub[sample[1:]].to_numpy(dtype=np.float64), axis=1) == 0).any(),
    }
    for k, v in checks.items():
        print(f"  {'ok ' if v else 'FAIL'} {k}")
    if not all(checks.values()):
        raise ValueError(f"{path}: format check failed")
    return sub


def write_submission(name, path):
    comp = cv.load_data()
    P = np.load(cv.PREDS_DIR / name / "test.npy").astype(np.float64)
    sub = pd.DataFrame(P, columns=comp.train.scored_genes)
    sub.insert(0, "id", comp.test["id"].to_numpy())
    tmp = path.with_suffix(".tmp.csv")
    sub.to_csv(tmp, index=False, float_format="%.6g")
    print(f"format checks on {tmp.name}:")
    check_submission(tmp)
    tmp.replace(path)
    agreement = cv.compare_to_csv(P, path)
    print(f"wrote {path.relative_to(cv.ROOT)}; re-read vs test.npy: mean row r {agreement['mean_row_pearson']:.7f}, "
          f"max |diff| {agreement['max_abs_diff']:.1e}")
    check_submission(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mlp", default="a3_mlp")
    parser.add_argument("--name", default=None, help="preds/ name of the blend (default blend_sub2_<mlp>)")
    parser.add_argument("--seeds", nargs="*", default=[], help="other MLP seeds: analysed, printed, noted")
    parser.add_argument("--save", action="store_true", help="write preds/<name>/ and log in experiments.csv")
    parser.add_argument("--write-submission", default=None, help="path; only if the blend wins clearly")
    parser.add_argument("--incumbent", default=None,
                        help="current best blend (e.g. blend_sub2_a3mlp_avg3): the blend must also win against it")
    parser.add_argument("--per-line", action="store_true", help="side test: one weight per target line")
    args = parser.parse_args(argv)
    name = args.name or f"blend_sub2_{args.mlp.replace('_', '')}"

    o = analyse(args.mlp)
    seed_notes = []
    for s in args.seeds:
        so = analyse(s)
        d = so["diffs"]["blend - sub2"]["all"]
        seed_notes.append(f"{s}: cross-fitted CV {so['summ']['blend (cross-fitted)']['cv']:.4f}, vs sub2 "
                          f"{d['diff']:+.4f} ± {d['se']:.4f}, w0 {so['rule5']['w0']:.2f}, split w {so['split_w']}, "
                          f"final w {so['w_final']:.2f}, {'wins' if so['won'] else 'does not win'}")
    if seed_notes:
        print("\nblend with the other MLP seeds:\n  " + "\n  ".join(seed_notes))
    inc = None
    if args.incumbent:
        inc = against_incumbent(o, args.incumbent)
        o["won_vs_base"] = o["won"]
        o["won"] = o["won"] and inc["won"]
        print(f"overall (vs {BASE} and vs {args.incumbent}): {'WINS CLEARLY' if o['won'] else 'does not win clearly'}")
    if args.per_line:
        per_line_test(o)

    if args.save:
        config = save(o, name)
        print()
        cv.compare(name, BASE)
        scores = cv.score(name, verbose=True)
        d, r5 = o["diffs"], o["rule5"]
        notes = [f"{BASE} + {args.mlp}, rows z-scored; weight on the MLP: w0 (rep0) {r5['w0']:.2f}, best on rep1 "
                 f"{r5['w_rep1']:.2f}, gene-grouped split w {o['split_w']}, final w (all OOF) {o['w_final']:.2f}",
                 "cv = cross-fitted over 5 gene-grouped splits; val/test use the final w",
                 f"rep1 blend(w0) - sub2 {fmt(r5['rep1_vs_base'])}",
                 f"blend - sub2 {fmt(d['blend - sub2']['all'])} (rep0 {d['blend - sub2']['rep0']['diff']:+.4f}, "
                 f"rep1 {d['blend - sub2']['rep1']['diff']:+.4f})",
                 f"blend - mlp {fmt(d['blend - mlp']['all'])}", f"mlp - sub2 {fmt(d['mlp - sub2']['all'])}",
                 f"per-entry score corr sub2 vs mlp {o['score_corr']:.3f}",
                 "win criteria " + ("met" if o["won"] else "NOT met: " + ", ".join(k for k, v in o["win"].items() if not v))]
        if inc is not None:
            notes.append(f"vs incumbent {inc['incumbent']}: {fmt(inc['all'])} (rep0 {inc['rep0']['diff']:+.4f}, "
                         f"rep1 {inc['rep1']['diff']:+.4f}), rep1 at w0 {fmt(inc['rep1_w0'])}, criteria "
                         + ("met" if inc["won"] else "NOT met"))
        if "w_flag" in o:
            notes.append(o["w_flag"])
        if seed_notes:
            notes.append("other seeds: " + " | ".join(seed_notes))
        cv.log_experiment(name, config, scores, notes="; ".join(notes))

    if args.write_submission:
        noise = cv.PREDS_DIR / "a3_mlp" / "seed_noise.json"
        if args.mlp == "a3_mlp" and noise.exists() and json.loads(noise.read_text())["flag"]:
            raise SystemExit("seed-noise flag is set: blend the seed average (a3_mlp_avg3) instead")
        if not o["won"]:
            raise SystemExit("the blend does not win clearly: no submission written")
        if not args.save:
            raise SystemExit("--write-submission needs --save")
        write_submission(name, cv.ROOT / args.write_submission)


if __name__ == "__main__":
    main()
