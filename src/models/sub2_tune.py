"""Step 3c: re-tune sub 2 for the blend with the step-3 network (pre-registered in docs/report_notes.md ->
step 3f / 3c, docs/strategy.md §6 row 3c).

    python -m src.models.sub2_tune check     # the parameterised port = the port (bit for bit, one fold)
    python -m src.models.sub2_tune grid      # parts of every setting on the 10 CV folds -> preds/sub2_tune/parts.npz
    python -m src.models.sub2_tune select    # plumbing (default from parts = sub 2 OOF), K1-K3 vs R, flags
    python -m src.models.sub2_tune refit     # only if kept: val + test of the selected setting -> preds/sub2_3c
    python -m src.models.sub2_tune decide    # only if kept: final-blend win criteria vs the incumbent, honest rows

Sub 2's prediction is linear in three parts, so each fold fits one SVD per rank and one ridge per (rank, alpha)
and every setting is scored from the stored parts:
    P = T(rank, alpha) + denoise * D(rank) + knn_weight * K(rank, k, temp)
    T = donor mean + ridge correction * scale,  D = projected - donor mean,  K = in-line KNN term.
The selection target is the blend with the network: (setting, w) are chosen jointly, w on blend.py's grid.
R (the reference) = the cross-fitted blend of sub 2 as is with the same network (src.blend.analyse).
"""

import argparse
import itertools
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

from src import cv
from src.blend import GRID, analyse, boot, fmt, zrow
from src.models.sub1_transfer import SCORED_LINES, SCORED_LINES_SET
from src.models.sub2_transfer_knn import TransferKNNModel

OUT = cv.PREDS_DIR / "sub2_tune"
NAME = "sub2_3c"
BASE = "sub2_transfer_knn"
ENSEMBLE_JSON = cv.PREDS_DIR / "mlp_recipe" / "3f" / "ensemble.json"

# pre-registered grid, in tie-break order (default first on every axis)
RANKS = (512, 256, 1024)
ALPHAS = (1e4, 3e3, 3e4)
DENOISE = (0.75, 0.5, 1.0)
KNN_W = (0.5, 0.0, 0.25, 0.75, 1.0)
KNN_KT = ((30, 0.05), (30, 0.02), (30, 0.1), (15, 0.05), (60, 0.05))
DEFAULT = {"rank": 512, "alpha": 1e4, "denoise": 0.75, "knn_weight": 0.5, "knn_k": 30, "knn_temp": 0.05}
EDGES = {"rank": (256, 1024), "alpha": (3e3, 3e4), "denoise": (0.5, 1.0), "knn_weight": (0.0, 1.0),
         "knn_k": (15, 60), "knn_temp": (0.02, 0.1)}
PLUMB_TOL = 1e-5


def settings():
    out = []
    for r, a, d, wk in itertools.product(RANKS, ALPHAS, DENOISE, KNN_W):
        for k, t in (KNN_KT[:1] if wk == 0 else KNN_KT):
            out.append({"rank": r, "alpha": a, "denoise": d, "knn_weight": wk, "knn_k": k, "knn_temp": t})
    assert out[0] == DEFAULT and len(out) == 567
    return out


def tkey(r, a):
    return f"T_r{r}_a{a:g}"


def dkey(r):
    return f"D_r{r}"


def kkey(r, k, t):
    return f"K_r{r}_k{k}_t{t:g}"


def label(s):
    return (f"rank {s['rank']} alpha {s['alpha']:g} denoise {s['denoise']:g} knn w {s['knn_weight']:g} "
            f"k {s['knn_k']} temp {s['knn_temp']:g}")


class PartsModel(TransferKNNModel):
    """Sub 2 at one SVD rank, with ridges for several alphas and KNN terms for several (k, temp).
    predict() = the first alpha / (k, temp) with the class's denoise and KNN weight (rank 512, alpha 1e4,
    (30, 0.05) = the port's setting); parts() returns every part."""

    def __init__(self, rank, alphas, kts):
        self.rank, self.alphas, self.kts = rank, tuple(alphas), tuple(kts)
        self.alpha = self.alphas[0]
        self.knn_k, self.knn_temp = self.kts[0]

    def fit(self, pool):
        from src.models.sub1_transfer import transfer_masked_ridge
        super().fit(pool)   # SVD, features and ridges for alphas[0]; KNN references
        self.models_by_alpha = {self.alphas[0]: self.models}
        if len(self.alphas) > 1:
            with threadpool_limits(limits=4):
                queries = np.array([i for i in range(len(pool)) if self.meta_line[i] in SCORED_LINES_SET])
                donors = self.donor_rows([(self.meta_line[i], self.meta_gene[i]) for i in queries])
                keep = (donors >= 0).any(axis=1)
                queries, donors = queries[keep], donors[keep]
                x, base, scale, _ = self.donor_features(donors)
                residual = (self.TRUE_SCORED[queries] - base) / scale[:, None]
                for a in self.alphas[1:]:
                    self.models_by_alpha[a] = {
                        line: transfer_masked_ridge(x[self.meta_line[queries] == line],
                                                    residual[self.meta_line[queries] == line], a)
                        for line in SCORED_LINES}
        return self

    def parts(self, queries):
        entries = list(zip(queries["line"], queries["target_gene"]))
        out = {}
        with threadpool_limits(limits=4):
            x, base, scale, projected = self.donor_features(self.donor_rows(entries))
            lines = np.array([line for line, _ in entries])
            for a, models in self.models_by_alpha.items():
                T = base.astype(np.float64).copy()
                for line in SCORED_LINES:
                    m = lines == line
                    if m.any():
                        T[m] += models[line].predict(x[m]) * scale[m, None]
                out[tkey(self.rank, a)] = T
            out[dkey(self.rank)] = projected.astype(np.float64) - base
        for k, t in self.kts:
            self.knn_k, self.knn_temp = k, t
            out[kkey(self.rank, k, t)] = self.knn_predict(entries).astype(np.float64)
        self.knn_k, self.knn_temp = self.kts[0]
        for key, v in out.items():
            if not np.isfinite(v).all():
                raise ValueError(f"{key}: non-finite part")
        return out


def combine(parts, s):
    P = parts[tkey(s["rank"], s["alpha"])] + s["denoise"] * parts[dkey(s["rank"])]
    if s["knn_weight"]:
        P = P + s["knn_weight"] * parts[kkey(s["rank"], s["knn_k"], s["knn_temp"])]
    return P


# ------------------------------------------------------------------------------------------- check

def check():
    """The parameterised port (class attributes) reproduces sub 2's OOF bit for bit on repeat 0 / fold 0."""
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    part = folds[(folds["repeat"] == 0) & (folds["fold"] == 0)]
    hidden = part["row"].to_numpy()
    P, _, _ = cv._fit_predict(TransferKNNModel, comp.train, np.setdiff1d(np.arange(len(comp.train)), hidden),
                              comp.train.meta.iloc[hidden], "port rep0 f0")
    ref = np.load(cv.PREDS_DIR / BASE / "oof.npy")[part.index.to_numpy()]
    same = bool(np.array_equal(P, ref))
    print(f"parameterised port vs {BASE} OOF (rep 0 fold 0): {'IDENTICAL' if same else 'DIFFERS'} "
          f"(max |diff| {np.max(np.abs(P - ref)):.1e})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "port_check.json").write_text(json.dumps({"identical": same, "max_abs_diff": float(np.max(np.abs(P - ref)))}))
    if not same:
        raise SystemExit("PORT CHECK FAILED")


# -------------------------------------------------------------------------------------------- grid

def grid():
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    train = comp.train
    n = len(folds)
    parts = {}
    started = time.time()
    for (r, f), part in folds.groupby(["repeat", "fold"], sort=True):
        hidden = part["row"].to_numpy()
        idx = part.index.to_numpy()
        for rank in RANKS:
            _, _, model = cv._fit_predict(lambda: PartsModel(rank, ALPHAS, KNN_KT), train,
                                          np.setdiff1d(np.arange(len(train)), hidden), train.meta.iloc[hidden],
                                          f"rep {r} f{f} r{rank}")
            for key, v in model.parts(cv.queries_of(train.meta.iloc[hidden])).items():
                parts.setdefault(key, np.full((n, v.shape[1]), np.nan, dtype=np.float64))[idx] = v
    for key, v in parts.items():
        if not np.isfinite(v).all():
            raise ValueError(f"{key}: rows missing")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "parts.npz", **{k: v.astype(np.float32) for k, v in parts.items()})
    print(f"grid done in {(time.time() - started) / 60:.1f} min: {len(parts)} parts -> {OUT / 'parts.npz'}")


# ------------------------------------------------------------------------------------------ select

def network():
    """The step-3 network: the 3f ensemble if 3f was kept, else a3_mlp_3d_avg10 (pre-registered)."""
    if ENSEMBLE_JSON.exists() and json.loads(ENSEMBLE_JSON.read_text()).get("kept"):
        return "mlp_ens_3d_dd"
    return "a3_mlp_3d_avg10"


def masked_center(Z, mask):
    Z = np.where(mask, Z, 0.0)
    return np.where(mask, Z - (Z.sum(axis=1) / mask.sum(axis=1))[:, None], 0.0)


def blend_scores(Pa, B, yc, BB, By, has):
    """Per-row Pearson of (1 - w) zrow(Pa) + w zrow(net) with Y for every w in GRID, from row dot products
    (masked centring is linear, so the blend's centred row is (1 - w) A + w B). B = masked-centred zrow(net),
    yc = masked-centred Y with unit norm per row, has = mask of observed Y."""
    A = masked_center(zrow(Pa), has)
    AA, AB, Ay = (A * A).sum(1), (A * B).sum(1), (A * yc).sum(1)
    w = GRID[:, None]
    num = (1 - w) * Ay + w * By
    den = np.sqrt((1 - w) ** 2 * AA + w ** 2 * BB + 2 * w * (1 - w) * AB)
    return (num / den).astype(np.float32)


def select():
    net = network()
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    Y = comp.train.Y[folds["row"].to_numpy()]
    genes = folds["target_gene"].to_numpy()
    rep = folds["repeat"].to_numpy()
    r0, r1 = rep == 0, rep == 1
    has = ~np.isnan(Y)
    yc = masked_center(np.nan_to_num(Y), has)
    yc = yc / np.sqrt((yc * yc).sum(1))[:, None]
    B = masked_center(zrow(np.load(cv.PREDS_DIR / net / "oof.npy")), has)
    BB, By = (B * B).sum(1), (B * yc).sum(1)
    parts = dict(np.load(OUT / "parts.npz"))
    parts = {k: v.astype(np.float64) for k, v in parts.items()}
    S_all = settings()

    # plumbing: the default from the parts = sub 2's OOF; the fast scorer = blend.analyse's scores
    P0 = combine(parts, DEFAULT)
    ref = np.load(cv.PREDS_DIR / BASE / "oof.npy").astype(np.float64)
    cv_p0, cv_ref = cv.mean_pearson(P0, Y), cv.mean_pearson(ref, Y)
    R = analyse(net, verbose=False)
    S0 = blend_scores(P0, B, yc, BB, By, has)
    plumb = {"allclose": bool(np.allclose(P0, ref, atol=PLUMB_TOL)), "max_abs_diff": float(np.max(np.abs(P0 - ref))),
             "cv_parts": cv_p0, "cv_sub2": cv_ref, "cv_ok": abs(cv_p0 - cv_ref) <= PLUMB_TOL,
             "scorer_max_diff_vs_analyse": float(np.max(np.abs(S0 - R["S"])))}
    plumb["passed"] = plumb["allclose"] and plumb["cv_ok"] and plumb["scorer_max_diff_vs_analyse"] < 1e-4
    print(f"plumbing: default from parts vs {BASE}: max |diff| {plumb['max_abs_diff']:.1e}, CV {cv_p0:.6f} vs "
          f"{cv_ref:.6f}; fast scorer vs blend.analyse max |diff| {plumb['scorer_max_diff_vs_analyse']:.1e} -> "
          f"{'PASSED' if plumb['passed'] else 'FAILED'}")
    OUT.mkdir(parents=True, exist_ok=True)
    if not plumb["passed"]:
        (OUT / "selection.json").write_text(json.dumps({"plumbing": plumb}, indent=1))
        raise SystemExit("PLUMBING CHECK FAILED")

    started = time.time()
    S = np.stack([blend_scores(combine(parts, s), B, yc, BB, By, has) for s in S_all])   # (n_set, n_w, n_rows)
    print(f"scored {len(S_all)} settings x {len(GRID)} weights in {time.time() - started:.0f} s")
    flat = S.reshape(-1, S.shape[2])

    def best(rows):   # first max: setting order (default first), then smallest w
        return int(np.argmax(flat[:, rows].mean(axis=1)))

    def unflat(i):
        return S_all[i // len(GRID)], float(GRID[i % len(GRID)])

    c0 = best(r0)
    c_all = best(np.ones(len(folds), bool))
    cf = np.full(len(folds), np.nan)
    splits = []
    for tr, te in cv.gene_splits(folds):
        k = best(tr)
        cf[te] = flat[k, te]
        s, w = unflat(k)
        splits.append({"setting": s, "w": w})
    Rcf = R["cf_rows"]
    k1 = boot(flat[c0, r1] - R["S"][R["i0"], r1], genes[r1])
    d = cf - Rcf
    k2 = boot(d, genes)
    k3 = {"rep0": boot(d[r0], genes[r0]), "rep1": boot(d[r1], genes[r1])}
    crit = {"K1 rep1 c0 - R > 2 SE": k1["z"] > 2, "K2 cross-fitted - R > 2 SE": k2["z"] > 2,
            "K3 > 0 each repeat": k3["rep0"]["diff"] > 0 and k3["rep1"]["diff"] > 0}
    kept = all(crit.values())
    s_all, w_all = unflat(c_all)
    s0, w0 = unflat(c0)
    flags = {"edge_axes": [a for a, e in EDGES.items() if s_all[a] in e and not (a in ("knn_k", "knn_temp")
                                                                                and s_all["knn_weight"] == 0)],
             "all_rows_differs_from_c0": c_all != c0}
    # diagnostics: best single-axis moves from the default (blend at the cross-fitted w of R)
    top = np.argsort(-flat.mean(axis=1))[:10]
    res = {"date": time.strftime("%Y-%m-%d"), "network": net, "reference": "blend of sub 2 as is with the network, "
           "cross-fitted (src.blend.analyse)", "n_settings": len(S_all), "plumbing": plumb,
           "R": {"cv": float(Rcf.mean()), "rep0": float(Rcf[r0].mean()), "rep1": float(Rcf[r1].mean()),
                 "w0": R["rule5"]["w0"], "split_w": R["split_w"]},
           "c0": {"setting": s0, "w": w0, "rep1": float(flat[c0, r1].mean())},
           "all_rows": {"setting": s_all, "w": w_all, "cv": float(flat[c_all].mean())},
           "splits": splits, "cf": {"cv": float(cf.mean()), "rep0": float(cf[r0].mean()), "rep1": float(cf[r1].mean())},
           "K1": k1, "K2": k2, "K3": k3, "criteria": crit, "kept": bool(kept), "flags": flags,
           "top10_all_rows": [{"setting": unflat(i)[0], "w": unflat(i)[1], "cv": float(flat[i].mean())} for i in top]}
    (OUT / "selection.json").write_text(json.dumps(res, indent=1, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x)))
    np.savez(OUT / "selection_rows.npz", cf=cf.astype(np.float32), c0=flat[c0].astype(np.float32),
             c_all=flat[c_all].astype(np.float32), R_cf=Rcf.astype(np.float32))
    print(f"\nnetwork {net}; R (sub 2 as is) cross-fitted {Rcf.mean():.4f} (rep0 {Rcf[r0].mean():.4f}, "
          f"rep1 {Rcf[r1].mean():.4f}), w0 {R['rule5']['w0']:.2f}")
    print(f"c0 (repeat 0): {label(s0)}, w {w0:.2f}")
    print(f"all rows:      {label(s_all)}, w {w_all:.2f}, CV {flat[c_all].mean():.4f}")
    for i, sp in enumerate(splits):
        print(f"  split {i}: {label(sp['setting'])}, w {sp['w']:.2f}")
    print(f"K1 repeat 1, c0 - R: {fmt(k1)}")
    print(f"K2 cross-fitted {cf.mean():.4f} - R: {fmt(k2)}")
    print(f"K3 rep0 {fmt(k3['rep0'])}, rep1 {fmt(k3['rep1'])}")
    print("criteria: " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in crit.items())
          + f"  ->  {'KEPT' if kept else 'NOT KEPT'}")
    print(f"flags: edge axes {flags['edge_axes']}, all-rows selection differs from c0: {flags['all_rows_differs_from_c0']}")
    print("top 10 on all rows (inflated, diagnostic):")
    for t in res["top10_all_rows"]:
        print(f"  {t['cv']:.4f}  {label(t['setting'])}, w {t['w']:.2f}")
    return res


# ------------------------------------------------------------------------------------ refit, decide

def refit():
    """Only if 3c was kept: the all-rows selection as preds/sub2_3c (OOF from the parts, val + test fitted)."""
    sel = json.loads((OUT / "selection.json").read_text())
    if not sel.get("kept"):
        raise SystemExit("3c was not kept: sub 2 stays as is")
    s = sel["all_rows"]["setting"]
    comp = cv.load_data()
    train = comp.train
    parts = {k: v.astype(np.float64) for k, v in np.load(OUT / "parts.npz").items()}
    out = cv.PREDS_DIR / NAME
    out.mkdir(parents=True, exist_ok=True)
    preds = {"oof": combine(parts, s)}
    make = lambda: PartsModel(s["rank"], (s["alpha"],), ((s["knn_k"], s["knn_temp"]),))
    val_rows = np.flatnonzero(comp.fold == "val")
    _, _, m = cv._fit_predict(make, train, np.flatnonzero(comp.fold == "train"), train.meta.iloc[val_rows], "val")
    preds["val"] = combine(m.parts(cv.queries_of(train.meta.iloc[val_rows])), s)
    _, _, m = cv._fit_predict(make, train, np.arange(len(train)), comp.test, "test")
    preds["test"] = combine(m.parts(cv.queries_of(comp.test)), s)
    for part, P in preds.items():
        if not np.isfinite(P).all() or (np.ptp(P, axis=1) == 0).any():
            raise ValueError(f"{part}: non-finite or constant rows")
        np.save(out / f"{part}.npy", P.astype(np.float32))
    config = {"base_model": BASE, **s, "scale_floor": 0.03, "svd_n_iter": 3, "svd_seed": 0,
              "selection": "step 3c, (setting, w) chosen jointly for the blend with " + sel["network"]}
    (out / "config.json").write_text(json.dumps({"model": NAME, "config": config, "folds": cv.folds_hash(),
                                                 "repeats": [0, 1], "val": True, "test": True,
                                                 "date": time.strftime("%Y-%m-%d")}, indent=2))
    scores = cv.score(NAME)
    c = cv.compare(NAME, BASE)["CV all"]
    cv.log_experiment(NAME, config, scores, notes=(
        f"step 3c: sub 2 re-tuned for the blend with {sel['network']} (567 settings, (setting, w) chosen jointly; "
        f"K1 {fmt(sel['K1'])}, K2 cross-fitted {sel['cf']['cv']:.4f} vs R {sel['R']['cv']:.4f}: {fmt(sel['K2'])}); "
        f"alone vs {BASE}: {c['diff']:+.4f} ± {c['se']:.4f} (not the target)"))


def decide(incumbent="blend_sub2_a3mlp_3d_avg10"):
    """Piece 3 when 3c was kept: the three win criteria vs the incumbent on honest rows (3c's cross-fitted
    selection, setting and w chosen out of fold; repeat 1 at c0 vs the incumbent at its repeat-0 w)."""
    sel = json.loads((OUT / "selection.json").read_text())
    rows = np.load(OUT / "selection_rows.npz")
    comp = cv.load_data()
    folds = cv.load_folds(comp)
    genes = folds["target_gene"].to_numpy()
    rep = folds["repeat"].to_numpy()
    r0, r1 = rep == 0, rep == 1
    inc_cfg = json.loads((cv.PREDS_DIR / incumbent / "config.json").read_text())["config"]
    inc = analyse(inc_cfg["mlp"], verbose=False)
    if not np.allclose(inc["cf_pred"], np.load(cv.PREDS_DIR / incumbent / "oof.npy"), atol=1e-5):
        raise ValueError("incumbent: recomputed cross-fitted OOF differs from the saved one")
    d = rows["cf"].astype(np.float64) - inc["cf_rows"]
    res = {"incumbent": incumbent, "kept_3c": sel["kept"], "network": sel["network"],
           "cv_new": float(rows["cf"].mean()), "cv_incumbent": float(inc["cf_rows"].mean()),
           "all": boot(d, genes), "rep0": boot(d[r0], genes[r0]), "rep1": boot(d[r1], genes[r1]),
           "rep1_w0": boot(rows["c0"][r1].astype(np.float64) - inc["S"][inc["i0"], r1], genes[r1])}
    res["win"] = {"cf > 2 SE": res["all"]["z"] > 2,
                  "positive each repeat": res["rep0"]["diff"] > 0 and res["rep1"]["diff"] > 0,
                  "rep1 w0 > 2 SE": res["rep1_w0"]["z"] > 2}
    res["won"] = bool(all(res["win"].values()))
    (OUT / "decision.json").write_text(json.dumps(res, indent=1, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x)))
    print(f"honest final blend (3c cross-fitted selection) {res['cv_new']:.4f} vs {incumbent} {res['cv_incumbent']:.4f}: "
          f"{fmt(res['all'])}; rep0 {fmt(res['rep0'])}, rep1 {fmt(res['rep1'])}; repeat 1 at w0 {fmt(res['rep1_w0'])}")
    print("win criteria: " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in res["win"].items())
          + f"  ->  {'WINS' if res['won'] else 'does not win'}")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("check", "grid", "select", "refit", "decide"))
    a = p.parse_args(argv)
    {"check": check, "grid": grid, "select": select, "refit": refit, "decide": decide}[a.command]()


if __name__ == "__main__":
    main()
