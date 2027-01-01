# Report notes: knockdown-response prediction

Running draft for the final report and presentation. Grading: originality of approach + final performance.

## Problem framing
Predict a knockdown's response in one cell line from (a) the same knockdown in other lines and (b) other knockdowns in the same line. Metric: mean per-entry Pearson over 500 scored genes.

## Validation
<!-- How the folds are built, why the provided val fold underestimates test, CV vs public agreement. -->
**Donor-matched folds** (`src/cv.py`, `cv/folds.csv`, seed 8245, 5 folds × 2 repeats, 1,144 held-out entries per repeat).
- **Why not hide k lines per gene:** train genes have already lost 1–3 scored lines to the test, so hiding k ∈ {1,2,3} of their train lines leaves too few donors. Held-out entries would have 1/2/3 scored-line donors 72/24/4 %, against 33/46/21 % in the test. That is harder even than the provided val fold (60/31/9 %).
- **Design:** one scored-line entry is hidden per selected gene, and genes are chosen so the held-out entries match the test entry by entry. Achieved vs test:

  | Per-entry share (%) | CV | Test |
  |---|---|---|
  | Scored donors 1/2/3 | 33.0/45.8/21.2 | 32.9/45.8/21.2 |
  | Extra-line donors 0/1/2 | 9.4/6.6/84.0 | 9.5/6.6/84.0 |
  | Target line K562/RPE1/Jurkat/HepG2 | 25.4/24.6/25.3/24.7 | 24.8/25.2/25.1/24.9 |
  | Partner line (K562↔Jurkat, RPE1↔HepG2) is a donor, by donors 1/2/3 | 33.2/63.2/100 | 33.3/63.2/100 |

  Every fold matches to within ~1 point on donors and extra donors, and ~2 on lines.
- **Caveat: all 3-donor CV entries come from the same 243 genes**, the only ones with 4 train lines; each repeat hides a different line of them. The 3-donor stratum (21 % of the CV weight) therefore rests on 243 genes.
- **Per-gene shares cannot match:** CV gives 21/46/33 % hidden lines (1/2/3) against the test's 38/42/20 %. A test gene hidden in h lines contributes h entries, a CV gene contributes one, and the metric averages over entries.
- **Isolation:** a hidden entry vanishes from its fold. Models only receive the pool (no label, donor, KNN reference, SVD or scaling from it), and queries carry only test.csv's columns (no n_cells).
- **Why the provided val fold underestimates the test:** with the train-fold pool its entries have 1/2/3 scored donors 60/31/9 % (test 33/46/21 %), and the partner line is a donor for 51 % of entries (test 61 %).

**Calibration** (from `experiments.csv`). CV lands within 0.0015 of public for all four submitted models and ranks them the same way; val is 0.009–0.017 low. The target was ±0.01–0.015, since public carries ~0.01 of gene-sampling noise, so part of this closeness is luck.

| Model | CV (rep0 / rep1) | Val | Public |
|---|---|---|---|
| Donor mean | 0.4398 (0.4483 / 0.4313) | 0.4290 | 0.43826 |
| Sub 1 transfer | 0.6016 (0.6124 / 0.5908) | 0.5854 | 0.60227 |
| Sub 2 transfer + KNN | 0.6263 (0.6347 / 0.6179) | 0.6107 | 0.62539 |
| Sub 2 + 3-seed MLP blend (submission 3) | 0.6533 (0.6611 / 0.6454) | 0.6358 | 0.65194 |

The absolute CV moves by ~0.02 between repeats (different genes), but paired differences agree. Sub 2 − sub 1 is +0.0247 ± 0.0017 overall (gene-level bootstrap SE), +0.0223 on repeat 0 and +0.0271 on repeat 1; on public it is +0.0231. **Compare models by paired differences, not by absolute CV.** A difference counts as real only if it exceeds 2 gene-level bootstrap SEs (2,000 resamples of genes, each gene's rows kept together).

## Approach
<!-- The current final pipeline, kept up to date. -->
Current best (CV): `blend_sub2_mlpens`, CV 0.6632 (rep0 0.6708, rep1 0.6557), val 0.6453; +0.0017 ± 0.0004 over submission 4's blend. It blends two model families. Every row of each model is standardised, then mixed as 0.25 × sub 2 + 0.75 × MLP ensemble:
- **Sub 2:** gene-specific ridge transfer + SVD denoising + in-line KNN; CV 0.6263, public 0.62539 (re-tuning it for the blend, step 3c, gained nothing).
- **A two-recipe MLP ensemble** (`mlp_ens_3d_dd`, CV 0.6592): the equal-weight mean of the row-standardised predictions of two 10-seed networks. Both are the A3 MLP widened and strongly weight-decayed (source profile + line one-hot, 2×1024, dropout 0.2, AdamW weight decay 0.3, Pearson loss, 60 epochs, each seed predicting the mean of its row-standardised predictions at epochs 51–60): `a3_mlp_3d_avg10` (CV 0.6562) as is, and `a3_mlp_3e_dd_avg10` (CV 0.6578) trained with donor dropout (each donor dropped with p 0.3 per training row and epoch, keeping ≥ 1).

Submission 5 = the current best above (`submissions/submission_5.csv`, written 2026-12-07, not uploaded yet). Last uploaded: submission 4 = `blend_sub2_a3mlp_3d_avg10` (the same blend with `a3_mlp_3d_avg10` alone, w 0.70), CV 0.6615, public 0.65984.

The weight is validated by cross-fitting over gene-grouped splits (`src/blend.py`, `cv.gene_splits`). All models run through `src/cv.py` and write OOF/val/test predictions to `preds/<model>/`.

## Originality
<!-- Ideas that are ours, with the evidence that they helped. -->
- **Donor-matched, test-shaped CV:** one hidden entry per gene, with genes chosen to reproduce the test's per-entry donor structure (see Validation). Evidence: CV is within 0.0015 of public for four models where the provided val fold is 0.009–0.017 low, and the naive k-line hiding would have had 72 % one-donor entries instead of 33 %.
- **Blend of two model families, with the weight validated across genes:** an explicit linear transfer plus in-line KNN, and a nonlinear MLP trained directly on the metric (a Pearson loss). The two have similar CV but different errors: the correlation of their per-entry scores is only 0.86–0.88. The blend weight is cross-fitted over gene-grouped splits, because genes recur across CV repeats, so a row-level split would leak. Evidence: blend − sub 2 = +0.0270 ± 0.0018 (cross-fitted). The weight is stable: 0.60 on repeat 0, 0.60 on repeat 1, and 0.55–0.60 across the 5 gene splits.

- **Variance reduction as the main lever for a noisy Pearson-loss network** (step 3a): extra regularisation (dropout 0.35/0.5) hurts at every epoch count, while averaging the network's predictions helps everywhere:
  - over its own late checkpoints: +0.0018 ± 0.0006 on fresh seeds;
  - over seeds: +0.0074 from 3 to 10 seeds.
  The seed-scaling curve was predicted before measuring with a 1/N variance model: +0.0034 / +0.0060 predicted for 5 / 10 seeds, +0.0041 / +0.0074 measured. The checkpoint-averaging recipe was chosen by a pre-registered selection with a gene-grouped cross-fit, then confirmed on 7 seeds that the selection never saw.

- **Weight decay as a variance reducer for a scale-invariant loss** (step 3d): with a Pearson loss the output scale is free, and strong AdamW decay (0.3, vs A3's 1e-4) together with a wider layer (1024) gives +0.0078 ± 0.0012 at 3 seeds, +0.0066 ± 0.0009 on 7 fresh seeds and +0.0063 at 10 seeds. Single snapshots get slightly *worse*; the gain appears only after checkpoint averaging, which fits the reading that decay raises the effective learning rate and diversifies the snapshots. Learning-rate decay (cosine), weight averaging (SWA) and input standardisation did not help; all were pre-registered with fixed candidate sets and the same K1–K4 criteria.

- **Mixing two training recipes beats averaging more seeds of one** (step 3f): donor dropout failed as a *replacement* recipe (its gain shrank from +0.0061 per seed to +0.0016 at 7 seeds, step 3e), but as a co-member it adds diversity that seed averaging cannot. Evidence (`preds/mlp_recipe/3f/control20.json`): at the same 20 networks, the two-recipe ensemble beats 20 seeds of one recipe by +0.0022 ± 0.0006 (rep0 +0.0019, rep1 +0.0025), and its blend with sub 2 by +0.0015 ± 0.0005, while going from 10 to 20 seeds of one recipe adds only +0.0008 ± 0.0002 (network) and +0.0002 ± 0.0002 (blend). Caveat: the ensemble was proposed after the 3e results were seen (not pre-registered); the 20-seed control was pre-registered before it ran.

## Experiments log
<!-- One entry per experiment:
### YYYY-MM-DD: <name>
- Idea / why:
- What was done:
- CV: x.xxxx (Δ vs previous best) | val: | public:
- Decision: kept / dropped, and why
-->

### Before this project setup
- Submission 1: gene-specific ridge transfer + SVD denoising. Val 0.5854, public 0.60227.
- Submission 2: submission 1 + in-line KNN term. Val 0.6107, public 0.62539.
- Assignment 3: MLP with per-entry Pearson loss, dropout 0.2: val 0.6089. XGBoost long format: val 0.5442.

### 2026-12-06: donor_mean (sample-submission rule, calibration point)
- Idea / why: the simplest donor model, with a known public score, to calibrate the new CV.
- What was done: mean of the same knockdown in every other line of the pool. Fitted on all of train, it reproduces `sample_submission.csv` (max |diff| 4.9e-06).
- CV: 0.4398 (rep0 0.4483, rep1 0.4313) | val: 0.4290 | public: 0.43826
- Decision: kept as baseline and fallback for constant rows.

### 2026-12-06: sub1_transfer (submission 1 re-scored on the new CV)
- Idea / why: gene-specific ridge transfer from donor SVD profiles + SVD denoising.
- What was done: ported unchanged to `src/models/sub1_transfer.py`. The port check passed: val 0.5854 equals the notebook, and the test predictions equal `submission_1.csv` (row r 1.000000).
- CV: 0.6016 (rep0 0.6124, rep1 0.5908); Δ vs donor_mean +0.1618 ± 0.0041 | val: 0.5854 | public: 0.60227
- Decision: kept as a component.

### 2026-12-06: sub2_transfer_knn (submission 2 re-scored on the new CV)
- Idea / why: adds an in-line KNN term, so knockdowns similar in the donor lines share their target-line responses.
- What was done: ported unchanged to `src/models/sub2_transfer_knn.py`. The port check passed: val 0.6107 equals the notebook, and the test predictions match `submission_2.csv` (row r 1.000000; 2 of 3,278 rows differ by more than 1e-3, from near-ties in the KNN neighbour cut).
- CV: 0.6263 (rep0 0.6347, rep1 0.6179); Δ vs sub1 +0.0247 ± 0.0017 (14.7 SE; both repeats agree) | val: 0.6107 | public: 0.62539
- Decision: current best and the reference for step 2. The CV ranks sub 1 < sub 2, as the public LB does.

### 2026-12-06: a3_mlp (Assignment 3 MLP ported, seed 8245)
- **Idea / why:** a second model family with a val score similar to sub 2 (0.609 vs 0.611) but a different form: nonlinear, trained on the metric itself (a per-entry Pearson loss). It is the ingredient for the blend (strategy idea 1.1).
- **What was done:**
  - `src/models/a3_mlp.py` is a copy of `q1_1.py` / `q1_2.py`, unchanged apart from the plumbing: the source profile over the 500 scored genes + a line one-hot as inputs, 2×512, dropout 0.2, AdamW (lr 1e-3, weight decay 1e-4), batch 64, a fixed 40 epochs, CPU.
  - The port check passed exactly: val best 0.6089 (epoch 33) and 0.6051 at epoch 40, both as in the assignment.
  - The predictions always come from epoch 40: the best epoch was chosen on val labels.
- **CV:** 0.6210 (rep0 0.6278, rep1 0.6141). Δ vs sub 2: −0.0053 ± 0.0032, not significant. Val: 0.6051.
- **Seed noise** (CV folds only): seed 8245 CV 0.6210, seed 1 0.6257, seed 2 0.6245. The range is 0.0047 and the SD 0.0024, above the 0.003 flag set in advance. Our official seed is the worst of the three. Its difference vs sub 2 ranges from −0.0053 to −0.0006 depending on the seed alone.
- **Decision:** kept as a component, but a single seed is too noisy to compare or submit. Seeds are averaged (next entry).

### 2026-12-06: blend_sub2_a3mlp (sub 2 + single-seed MLP)
- **Idea / why:** two families with similar CV and different errors (per-entry score correlation 0.858), so averaging them should cancel part of each one's errors (L9 stacking).
- **What was done:**
  - `src/blend.py`: z-score each row of each model, then (1−w)·sub2 + w·MLP, with w on a grid of 0.05.
  - Rule 5: w was tuned on repeat 0 and confirmed on repeat 1.
  - Rule 3: w was cross-fitted over 5 gene-grouped splits (`cv.gene_splits`: all rows of a gene, both repeats, on one side). The cross-fitted OOF is the reported CV.
  - Val and test use the w fitted on all OOF rows.
- **CV:** 0.6461 (rep0 0.6534, rep1 0.6387). Val: 0.6305.
  - Blend − sub 2: +0.0198 ± 0.0014 (rep0 +0.0187, rep1 +0.0208). Blend − MLP: +0.0251 ± 0.0019.
  - w = 0.45 on repeat 0, on repeat 1 and in all 5 splits.
  - With the MLP's seed 1 or seed 2 instead: CV 0.6485 / 0.6483, w 0.50; Δ vs sub 2 +0.0222 / +0.0221.
- **Decision:** wins clearly, but not used for the submission because of the seed-noise flag (decided in advance). It is superseded by the seed-averaged version.

### 2026-12-06: a3_mlp_avg3 (MLP averaged over seeds 8245, 1, 2)
- **Idea / why:** idea 1.4 (deep ensembles, L10). It was triggered by the seed-noise flag.
- **What was done:**
  - Val and test fits for seeds 1 and 2. Their refitted OOF predictions are bit-identical to the noise run, so the training is deterministic.
  - Each seed's predictions are row-standardised, then averaged (oof, val and test).
- **CV:** 0.6409 (rep0 0.6487, rep1 0.6331). Val: 0.6224.
  - vs the single seed: +0.0199 ± 0.0014 (val +0.0173 ± 0.0016).
  - vs sub 2: +0.0146 ± 0.0029 (+5.0 SE, positive on both repeats).
  - The gain is 4 times the seed range. Averaging does more than remove the luck of one seed: the single network is high-variance, and averaging cuts that variance.
- **Decision:** kept. It is now the best single model. More seeds and other variance reduction belong to step 4.

### 2026-12-06: blend_sub2_a3mlp_avg3 (sub 2 + seed-averaged MLP) → submission 3
- **Idea / why:** the same blend as above, with the less noisy MLP.
- **What was done:** the same procedure as `blend_sub2_a3mlp`.
  - w = 0.60 on repeat 0 and on repeat 1, and 0.55–0.60 across the 5 gene splits; 0.60 for test.
  - All three win criteria, fixed in advance, hold:
    - cross-fitted Δ > 2 SE overall;
    - positive on each repeat;
    - the repeat-0 weight beats sub 2 by > 2 SE on repeat 1 (+0.0279 ± 0.0028).
- **CV:** 0.6533 (rep0 0.6611, rep1 0.6454). Val: 0.6358. Public: 0.65194 (submitted 2026-12-06, rank 12; CV − public = +0.0014).
  - Blend − sub 2: +0.0270 ± 0.0018 (rep0 +0.0264, rep1 +0.0275; val +0.0251).
  - Blend − MLP avg3: +0.0124 ± 0.0012.
  - Blend − single-seed blend: +0.0072 ± 0.0008.
  - By scored donors 1/2/3: 0.6436 / 0.6515 / 0.6721. By line, K562 0.7078, RPE1 0.6808, Jurkat 0.5832, HepG2 0.6415. Jurkat is still the weakest.
- **Decision:** kept. Submitted as `submissions/submission_3.csv`: public 0.65194, up from 0.62539. On the leaderboard, blend − sub 2 = +0.0266, against the CV prediction of +0.0270.

### 2026-12-06: step 3a (regularise the A3 MLP, then scale seeds): predictions and criteria, written before any run
- **Prediction (1/N variance model).** Model: score(N) = s∞ − c/N, fitted on the mean single-seed CV (0.6237, seeds 8245/1/2) and the 3-seed average (0.6409). This gives c = 0.0258 and s∞ = 0.6495.
  - 5 seeds: **0.6443, +0.0034** over the 3-seed average. 10 seeds: **0.6469, +0.0060**.
  - The strategy's +0.004 / +0.007 used seed 8245 alone, the worst seed (c = 0.0299). It is kept as an upper estimate.
  - After blending with sub 2, expect about 0.35× of this (step 2: +0.0199 on the MLP gave +0.0072 on the blend), i.e. **+0.001 / +0.002**. Seed scaling alone should therefore not reach the +0.005 needed for a new submission.
  - Consistency check from existing files: the model predicts **0.6366** for the mean 2-seed average. Measured afterwards: 0.6358 / 0.6351 / 0.6379, **mean 0.6363**.
- **Regularisation pass, fixed in advance.**
  - Each candidate is a 3-seed average over seeds 8245/1/2, with each seed trained 60 epochs at dropout {0.2, 0.35, 0.5}.
  - The 21 candidates, in tie-break order:
    1. the baseline: dropout 0.2, epoch 40;
    2. the other 14 combinations of epochs {25, 33, 40, 50, 60} × dropout;
    3. checkpoint averages over the last 5 or 10 epochs ending at each dropout's best listed epoch.
  - The best epoch is always chosen on the selection rows.
  - **Selection:** c0 = the best candidate on repeat 0. Keep it only if:
    - K1: c0 − baseline on repeat 1 > 2 SE;
    - K2: the gene-grouped cross-fitted selection − baseline > 2 SE;
    - K3: that difference is > 0 on each repeat.
  - Otherwise the recipe stays at the baseline.
  - **Blend-conflict flag:** if the recipe is kept but its 3-seed blend with sub 2 is below submission 3's blend, it is not used for a submission.
- **Seed scaling.**
  - Both recipes are run on seeds 3–9. The fresh-seed test of the recipe is its 7-seed average on seeds 3–9 against the baseline's.
  - Re-blends of the 5- and 10-seed averages must pass the three win criteria against sub 2 **and** against submission 3's blend. A submission is written only if the CV gain over submission 3 is ≳ 0.005.
- **N for later MLP work:** measured on the chosen recipe's 10 seeds split into disjoint sets.
  - N = 3 if the three disjoint 3-seed averages span ≤ 0.0015 CV;
  - otherwise N = 5 if the two disjoint 5-seed averages differ by ≤ 0.0015;
  - otherwise N = 10.
- **Per-line blend weights (side test):** kept if the cross-fitted per-line blend − the single-weight blend > 2 SE and > 0 on each repeat.

### 2026-12-06: step 3a results, part 1: regularisation pass (`src/models/a3_mlp_reg.py`)
Numbers come from `preds/a3_mlp_reg/selection.json` and `plumbing_check.json`. These are intermediate results, so they are not in `experiments.csv` (rule 4).
- **What was done:** 9 runs of 60 epochs (dropout 0.2 / 0.35 / 0.5 × seeds 8245, 1, 2). The OOF predictions were saved at every epoch from 16 to 60, row-standardised, in float16.
- **Plumbing check passed:**
  - The float32 epoch-40 OOF is bit-identical to step 2's for all 3 seeds.
  - The 3-seed CV rebuilt from float16 is 0.640890, against 0.640890 for `a3_mlp_avg3` (|diff| 6e-08).
- **3-seed CV, Δ vs the baseline (dropout 0.2, epoch 40, CV 0.6409), gene bootstrap:**

  | | e25 | e33 | e40 | e50 | e60 | last-10 avg ending at 40 | at 60 |
  |---|---|---|---|---|---|---|---|
  | dropout 0.2 | −0.0017 | −0.0009 | 0 | +0.0003 | +0.0008 | +0.0028 (4.9 SE) | **+0.0032 (4.6 SE)** |
  | dropout 0.35 | −0.0084 | −0.0054 | −0.0026 | −0.0017 | +0.0002 | −0.0022 | +0.0009 |
  | dropout 0.5 | −0.0216 | −0.0179 | −0.0163 | −0.0129 | −0.0114 | −0.0158 | −0.0104 |

- **Selection:** c0 on repeat 0 = **dropout 0.2, mean of epochs 51–60** (rep0 0.6529 vs 0.6487).
  - K1, repeat 1: +0.0022 ± 0.0011 (+2.1 SE): passes, but only just.
  - Cross-fitted selection: all 5 gene splits pick the same candidate. CV 0.6441 (rep0 0.6529, rep1 0.6353).
  - K2: +0.0032 ± 0.0007 (+4.6 SE). K3: +0.0042 on repeat 0, +0.0022 on repeat 1.
  - The selection on all rows is the same candidate. **Kept.**
- **Reading:**
  - More dropout hurts at every epoch count, so the network does not lack this kind of regularisation.
  - The gain comes from **checkpoint averaging**: averaging the last 10 epochs ending at 40 already gives +0.0028, against +0.0008 for the single epoch 60. It is variance reduction along the training trajectory, the same lever as seed averaging, and much cheaper.
  - Flag: the winning window ends at the last epoch trained (60), at the edge of the pre-registered grid. Training longer was not tested: extending the grid after seeing the results would be selection on the results. It is a candidate for a later, separately pre-registered test.
- **Refit check:** the recipe refitted through `run_model` reproduces the grid's 3-seed CV to 5 decimals (max |z| difference 2e-3, from float16).
- **Blend-conflict flag: not triggered.** The 3-seed recipe blended with sub 2 gives cross-fitted CV 0.6551, +0.0019 ± 0.0004 over submission 3, so the smoother MLP blends better, not worse. It fails one incumbent criterion (repeat 1 at w0: +1.5 SE), which does not matter because the 5- and 10-seed versions below replace it.

### 2026-12-06: step 3a results, part 2: seed scaling, re-blend, per-line weights
Intermediate numbers come from `preds/a3_mlp_reg/seed_scaling.json`. The final rows are in `experiments.csv`: `a3_mlp_d020_w10to60_avg10` and `blend_sub2_a3mlp_reg_avg10`.
- **What was done:** seeds 3–9 for both recipes; the recipe with CV + val + test, the baseline (dropout 0.2, epoch 40) with CV only. Averages over 3 / 5 / 10 seeds, taken in order 8245, 1, 2, 3, …

  | MLP CV (rep0 / rep1) | 3 seeds | 5 seeds | 10 seeds | seeds 3–9 only |
  |---|---|---|---|---|
  | Baseline recipe | 0.6409 | 0.6450 | 0.6483 | 0.6472 |
  | 1/N prediction (written before) | 0.6409 | 0.6443 | 0.6469 | – |
  | Chosen recipe (epochs 51–60) | 0.6441 | 0.6472 | **0.6499** (0.6570 / 0.6428) | 0.6490 |
  | Recipe − baseline (gene bootstrap) | +0.0032 ± 0.0007 | +0.0022 ± 0.0006 | +0.0016 ± 0.0005 | **+0.0018 ± 0.0006** |

- **The recipe's gain holds on fresh seeds:** +0.0018 ± 0.0006 (3.1 SE) on seeds 3–9, which the selection never saw. It shrinks as N grows (+0.0032 at 3 seeds, +0.0016 at 10), as expected, since checkpoint averaging and seed averaging both reduce variance and partly overlap. At 3 seeds, part of the +0.0032 is selection luck: the fresh-seed value of +0.0018 is the honest one.
- **The 1/N model holds:** measured +0.0041 / +0.0074 (5 / 10 seeds) against predicted +0.0034 / +0.0060, slightly better than predicted. The single-seed CVs of seeds 3–9 average 0.6242, close to the 0.6237 of seeds 8245/1/2, so this is not seed luck. Seeds 3–9 have single-seed CVs between 0.6232 and 0.6257.
- **N for later MLP work: 3** (pre-registered rule). The disjoint 3-seed averages span 0.0009 (0.6441 / 0.6440 / 0.6449) and the 5-seed ones 0.0005, both ≤ 0.0015. Variants in step 3b are compared as 3-seed averages; final models use 10.
- **Re-blends with sub 2** (cross-fitted, gene-grouped):

  | Blend | CV (rep0 / rep1) | Val | w | vs sub 2 | vs submission 3 | All 6 criteria |
  |---|---|---|---|---|---|---|
  | Recipe, 3 seeds | 0.6551 | 0.6381 | 0.60 | +0.0288 | +0.0019 ± 0.0004 | no (rep1 at w0 +1.5 SE) |
  | Recipe, 5 seeds | 0.6563 | 0.6388 | 0.65 | +0.0300 | +0.0030 ± 0.0005 | yes |
  | **Recipe, 10 seeds** | **0.6579** (0.6653 / 0.6506) | 0.6394 | 0.65 | +0.0317 ± 0.0020 | **+0.0047 ± 0.0006** (rep0 +0.0042, rep1 +0.0052; rep1 at w0 +0.0048 ± 0.0009) | yes |

  The MLP weight rises from 0.60 to 0.65 as the MLP gets less noisy. The blend gains about 0.5× of the MLP gain (+0.0047 for +0.0090), more than the 0.35× assumed in the prediction. The blend − MLP margin shrinks (0.0110 → 0.0080), so sub 2's share of the improvement is getting smaller.
- **Per-line blend weights (side test), on the 10-seed blend:** −0.0004 ± 0.0002 against a single weight (rep0 −0.0001, rep1 −0.0007). **Not kept.** RPE1 prefers a lower MLP weight (0.50–0.65) than the other lines (0.65–0.70), but estimating 4 weights costs more than it gains.
- **Decision:**
  - `blend_sub2_a3mlp_reg_avg10` is the new best by CV (+0.0047 over submission 3, all six criteria met). It is just under the ~0.005 upload threshold.
  - The final MLP of step 3a is `a3_mlp_d020_w10to60_avg10` (recipe: dropout 0.2, checkpoint average over epochs 51–60).

### 2026-12-06: step 3b (1a, 1b) better MLP inputs: plan, criteria and predictions, written before any run
- **Idea / why:** the MLP sees only the *uniform mean* of the donor profiles, so it cannot trust K562's Jurkat donor more than its HEK293T donor, although same-gene affinity differs from 0.21 to 0.42 between line pairs (strategy §4).
  - **1a:** per-line donor profiles (500 scored genes) through a line-shared encoder (the A3 layer 1), pooled with **identity-aware weights**: softmax over the available donors of a learned 6×6 table `T[target line, donor line]`, initialised at 0 (= uniform mean). Dropout once after pooling, as in A3. The 6-bit availability mask is appended to the pooled vector. No n_cells. All else as the incumbent (2×512, Pearson loss, AdamW, batch 64, 60 epochs, checkpoint average of epochs 51–60).
  - **1b:** the 1a network, with each donor's 500 genes **plus** 128 in-fold SVD components of its 6,046 non-scored genes (`TruncatedSVD`, fitted on the fold's pool only; raw responses, NaN → 0). One scalar, computed on the pool, scales the SVD block so that its mean row norm equals the 500-gene block's.
- **Plumbing check:** a degenerate mode (raw profiles pooled with fixed uniform weights, no mask) is mathematically the A3 MLP. It must reproduce `a3_mlp`'s CV (0.6210, seed 8245, epoch 40) within 1e-4, or we stop.
- **Grid and own regularisation check:** dropout {0.1, 0.2} × seeds {8245, 1, 2}, 60 epochs, CV only. Six candidates, in tie-break order: dropout 0.2 epochs 51–60 (default), 0.2 / 31–40, 0.2 / 41–50, 0.1 / 31–40, 0.1 / 41–50, 0.1 / 51–60 (mean of row-standardised snapshot predictions, then mean over seeds).
- **Selection (as in 3a):** c0 = best candidate on repeat 0, and a gene-grouped cross-fitted selection (`cv.gene_splits`).
- **Keep, against the current best MLP M\* (now `a3_mlp_d020_w10to60_avg3`, CV 0.6441), only if:**
  - K1: c0 − M\* on repeat 1 > 2 SE;
  - K2: cross-fitted − M\* > 2 SE;
  - K3: cross-fitted − M\* > 0 on each repeat;
  - K4 (fresh seeds): the chosen recipe on seeds 3, 4, 5 − M\*'s seeds 3–5 > 0 (SE reported).
  - If kept: refit with val + test (seeds 8245/1/2); it becomes M\*.
- **Order and stop rule:** 1a first. If 1a's cross-fitted score is more than 2 SE *below* M\*, stop before 1b. 1b always uses the pooling network, is judged against M\*, and 1b − 1a (cross-fitted) is reported as the clean effect of the added inputs.
- **Attribution guard:** if a variant's chosen recipe uses dropout 0.1, the A3 MLP itself is also run at dropout 0.1 (3 seeds, same windows), so the pooling effect is reported at fixed dropout.
- **Diagnostics (not criteria):** cross-fitted 3-seed blend with sub 2 vs M\*'s (0.6551); learned pooling weights vs the measured line affinities (expected: K562 → Jurkat, RPE1 → HepG2); CV by donors and line; flag if the best window ends at epoch 60.
- **Predictions:** 1a − M\*: +0.001 to +0.004. 1b − 1a: 0 to +0.003.

### 2026-12-06: step 3b results, 1a (identity-aware donor pooling): not kept, stop rule triggered
Numbers come from `preds/mlp_pool/1a/selection.json` and `preds/mlp_pool/plumbing_check.json` (`src/models/mlp_pool.py`). These are intermediate results, so they are not in `experiments.csv`.
- **Plumbing check passed exactly:** the degenerate mode (uniform mean at the input) reproduces `a3_mlp`'s OOF **bit for bit** (CV 0.620978), so the per-line donor gathering is right.
- **3-seed CV against M\* (`a3_mlp_d020_w10to60_avg3`, 0.6441), gene bootstrap:**

  | 1a candidate | e31–40 | e41–50 | e51–60 |
  |---|---|---|---|
  | dropout 0.2 | 0.6399 (−0.0042) | 0.6406 (−0.0035) | 0.6408 (−0.0033, −1.9 SE) |
  | dropout 0.1 | 0.6398 (−0.0043) | 0.6397 (−0.0044) | 0.6395 (−0.0046) |

- **Criteria:**
  - c0 on repeat 0 = dropout 0.1, epochs 41–50. K1 on repeat 1: −0.0027 ± 0.0025.
  - Cross-fitted selection (4 of 5 splits pick dropout 0.2, epochs 51–60): CV 0.6405. **K2 −0.0036 ± 0.0018 (−2.02 SE)**. K3: rep0 −0.0071, rep1 −0.0001.
  - None of K1–K3 holds, so **not kept**. The **stop rule is triggered** (cross-fitted score < −2 SE), so 1b was not run on this network. Fresh seeds and the attribution runs were not needed: the chosen recipe has dropout 0.2.
- **Diagnostics:**
  - Single seeds are lower too: 0.6267–0.6280, against 0.6276–0.6333 for M\*'s seeds.
  - Dropout 0.1 is worse than 0.2 at every window.
  - By scored donors (1/2/3): 0.6258 / 0.6398 / 0.6661, against 0.6288 / 0.6457 / 0.6643 for M\*. The loss is on 1- and 2-donor entries. By line it is −0.001 to −0.006, with all four lines lower.
  - Blend with sub 2 (cross-fitted, 3 seeds): 0.6536 vs 0.6551 for M\*'s blend (−0.0015 ± 0.0011).
- **The learned pooling table does not rediscover the line affinities.** With every donor available, K562 weights Jurkat 0.20 (HCT116 0.25), and RPE1 weights HepG2 0.22 (Jurkat 0.27). Jurkat → K562 (0.32) and HEK293T ↔ HCT116 (0.60 / 0.46, the other lab's pair) are the only strong preferences, and they are stable across fits. The weights multiply post-ReLU encodings, so they can absorb differences in encoding scale between lines and are not a pure "trust" measure.
- **Reading:**
  - Averaging the raw donor profiles *before* the first nonlinearity, as A3 does, is better than encoding each noisy donor and averaging after.
  - This is a plausible reason, not tested: averaging first cancels noise before the ReLU.
  - Learned identity weights did not make up the loss.
  - Flag: the chosen window ends at epoch 60, as in 3a.

### 2026-12-06: step 3b, 1a′ and 1b (revised): plan, criteria and predictions, written before any run
- **Why revised:** 1a mixed two changes: per-line weights, and encoding each donor before pooling. The second is the likely cause of its loss. 1a′ isolates the first. 1b is moved to the A3 network, because the stop rule forbids building on 1a.
- **1a′:** A3 MLP whose input profile is Σ_d softmax(T[target, ·])_d · x_d over the available donors (raw 500-gene profiles, NaN → 0). T is a learned 6×6 table, init 0 (= A3's uniform mean). No mask input. Otherwise A3 unchanged.
  - Plumbing check: with T frozen at 0, the CV must equal `a3_mlp`'s (seed 8245, epoch 40) within 1e-4.
- **1b:** A3 MLP whose input is [uniform donor mean of the 500 genes, uniform donor mean of the 128 in-fold SVD components of the non-scored genes (one pool-computed scale, as pre-registered for 1b above)] + line one-hot.
  - Plumbing check: the same code with no SVD block must reproduce `a3_mlp` within 1e-4.
- **For both:** the same grid (dropout {0.1, 0.2} × seeds 8245/1/2, 60 epochs), the same 6 candidates, selection, K1–K4 and attribution guard as above. Each is judged **separately against M\* = `a3_mlp_d020_w10to60_avg3`**; they are not combined in this step.
- **Diagnostic for 1a′:** the learned weights with every donor available, next to the measured same-gene line affinities and each line's mean profile norm. Raw-profile weights mix trust and scale.
- **Predictions:** 1a′ − M\*: 0 to +0.002, because 1a's table learned only weak preferences, and the blend already gets line-pair weights from sub 1's ridge. 1b − M\*: −0.001 to +0.003.

### 2026-12-06: step 3b results, 1a′ and 1b: neither kept
Numbers come from `preds/mlp_pool/{1ap,1b}/selection.json` and `preds/mlp_pool/plumbing_check_1ap_1b.json`. These are intermediate results, so they are not in `experiments.csv`.
- **Plumbing checks passed.**
  - 1b's code path without SVD reproduces `a3_mlp` bit for bit.
  - 1a′ with the table frozen: CV 0.621069 vs 0.620978 (|diff| 9e-5, within the 1e-4 tolerance), not bit-identical. This is float rounding: the pooled input equals A3's donor mean to 6e-8 (×1/3 vs ÷3), and the epoch-1 training losses agree to 7e-7. The rounding difference grows during training: max prediction difference 0.05 after 1 epoch, 0.92 after 40.
- **3-seed CV against M\* (0.6441), gene bootstrap:**

  | Candidate | 1a′ | 1b |
  |---|---|---|
  | d0.2, e51–60 (default) | 0.6442 (+0.0001 ± 0.0010) | 0.6463 (+0.0022 ± 0.0015) |
  | d0.2, e41–50 | 0.6439 | 0.6466 (+0.0025 ± 0.0015) |
  | d0.2, e31–40 | 0.6433 | 0.6451 |
  | d0.1, best window | 0.6405 (−3.2 SE) | 0.6441 |
  | Cross-fitted selection | 0.6438, **K2 −0.0003 ± 0.0010** | 0.6462, **K2 +0.0021 ± 0.0015 (+1.4 SE)** |
  | K1 (repeat 1, c0) | +0.0013 ± 0.0015 | +0.0002 ± 0.0022 |
  | K3 rep0 / rep1 | −0.0014 / +0.0008 | +0.0035 / +0.0007 |
  | Blend with sub 2, cross-fitted (M\*'s: 0.6551) | 0.6551 (+0.0000) | 0.6560 (+0.0009 ± 0.0010), w 0.65 |

- **Verdicts:**
  - **1a′: not kept.** It is a clean null: learned donor weights on the raw profiles change nothing (+0.0001).
  - **1b: not kept.** K1 and K2 fail; only K3 holds. Its gain is positive on both repeats and within the prediction (−0.001 to +0.003), but it never reaches 2 SE. The 1b cross-fit settles on epochs 41–50 (the window chosen on all rows), not 51–60 (c0, the repeat-0 pick): flagged.
  - Dropout 0.1 is worse than 0.2 in all three variants (1a, 1a′, 1b).
- **1b's gain is concentrated in RPE1:** +0.0087 against −0.0018 to +0.0019 for the other lines. By donor count it is spread out: +0.0018 / +0.0031 / +0.0022. RPE1 has the most near-null knockdowns (28 %, strategy idea 3.4). A plausible reading, not tested: the whole transcriptome helps recognise a null knockdown.
- **Learned weights vs measured line affinities (1a′, every donor available; weight / effective share = weight × mean profile norm, normalised / affinity):**

  | Target | Top weights |
  |---|---|
  | K562 | HCT116 0.24/0.17/0.32, HEK293T 0.23/0.14/0.31, HepG2 0.21/0.27/0.39, Jurkat 0.20/0.23/**0.42**, RPE1 0.12/0.20/0.34 |
  | RPE1 | Jurkat 0.25/0.30/0.27, HCT116 0.22/0.16/0.34, HepG2 0.21/0.29/**0.42**, K562 0.17/0.15/0.34, HEK293T 0.15/0.10/0.21 |
  | Jurkat | **K562 0.26**/0.20/**0.42**, HCT116 0.20/0.14/0.25, HepG2 0.20/0.26/0.28, RPE1 0.18/0.30/0.27, HEK293T 0.17/0.10/0.25 |
  | HepG2 | **K562 0.24**/0.20/0.39, HCT116 0.23/0.17/0.32, Jurkat 0.21/0.25/0.28, HEK293T 0.18/0.12/0.22, RPE1 0.15/0.26/**0.42** |

  Mean profile norms: K562 1.74, RPE1 3.59, Jurkat 2.48, HepG2 2.87, HCT116 1.51, HEK293T 1.36.
  - The weights stay close to uniform (0.12–0.26). The pattern is mostly **scale compensation**: large-response lines (RPE1, HepG2) get lower weights, and the small-response extra lines get higher ones.
  - Only Jurkat → K562 and HepG2 → K562 put their top weight on a high-affinity donor. The network does not rediscover K562 ↔ Jurkat or RPE1 ↔ HepG2.
  - The pattern is the same as 1a's table, so this was not caused by 1a's encoder.
- **Fresh-seed test of 1b, pre-registered before running:**
  - 1b (A3 + 128 SVD components) on seeds 3–9, fixed recipe: dropout 0.2, mean of epochs 41–50 (the all-rows selection above). Nothing re-tuned.
  - Compared with the M\* recipe on the same seeds, `a3_mlp_d020_w10to60_new7`, as the paired 7-seed difference with a gene bootstrap.
  - **Kept only if > 2 SE.** None of these seeds was used to choose anything.
- **Result: not kept** (`preds/mlp_pool/1b/fresh7.json`).
  - 7-seed CV: 1b 0.6502 (rep0 0.6610, rep1 0.6393) vs M\* 0.6490 (rep0 0.6554, rep1 0.6426). **Difference +0.0012 ± 0.0014 (+0.9 SE).**
  - The repeats disagree: **+0.0057 ± 0.0019 on repeat 0, −0.0032 ± 0.0019 on repeat 1.** The 3-seed selection showed the same tilt (+0.0035 / +0.0007). 1b's effect depends on which genes are held out, not just on noise between seeds.
  - RPE1 is still the only line with a clear gain (+0.0050). The others: K562 −0.0018, Jurkat +0.0017, HepG2 0.0000. By donors (1/2/3): −0.0012 / +0.0028 / +0.0017.
- **Why the single-seed gain shrinks with seeds:**
  - Single seeds 3–9 favour 1b by +0.0028 on average (0.6328 vs 0.6300). The 7-seed averages differ by only +0.0012.
  - 1b's seeds agree more with each other: averaging 7 seeds adds +0.0174 for 1b, against +0.0190 for M\*.
  - So most of what the SVD inputs bring is lower seed variance, which seed averaging already provides, rather than new signal.
- **Step 3b so far:** none of the three input changes is kept. M\* stays `a3_mlp_d020_w10to60_avg3`. Under the strategy's step-2a branch (1a′ failed), 2a = n_cells as fixed donor weights n/(n+c) in the A3 network.

### 2026-12-06: step 3b, 2a0 and 2a (donor normalisation, n_cells weights): plan, criteria and predictions, written before any run
- **Idea / why:**
  - **2a0:** A3's plain donor mean is implicitly weighted by response size: RPE1's profiles are 2.6× HEK293T's, and 1a′'s learned table mostly offset this. 2a0 removes it by z-scoring each donor's 500-gene profile before the uniform mean, with no learned weights, in the A3 network.
  - **2a:** reliability weighting (idea 1.2): donor weights n/(n+c) from the donors' n_cells, on whichever mean wins (raw, or z-scored if 2a0 is kept). The input is Σ w_d x_d / Σ w_d. It gave +0.008 on the raw donor mean (strategy §4).
- **Implementation (fixed in advance):**
  - **Z-score:** per donor row, a nan-aware mean and SD over the 500 genes, then NaN → 0. Then one pool-computed scalar, so that the mean row norm equals the raw profiles'. This holds the input scale fixed, so only the relative weighting changes. Targets stay raw.
  - **Weights:** only the donors' n_cells (pool entries) are used, never the entry's own.
  - **Known confound, reported, not fixed:** n_cells medians differ by line (K562 336, HEK293T 158, HCT116 125, Jurkat 79, RPE1 78, HepG2 45). So n/(n+c) also up-weights the weaker extra-line donors relative to HepG2.
- **Plumbing checks:**
  - The changed code with neither option must reproduce `a3_mlp` bit for bit.
  - Z-score unit check: row means 0 and row SDs equal on the measured genes, and the mean row norm equals the raw one.
  - n_cells unit check: c = 1e12 gives the uniform mean within 1e-6. *Corrected after the check's first run (no model trained yet):* the check was wrong, not the code. As c → ∞, n/(n+c) → n/c, which is proportional to n; the uniform limit is c → 0. The check now requires c = 1e-9 → uniform mean, and c = 1e12 → the n-weighted mean computed independently.
- **Grids (3 seeds 8245/1/2, 60 epochs, windows 31–40 / 41–50 / 51–60):**
  - 2a0: dropout {0.2, 0.1}, 6 candidates, same order as 1a′/1b.
  - 2a: c ∈ {30, 100, 300} at the winning base recipe's dropout, 9 candidates. Tie-break order: c = 100 (w51–60, w41–50, w31–40), then c = 30, then c = 300.
- **Criteria:** K1–K3 as before, against M\* = `a3_mlp_d020_w10to60_avg3`. For 2a, M\* is 2a0's refit if 2a0 is kept.
  - **K4 amended before any run:** the chosen recipe on fresh seeds 3–9 against `a3_mlp_d020_w10to60_new7` (or 2a0's seeds 3–9 if it is M\*). The difference must be > 0 overall **and** on each repeat; SE reported. This replaces "seeds 3–5 > 0", because 1b's 3-seed gain shrank on fresh seeds and its repeats disagreed. K4 is run only if K1–K3 pass.
  - Kept → refit with val + test (seeds 8245/1/2); it becomes M\*.
- **Diagnostics (not criteria):**
  - Both: CV by line and by donor count; the 3-seed blend with sub 2 vs M\*'s (0.6551).
  - 2a: the effective weight per (target, donor line) next to the measured affinities, and the gain vs M\* by quintile of the entry's total donor n_cells (Σ n over its donors).
- **Predictions:**
  - 2a0 − M\*: −0.003 to +0.001. 1a′'s near-uniform rescaling gained nothing, and z-scoring also removes each entry's absolute response size.
  - 2a − M\*: +0.001 to +0.004. The network may already partly discount noisy inputs, and the line confound costs some.

### 2026-12-06: step 3b results, 2a0 (z-scored donors before the uniform mean): not kept
Numbers come from `preds/mlp_pool/2a0/selection.json` and `preds/mlp_pool/plumbing_check_2a.json` (`src/models/mlp_pool.py`, variant `2a0`). These are intermediate results, so they are not in `experiments.csv`.
- **Plumbing passed.**
  - The changed code with neither option reproduces `a3_mlp` bit for bit (CV 0.620978).
  - Z-score unit check: max |row mean| 4e-10; row SDs all equal the scale (0.0955); mean row norm 2.1350 = raw.
  - n_cells limits, after the correction above: max diff 6e-8 and 5e-8.
- **3-seed CV against M\* (0.6441), gene bootstrap:**

  | 2a0 candidate | e31–40 | e41–50 | e51–60 |
  |---|---|---|---|
  | dropout 0.2 | 0.6419 (−0.0022) | 0.6425 (−0.0016) | 0.6430 (−0.0010 ± 0.0016) |
  | dropout 0.1 | 0.6418 (−0.0023) | 0.6419 (−0.0022) | 0.6419 (−0.0021) |

- **Criteria:**
  - c0 = dropout 0.2, epochs 51–60 (the default). All 5 cross-fit splits pick it, as does the selection on all rows.
  - K1: −0.0006 ± 0.0023. K2: **−0.0010 ± 0.0016 (−0.6 SE)**. K3: rep0 −0.0015, rep1 −0.0006.
  - **Not kept**; K4 not run. Within the prediction (−0.003 to +0.001).
- **Diagnostics:**
  - By line: K562 −0.0015, RPE1 −0.0026, Jurkat +0.0026, HepG2 −0.0027 (each SE 0.002–0.004). By donors (1/2/3): −0.0012 / −0.0006 / −0.0017.
  - By donor-n_cells quintile: −0.0007 / +0.0011 / +0.0046 / −0.0037 / −0.0065, all within 2 SE. The well-measured Q5 loses most, consistent with z-scoring throwing away a reliable response size.
  - Blend with sub 2 (3 seeds, cross-fitted): 0.6549 vs 0.6551 (−0.0002 ± 0.0010).
  - Dropout 0.1 is again worse than 0.2. Flag: the window ends at epoch 60, as always.
- **Reading:** equalising the donors' response sizes neither helps nor clearly hurts. The plain mean's implicit size weighting is harmless, or offset by the information that z-scoring removes. With 1a′ (+0.0001), this is the second null result for donor-scale reweighting. **2a therefore runs on the raw mean (variant `2a`)**, against M\* = `a3_mlp_d020_w10to60_avg3`.

### 2026-12-06: step 3b results, 2a (n_cells donor weights n/(n+c) on the raw mean): not kept
Numbers come from `preds/mlp_pool/2a/selection.json` (variant `2a`). These are intermediate results, so they are not in `experiments.csv`.
- **3-seed CV against M\* (0.6441), gene bootstrap (dropout 0.2):**

  | c | e31–40 | e41–50 | e51–60 |
  |---|---|---|---|
  | 30 | 0.6420 (−0.0021) | 0.6439 (−0.0002) | 0.6446 (+0.0005 ± 0.0011) |
  | 100 | 0.6439 (−0.0002) | 0.6444 (+0.0003) | **0.6452 (+0.0011 ± 0.0015)** |
  | 300 | 0.6431 (−0.0010) | 0.6434 (−0.0007) | 0.6439 (−0.0002) |

- **Criteria:**
  - c0 on repeat 0 = c 30, epochs 51–60. K1 on repeat 1: −0.0002 ± 0.0017.
  - Cross-fit picks c 100 / 51–60 in 4 of 5 splits; cross-fitted CV 0.6444. **K2 +0.0003 ± 0.0015 (+0.2 SE).** K3: rep0 −0.0015, rep1 +0.0021.
  - **Not kept**; K4 not run. Below the predicted +0.001 to +0.004.
  - Flags: the all-rows pick (c 100) differs from c0 (c 30); the window ends at epoch 60.
- **Diagnostics (chosen c 100 / 51–60 vs M\*; diagnostics only, many strata):**
  - **By target line:** K562 +0.0054 ± 0.0021, Jurkat +0.0033 ± 0.0022, RPE1 −0.0025 ± 0.0045, HepG2 −0.0021 ± 0.0022.
    - This follows the line confound written down before the run: K562 has by far the largest n_cells (median 336), so it becomes the top-weighted donor of every other line (0.28 with all donors).
    - Jurkat, whose best donor is K562 (affinity 0.42), gains.
    - RPE1 and HepG2, whose best donors are each other (0.42) with the lowest n_cells, lose: HepG2 gets the smallest weight of all (0.12–0.16).
  - **By the entry's total donor n_cells (user-requested, quintiles):** Q1 [3–265] +0.0025, Q2 +0.0040, Q3 +0.0029, Q4 −0.0002, Q5 [883–4016] −0.0037 (each SE 0.003–0.004). The sign pattern is what reliability weighting predicts: it helps entries whose donors are poorly measured, and does nothing or hurts where every donor is well measured. No single quintile is beyond 2 SE.
  - By donors (1/2/3): +0.0013 / +0.0012 / +0.0004.
  - Blend with sub 2 (3 seeds, cross-fitted): 0.6563 vs 0.6551, **+0.0012 ± 0.0009 (+1.3 SE)**, w 0.60.
- **Reading:**
  - The raw donor mean's +0.008 from n/(n+100) weighting (strategy §4) does not carry over to the MLP. Most of it is probably already captured by the network, or cancelled by the line confound: n_cells scale is mostly a property of the line (lab protocol), not of the measurement's reliability.
  - Both the by-line and by-n_cells patterns point the same way: **within-line** reliability weighting (n relative to its line's typical n) is the version that would isolate the reliability effect. It was noted before the run as a possible later, separately pre-registered test; it was not run here.
- **Step 3b so far:** 1a, 1a′, 1b, 2a0, 2a: none kept. M\* stays `a3_mlp_d020_w10to60_avg3`. *Corrected 2026-12-06 (user decision, after this entry was written):*
  - The input side of 3b is closed. Within-line n_cells weights are not pursued: an expected gain of ≤ +0.002 is too small to detect at 3 seeds.
  - 2b (n_cells weighting of the training targets in the loss) and donor dropout move to **step 3d (training recipe)** as changes (4) and (5). They come after (1) learning-rate schedule + averaging, (2) per-gene input standardisation, and (3) weight decay × width.
  - The stand-in evidence first cited against 2b was an artefact of unnormalised ridge weights. Normalised, it gives +0.0020 ± 0.0003.
  - Details: `docs/strategy.md` §6 rows 3b and 3d.

### 2026-12-06: step 3d (1) learning-rate schedule + averaging: plan, criteria and predictions, written before any run
- **Idea / why:** the only lever that ever helped the network is variance reduction (seeds +0.020, checkpoint averaging +0.003), and 3a's best window ended at the last epoch trained. Decaying the learning rate settles the weights at one point; averaging at a constant rate (predictions or weights, SWA) averages over the noise instead. Which is better, and does training longer help (idea 3.5)?
- **Code:** `src/models/mlp_recipe.py`, `RecipeMLP`: A3's network, inputs, loss, seeding and optimiser unchanged. Constant schedule = A3's training loop exactly (no scheduler object). Cosine = lr 1e-3 · ½(1 + cos(π t / T_steps)), stepped per batch, t = 0 … T_steps − 1, reaching ≈ 0 at the last step. PyTorch's AdamW scales its decay by the learning rate, so cosine also anneals the effective weight decay (negligible at 1e-4; accepted). SWA = plain average of end-of-epoch weights (no BatchNorm, so no BN update).
- **Runs:** seeds 8245 / 1 / 2 × {constant 100 epochs, cosine to 0 over 60, cosine to 0 over 100}, CV only.
- **Plumbing check (stop if it fails):** the constant run's epochs 51–60 prediction average (float32) must be bit-identical to `preds/a3_mlp_d020_w10to60/seed_{s}/oof.npy` for each seed, and its 3-seed CV within 1e-4 of M\*'s; the LR is 1e-3 at the first step, ≈ 5e-4 at mid-training, ≈ 0 at the last.
- **12 candidates, tie-break order:** constant last-10 prediction average ending at 60 (= M\*, default), 70, 80, 90, 100; constant SWA 51–60; cosine 60: final weights, last-10 prediction average, last-10 SWA; cosine 100: the same three (window 91–100). 3-seed average = mean of the seeds' row-standardised predictions.
- **Criteria vs M\* = `a3_mlp_d020_w10to60_avg3` (CV 0.6441):** c0 = best on repeat 0. K1: c0 − M\* on repeat 1 > 2 SE. K2: gene-cross-fitted selection − M\* > 2 SE. K3: cross-fitted − M\* > 0 on each repeat. K4 (only if K1–K3 pass): the chosen recipe on fresh seeds 3–9 vs `a3_mlp_d020_w10to60_new7`, > 0 overall and on each repeat. Kept → it becomes M\* (its seeds 3–9 become the K4 reference; val/test deferred to the final 10-seed recipe of 3d).
- **Flags (reported, not decisive):** chosen window ends at epoch 100 (no extension in this step); the selection on all rows differs from c0; cosine final weights within ±0.0003 of their last-10 average (tests the "averaging a decayed tail is redundant" claim).
- **Diagnostics:** 3-seed cross-fitted blend with sub 2 vs M\*'s 0.6551; gain by line and donor count; single-epoch learning curves.
- **Predictions:** constant windows ending 70–100 vs 60: 0 to +0.001. SWA vs prediction average (constant 51–60): −0.001 to +0.001. Cosine 60 final vs M\*: −0.002 to +0.002. Cosine 100 final / average vs M\*: 0 to +0.003. Best candidate, cross-fitted, vs M\*: **0 to +0.003** (≈ half at 10 seeds, ≈ a quarter on the blend).

### 2026-12-06: step 3d results, (1) learning-rate schedule + averaging: not kept
Numbers from `preds/mlp_recipe/1_schedule/selection.json` and `plumbing_check.json` (intermediate: not in `experiments.csv`).
- **What was done:** seeds 8245 / 1 / 2 × {constant 100 epochs, cosine 60, cosine 100}, CV only (`src/models/mlp_recipe.py`, ~21 min).
- **Plumbing check passed:** the constant run's epochs 51–60 average is bit-identical to M\*'s per-seed OOF for all 3 seeds; 3-seed CV 0.644092 = M\*; every cosine fit has lr 1e-3 / 5e-4 / ≈ 0 at its first / middle / last step.
- **Implementation fix before the decision:** the first `select` averaged the seeds' window means without re-standardising each seed (M\*'s average re-standardises; per-row max |Δr| 0.027 on the M\* candidate). Fixed to the pre-registered definition (mean of row-standardised seed predictions) and re-run; the M\* candidate then equals M\* exactly. The verdict was the same before and after (K1 fails in both).
- **3-seed CV, Δ vs M\* (gene bootstrap):**

  | Candidate | CV (rep0 / rep1) | Δ vs M\* |
  |---|---|---|
  | constant, last-10 average ending 60 (= M\*) | 0.6441 (0.6529 / 0.6353) | 0 |
  | … ending 70 / 80 / 90 | 0.6446 / 0.6445 / 0.6445 | +0.0005 / +0.0004 / +0.0004 (≤ 1.4 SE) |
  | … ending 100 | 0.6453 (0.6547 / 0.6358) | +0.0012 ± 0.0006 (+2.0 SE) |
  | constant, SWA 51–60 | 0.6435 | −0.0006 ± 0.0001 (−5.0 SE) |
  | cosine 60 (final = average = SWA) | 0.6407 | −0.0034 ± 0.0009 |
  | cosine 100 (final = average = SWA) | 0.6435 | −0.0006 ± 0.0009 |

- **Selection:** c0 (repeat 0) = constant, epochs 91–100; all 5 gene splits pick it too. **K1 +0.0005 ± 0.0010 (+0.5 SE): fails.** K2 +0.0012 ± 0.0006 (+1.98 SE): fails, just. K3 rep0 +0.0018, rep1 +0.0005: holds. **Not kept**; K4 not run; M\* unchanged.
- **Flags:** the chosen window ends at epoch 100, the edge of the grid again (no extension, as pre-registered). For both cosine runs, final weights = last-10 average = SWA to 4 decimals: averaging a fully decayed tail is redundant, as expected.
- **Diagnostics:** gain of the 91–100 window by line: K562 +0.0038 ± 0.0010, RPE1 +0.0030, Jurkat −0.0011, HepG2 −0.0010; by scored donors 1/2/3: −0.0007 / +0.0024 / +0.0015. 3-seed blend with sub 2: 0.6558 vs 0.6551, +0.0007 ± 0.0004 (+1.8 SE).
- **Reading:**
  - Against the predictions: longer constant training is within its range (0 to +0.001, measured +0.0004 to +0.0012); SWA is inside its range at the low end (−0.0006 vs −0.001 to +0.001); cosine 60 (−0.0034) is below its range (−0.002 to +0.002); cosine 100 (−0.0006) is below its range (0 to +0.003).
  - Single-seed, single-epoch curves (mean over seeds): cosine gives the better *single* network (cosine 100 ends at 0.6254, the constant run hovers at 0.622–0.624), but averaging the last 10 epochs at a constant rate is better still per seed (0.6301), and the advantage of cosine shrinks after seed averaging (−0.0006 at 3 seeds). Decay settles the weights at one point; averaging snapshots at a constant rate keeps their diversity, which the decayed run loses. Prediction averaging beats weight averaging (SWA −0.0006 at −5 SE), so the snapshots are diverse enough that averaging their weights is not the same as averaging their outputs.
  - Longer constant training gives a small, fragile gain concentrated in K562/RPE1 and in repeat 0; it is the same idea-3.5 effect flagged in 3a and stays below the bar.

### 2026-12-06: step 3d (2)–(5): plan, criteria and predictions, written before any of them ran
User decision (2026-12-06, while away): chain (2)–(5) without per-change approval; every change is pre-registered here before it runs, decided strictly by K1–K4, and the chain stops on a failed plumbing check.
- **Code:** `src/models/mlp_recipe.py`, `RecipeMLP` options (all off = M\*); runner `grid-change` / `select-change` / `fresh-change`; `preds/mlp_recipe/state.json` carries the current M\* (base options, window, 3-seed and seeds-3–9 references) from one change to the next.
- **Plumbing / unit checks, passed before any run** (`preds/mlp_recipe/unit_options.json`): with all options off, `RecipeMLP` reproduces M\*'s seed-8245 OOF bit for bit on repeat 0 / fold 0; input standardisation keeps the mean row norm (ratio 1.0000000) and equalises the per-gene SDs (0.0833 for all genes; raw per-gene RMS median 0.072); target weights have mean 1 in every line (range 0.05–1.62); donor dropout at p = 0 rebuilds the source profiles (max |diff| 1e-7), and at p = 0.3 keeps 71 % of the donors with ≥ 1 per row.
- **Common protocol:** 60 epochs, constant LR, all else as M\* plus the options kept so far; seeds 8245 / 1 / 2, CV only. Candidates = M\* first (tie-break default), then the settings × windows below, each a 3-seed mean of row-standardised last-10-epoch prediction averages. K1–K3 against the current M\* as in (1); K4 (only if K1–K3 pass and the selection is not M\*) = the chosen candidate on seeds 3–9 against the current M\*'s seeds 3–9, > 0 overall and on each repeat. Kept → the option joins the base recipe and its 3-seed / 7-seed averages become M\* and the K4 reference.
- **(2) per-gene input standardisation** (z-score of each of the 500 input genes over the pool's training rows, then one pool scalar restoring the raw mean row norm; queries use the pool's statistics). Candidates: std × windows 51–60, 41–50, 31–40. Prediction: −0.003 to +0.002.
- **(3) weight decay × width:** hidden {512, 1024} × wd {1e-2, 1e-1, 3e-1} (order: 512 then 1024, wd ascending), at M\*'s window only (51–60, or the window kept by (2)). Predictions: wd 1e-2 ≈ 0 (±0.001); 1e-1 −0.002 to +0.002; 3e-1 −0.005 to +0.001; width 1024 at equal wd −0.001 to +0.002; best cross-fitted vs M\*: 0 to +0.002.
- **(4) 2b, n_cells weights on the training targets:** per-row Pearson-loss weights n/(n+30) from each training entry's own n_cells, normalised to mean 1 within each line (extra lines included); loss = 1 − mean(w·r). Candidates: c30 × windows 51–60, 41–50, 31–40. Prediction: 0 to +0.002 (the ridge stand-in's +0.0020 overstates network gains).
- **(5) donor dropout:** for each training row and batch, each donor dropped independently with p ∈ {0.15, 0.3}, ≥ 1 kept (a random available donor if all were dropped), dedicated RNG (the network's dropout stream is unchanged); no dropout at prediction time. Candidates: p 0.15 × windows 51–60, 41–50, 31–40, then p 0.3 × the same. Prediction: −0.003 to +0.002, p 0.3 worse than 0.15.
- **End of 3d:** if any change was kept, the final recipe is run on seeds 8245, 1–9 with CV + val + test, averaged (10 seeds), logged in `experiments.csv`, and re-blended with sub 2 (`src/blend.py --incumbent blend_sub2_a3mlp_reg_avg10`); the blend is reported against the incumbent under the three win criteria. If nothing was kept, M\* and the incumbent stay. 20 seeds and 3c are left for the step-3 final blend (not run in this chain).

### 2026-12-06: step 3d results, (2) per-gene input standardisation: not kept
Numbers from `preds/mlp_recipe/2_std/selection.json` (intermediate).
- **What was done:** seeds 8245 / 1 / 2, 60 epochs, inputs z-scored per gene over the pool's training rows and rescaled by one pool scalar (0.0830–0.0836 across folds) to the raw mean row norm; CV only (~1.8 min per seed).
- **3-seed CV, Δ vs M\* (0.6441):** windows 51–60 0.6435 (−0.0006 ± 0.0011), 41–50 0.6435 (−0.0006 ± 0.0011), 31–40 0.6430 (−0.0011 ± 0.0011).
- **Selection:** c0 (repeat 0) = M\* itself. Cross-fit picks M\* in 4 of 5 splits (std 41–50 in one), cross-fitted −0.0010 ± 0.0005. K1–K3 all fail. **Not kept**; M\* unchanged. Within the prediction (−0.003 to +0.002).
- **Diagnostics:** by line K562 −0.0029, RPE1 −0.0022, Jurkat +0.0005, HepG2 +0.0022 (all < 2 SE); by scored donors 1/2/3: +0.0029 / −0.0025 / −0.0020. Blend with sub 2 (3 seeds): −0.0003 ± 0.0007. The single-epoch curve peaks earlier (≈ 0.6226 at epochs 35–45, then 0.6218 at 60), consistent with faster learning of the low-variance genes, i.e. faster overfitting.
- **Reading:** giving every gene the same input scale does not help. A plausible (untested) reading: the raw scale already acts as a prior that favours the high-variance, high-signal genes, and equalising it lets the noisy low-variance genes learn as fast.

### 2026-12-06: step 3d results, (3) weight decay × width: **kept** (new M\*: width 1024, weight decay 0.3)
Numbers from `preds/mlp_recipe/3_wd/selection.json` (intermediate; the step's final model goes to `experiments.csv`).
- **What was done:** hidden {512, 1024} × AdamW weight decay {1e-2, 1e-1, 3e-1}, seeds 8245 / 1 / 2, 60 epochs, prediction average of epochs 51–60 (M\*'s window); CV only (~1.7 min per seed at 512, ~4.1 min at 1024).
- **Window-average CV per seed (8245 / 1 / 2) and 3-seed CV, Δ vs M\* (0.6441; its seeds 0.6276 / 0.6333 / 0.6293):**

  | | wd 1e-2 | wd 1e-1 | wd 3e-1 |
  |---|---|---|---|
  | width 512, seeds | 0.6296 / 0.6336 / 0.6300 | 0.6326 / 0.6359 / 0.6325 | 0.6382 / 0.6360 / 0.6357 |
  | width 512, 3 seeds | 0.6453 (+0.0012 ± 0.0009) | 0.6459 (+0.0018 ± 0.0009) | 0.6460 (+0.0019 ± 0.0010) |
  | width 1024, seeds | 0.6339 / 0.6334 / 0.6326 | 0.6359 / 0.6371 / 0.6368 | 0.6416 / 0.6409 / 0.6416 |
  | width 1024, 3 seeds | 0.6488 (+0.0047 ± 0.0012) | 0.6502 (+0.0061 ± 0.0012) | **0.6519 (+0.0078 ± 0.0012)** |

- **Selection:** c0 (repeat 0) = width 1024 / wd 0.3; **K1 +0.0090 ± 0.0018 (+5.0 SE)**. All 5 gene splits pick it; **K2 +0.0078 ± 0.0012 (+6.6 SE)**; K3 rep0 +0.0067, rep1 +0.0090.
- **K4 (seeds 3–9, vs `a3_mlp_d020_w10to60_new7`):** 0.6556 vs 0.6490, **+0.0066 ± 0.0009 (+7.5 SE)**; rep0 +0.0080, rep1 +0.0053. Single seeds 0.6406–0.6430. **Kept.** New M\* = `mlp_recipe/3_wd/avg3_h1024_wd0.3_w51-60` (CV 0.6519); K4 reference = `mlp_recipe/3_wd/new7_h1024_wd0.3_w51-60` (0.6556).
- **Diagnostics:** gain by line K562 +0.0097, RPE1 +0.0103, Jurkat +0.0034, HepG2 +0.0080; by scored donors 1/2/3: +0.0086 / +0.0077 / +0.0069 (all > 0). 3-seed blend with sub 2: **0.6589** vs M\*'s 0.6551 (+0.0038 ± 0.0008, w 0.65), already above the 10-seed incumbent blend (0.6579).
- **Against the prediction:** far above it (best cross-fitted predicted 0 to +0.002; measured +0.0078). Width 1024 alone (wd 1e-2) gives +0.0047, and decay adds on top at both widths.
- **Sanity checks (not criteria):** single snapshots get *worse* with decay (3-seed mean single-epoch CV at epoch 60: 0.6207 at 512 / wd 0.3 vs 0.6238 at wd 1e-2); training loss rises with decay (epoch 60: 0.296 vs 0.263 at width 512), as regularisation should. The gain appears only in the 10-epoch average, and the per-seed spread shrinks (0.0007 vs M\*'s 0.0057 across the three seeds).
- **Reading (plausible, not tested):** the Pearson loss ignores the output scale, so the network is close to scale-invariant; weight decay shrinks the weights and so raises the effective learning rate, making consecutive snapshots more diverse and checkpoint averaging more effective. This is variance reduction along the trajectory again. The gain shrinks with N (+0.011 per seed, +0.0078 at 3 seeds, +0.0066 at 7), as a variance-type gain should, but much less than checkpoint averaging's did.
- **Flag (pre-registered, no extension in this step):** the chosen setting is at the edge of the grid on both axes (largest width, largest decay). A separately pre-registered test of wd {0.3, 1, 3} × width {1024, 2048} is the obvious next lead.

### 2026-12-07: step 3d results, (4) n_cells weights on the training targets (2b): not kept
Numbers from `preds/mlp_recipe/4_ncells/selection.json` (intermediate). On top of the new M\* (width 1024, wd 0.3).
- **What was done:** Pearson-loss weights n/(n+30) from each training entry's own n_cells, mean 1 within each line; seeds 8245 / 1 / 2, CV only.
- **3-seed CV, Δ vs M\* (0.6519):** windows 51–60 0.6539 (+0.0020 ± 0.0009), 41–50 0.6531 (+0.0012), 31–40 0.6518 (−0.0001).
- **Selection:** c0 = window 51–60; **K1 −0.0005 ± 0.0014 (−0.4 SE): fails.** All 5 splits pick the same candidate; K2 +0.0020 ± 0.0009 (+2.1 SE) passes; **K3 fails** (rep0 +0.0044, rep1 −0.0005). **Not kept**; K4 not run.
- **Diagnostics:** by line K562 +0.0009, RPE1 +0.0008, Jurkat +0.0028, HepG2 +0.0033; 3-seed blend with sub 2 0.6604 vs 0.6589 (+0.0015 ± 0.0007, w 0.70).
- **Reading:** the size matches the prediction (0 to +0.002) and the normalised ridge stand-in (+0.0020), but the whole gain sits on repeat 0. Repeat 1 is the replication and shows nothing, so this is not evidence of a real effect at this power.

### 2026-12-07: step 3d results, (5) donor-dropout augmentation: not kept (near miss)
Numbers from `preds/mlp_recipe/5_donordrop/selection.json` (intermediate). On top of the new M\*.
- **What was done:** each donor of each training row dropped independently with p ∈ {0.15, 0.3} per batch, ≥ 1 kept; seeds 8245 / 1 / 2, CV only (~4.8 min per run; two p 0.3 runs took 36 and 73 min of wall time, most likely the machine sleeping; results unaffected).
- **3-seed CV, Δ vs M\* (0.6519):**

  | | w51–60 | w41–50 | w31–40 |
  |---|---|---|---|
  | p 0.15 | 0.6541 (+0.0022 ± 0.0011) | 0.6541 (+0.0022) | 0.6533 (+0.0014) |
  | p 0.3 | 0.6553 (+0.0034 ± 0.0013) | 0.6554 (+0.0035 ± 0.0014) | 0.6533 (+0.0014) |

- **Selection:** c0 = p 0.3, window 51–60; **K1 +0.0036 ± 0.0020 (+1.8 SE): fails.** Cross-fit picks p 0.3 in all splits (window 41–50 in 3, 51–60 in 2); **K2 +0.0030 ± 0.0013 (+2.2 SE)** passes; K3 rep0 +0.0026, rep1 +0.0034 passes. Flag: the selection on all rows (p 0.3, 41–50) differs from c0. **Not kept** (K1); K4 not run.
- **Diagnostics:** by line K562 −0.0005, RPE1 +0.0033, Jurkat +0.0060, HepG2 +0.0052; by scored donors 1/2/3: +0.0062 / +0.0025 / +0.0014 (most on one-donor entries, as augmentation of the donor mix would predict). 3-seed blend with sub 2: 0.6612 vs 0.6589 (+0.0023 ± 0.0010, +2.4 SE, w 0.70).
- **Against the prediction:** above it (−0.003 to +0.002), and p 0.3 beats p 0.15 (predicted the reverse). Positive on both repeats and at both p, but one criterion short. It is the strategy's original idea, so a separately pre-registered re-test with more power (e.g. K4-style 7 fresh seeds as the primary test, or p ∈ {0.3, 0.5}) is a reasonable next lead; it is not kept here.

### 2026-12-07: step 3d final: `a3_mlp_3d_avg10` and `blend_sub2_a3mlp_3d_avg10` (new best by CV)
Final rows in `experiments.csv`: `a3_mlp_3d_avg10`, `blend_sub2_a3mlp_3d_avg10`. Logs: `preds/mlp_recipe/final.log`, `blend_final.log`.
- **Kept in 3d:** only (3), width 1024 + weight decay 0.3. Not kept: (1) schedule/averaging, (2) input standardisation, (4) n_cells loss weights, (5) donor dropout (the last two positive on K2 but failing K1).
- **Final recipe:** A3 MLP, 2 × 1024, dropout 0.2, AdamW lr 1e-3 / wd 0.3, batch 64, Pearson loss, 60 epochs, mean of row-standardised predictions at epochs 51–60; 10 seeds (8245, 1–9). CV OOF reused from the grid runs (deterministic; a refit of seed 8245 / repeat 0 / fold 0 is bit-identical to the grid rows), val + test refitted. Single seeds 0.6406–0.6430 (old recipe 0.6232–0.6333).
- **MLP:** `a3_mlp_3d_avg10` CV **0.6562** (rep0 0.6640, rep1 0.6485), val 0.6352; vs the old 10-seed MLP (0.6499): **+0.0063 ± 0.0008** (rep0 +0.0070, rep1 +0.0057). 3 → 10 seeds: +0.0043 (old recipe +0.0058).
- **Blend with sub 2** (`src/blend.py --incumbent blend_sub2_a3mlp_reg_avg10`): w 0.70 on the MLP (repeat 0, repeat 1 and all 5 gene splits agree). Cross-fitted CV **0.6615** (rep0 0.6692, rep1 0.6538), val 0.6419. **vs incumbent: +0.0036 ± 0.0006 (+6.1 SE)**, rep0 +0.0039, rep1 +0.0033, repeat 1 at each blend's w0 +0.0033 ± 0.0009 (+3.7 SE): **all three criteria met**, and all three against sub 2 (+0.0352 ± 0.0021). By line: K562 0.7181, RPE1 0.6903, Jurkat 0.5878, HepG2 0.6502.
- **Against the forecast:** the step was forecast to end at blend CV 0.659–0.661, by small variance-type gains; it ends at 0.6615 from a single change, wider + more weight decay, which was predicted to give ≤ +0.002. The MLP's weight in the blend rises again (0.65 → 0.70), so sub 2's share keeps shrinking.
- **Status:** `blend_sub2_a3mlp_3d_avg10` is the new incumbent (+0.0083 CV over submission 3). Written as `submissions/submission_4.csv` on 2026-12-07, before step 3c (user decision). **Public 0.65984** (CV 0.6615, CV − public 0.0017; +0.0079 public over submission 3 vs +0.0083 CV). Next: 3c (sub 2 re-tuned for the blend with `a3_mlp_3d_avg10`), then the step-3 final blend.
- **Leads flagged, not run (each needs its own pre-registration):** (a) the chosen width and decay sit at the edge of the grid: wd {0.3, 1, 3} × width {1024, 2048}; (b) donor dropout p 0.3 (+0.0030 ± 0.0013 cross-fitted, +0.0023 in the 3-seed blend) and n_cells loss weights (+0.0020) failed only on repeat 1, and could be re-tested with fresh seeds as the primary test; (c) 20 seeds for the final model.

### 2026-12-07: step 3e: plan, criteria and predictions, written before any run
Spec: `docs/strategy.md` §6 row 3e (user decision 2026-12-07). User decision (2026-12-07): run (1) → K4 if needed → (2) → final 10-seed network unattended, every piece pre-registered here, stop on a failed plumbing check, stop before 3c. Code: `src/models/mlp_recipe.py` (changes `3e_wd`, `3e_donordrop`; `grid-change`, `select-change`, `fresh-change`, new `retest-change`, `final --name --compare --require --step`). Outputs in `preds/mlp_recipe/3e_wd/` and `preds/mlp_recipe/3e_donordrop/`.
- **(1) Width × weight decay extension.** Idea: 3d's winner (width 1024, wd 0.3) is at the edge of both axes; the gain grew monotonically with both. Settings, in tie-break order: width {1024, 2048} × wd {0.3, 1, 3}, dropout 0.2, 60 epochs, constant LR, all else as M\*; each with the prediction average of epochs 51–60 and of 41–50. 12 candidates: M\* = `mlp_recipe/3_wd/avg3_h1024_wd0.3_w51-60` (CV 0.6519) first, then the other 11. Seeds 8245 / 1 / 2, CV only.
  - **Plumbing check (stop if it fails):** the re-run h1024 / wd 0.3 seed 8245 runs first; its window 51–60 must be bit-identical to `preds/mlp_recipe/3_wd/grid/h1024_wd0.3/seed_8245/windows.npy` (same for seeds 1, 2), and the rebuilt 3-seed average must equal M\*'s `oof.npy` exactly (CV within 1e-4).
  - **Failure handling (row amendment):** a setting with non-finite predictions or a constant row on any fold / seed / saved epoch is recorded as failed (`failed.json`), excluded, and the grid continues.
  - **Criteria vs M\*:** c0 = best on repeat 0. K1: c0 − M\* on repeat 1 > 2 SE. K2: gene-cross-fitted selection − M\* > 2 SE. K3: cross-fitted − M\* > 0 on each repeat. K4 (only if K1–K3 pass and the selection ≠ M\*): the chosen candidate on seeds 3–9 vs `mlp_recipe/3_wd/new7_h1024_wd0.3_w51-60` (0.6556), > 0 overall and on each repeat. Kept → new M\* (its 3- and 7-seed averages become the references).
  - **Flags (not decisive):** the selection is at an edge (width 2048 or wd 3); the selection on all rows differs from c0.
  - **Predictions (3 seeds, Δ vs M\*):** h1024 wd 1: −0.002 to +0.003; h1024 wd 3: −0.006 to +0.002; h2048 wd 0.3: −0.001 to +0.003; h2048 at wd 1 / 3: the h1024 value at that wd ± 0.002; window 41–50 vs 51–60 at the same setting: −0.002 to +0.001; best cross-fitted: 0 to +0.003. P(kept) ≈ 1/3. wd 3 is expected to train (finite): Adam's normalised steps hold the weights at a small equilibrium rather than at 0, and the Pearson loss ignores scale.
- **(2) Donor-dropout re-test**, on the M\* left by (1). One candidate: p = 0.3 at M\*'s window (no window choice). **Skipped if (1) keeps width 2048 as the new M\*** (user decision 2026-12-07; if 2048 is selected but not kept, M\* stays at 1024 and (2) runs).
  - **Primary test:** seeds 3–9 vs M\*'s seeds 3–9: kept if the difference is > 2 SE overall and > 0 on each repeat. The 3-seed result vs M\* is reported, not decisive (seeds 8245 / 1 / 2 chose p 0.3 in 3d).
  - **Plumbing check (if M\* is unchanged by (1)):** the new p 0.3 runs of seeds 8245 / 1 / 2 must be bit-identical at window 51–60 to `preds/mlp_recipe/5_donordrop/grid/p030/seed_*` (seed 8245 first). If M\* changed there is no earlier run to compare; the option code is unchanged and covered by `unit_options.json`.
  - **Prediction:** 7 fresh seeds +0.0005 to +0.003 (3d's +0.0034 at 3 seeds is selected on those seeds, and variance-type gains shrink with N). If M\* is unchanged, the 3-seed result is 3d's +0.0034 exactly. P(kept) ≈ 0.4.
- **Final network** (only if (1) or (2) is kept): the new recipe at 10 seeds (8245, 1–9), CV OOF from the grid runs (refit check of seed 8245 / rep 0 / fold 0 must be bit-identical, else stop), val + test refitted; `a3_mlp_3e_avg{3,10}`, one row in `experiments.csv`, compared with `a3_mlp_3d_avg10` (0.6562). Prediction: 10-seed gain ≈ 0.6–0.8 × the kept 7-seed gain. Diagnostic only (no decision, no submission): its cross-fitted blend with the current sub 2 vs the incumbent blend. If nothing is kept, the final network stays `a3_mlp_3d_avg10`. 3c comes next, not in this run.

### 2026-12-07: step 3e results, (1) width × weight decay extension: not kept
Numbers from `preds/mlp_recipe/3e_wd/selection.json`, `plumbing_check.json`, log `preds/mlp_recipe/grid_3e_wd.log` (intermediate: not in `experiments.csv`).
- **What was done:** 18 CV runs (6 settings × seeds 8245 / 1 / 2), ~4.1 min per run at width 1024, ~12.4 min at 2048 (≈ 2 h 15 min in all).
- **Plumbing check passed:** the re-run width 1024 / wd 0.3 windows 51–60 are bit-identical to 3d's runs for all 3 seeds (max |diff| 0), and the rebuilt 3-seed average equals M\* exactly (CV 0.651916). No setting failed: wd 3 trained with finite, non-constant predictions everywhere.
- **3-seed CV, Δ vs M\* (0.6519; rep0 0.6596, rep1 0.6442):**

  | | wd 0.3 | wd 1 | wd 3 |
  |---|---|---|---|
  | width 1024, w51–60 | M\* | 0.6476 (−0.0043 ± 0.0013) | 0.6242 (−0.0277 ± 0.0022) |
  | width 1024, w41–50 | 0.6512 (−0.0007 ± 0.0006) | 0.6483 (−0.0036) | 0.6248 (−0.0271) |
  | width 2048, w51–60 | **0.6533 (+0.0014 ± 0.0010)** | 0.6518 (−0.0001 ± 0.0012) | 0.6278 (−0.0241) |
  | width 2048, w41–50 | 0.6527 (+0.0008) | 0.6520 (+0.0001) | 0.6287 (−0.0233) |

- **Selection:** c0 (repeat 0) = width 2048 / wd 0.3 / w51–60; all 5 gene splits pick it too. **K1 +0.0003 ± 0.0016 (+0.2 SE): fails. K2 +0.0014 ± 0.0010 (+1.4 SE): fails.** K3 holds (rep0 +0.0025, rep1 +0.0003). **Not kept**; K4 not run; M\* unchanged (width 1024, wd 0.3, w51–60). Flag: the selection is at the edge of the grid (width 2048).
- **Diagnostics:** gain of width 2048 / wd 0.3 by line K562 +0.0031, RPE1 +0.0000, Jurkat +0.0015, HepG2 +0.0008; by scored donors 1/2/3: 0.0000 / +0.0018 / +0.0026. 3-seed blend with sub 2: 0.6597 vs 0.6589 (+0.0008 ± 0.0007, w 0.70).
- **Single-seed vs seed-averaged (the notable result):** per seed, wd 1 is the best window average at width 2048 (0.6454 / 0.6459 / 0.6461 vs 0.6405 / 0.6423 / 0.6424 at wd 0.3), but its 3-seed average is lower (0.6518 vs 0.6533): averaging 3 seeds adds +0.0060 at wd 1 and +0.0116 at wd 0.3. The single-epoch networks get worse with decay (3-seed mean single-epoch CV at epoch 60: 0.6217 at wd 0.3, 0.6136 at wd 1, 0.5888 at wd 3, width 2048). Reading (plausible, untested): stronger decay makes the snapshots of one run more diverse, so the within-run average gains more, but that diversity overlaps with what averaging across seeds already provides. Past wd 0.3 the two variance reductions substitute for each other, and the single networks lose accuracy. Width helps a little at every wd (+0.0014, +0.0042, +0.0036), not significantly at wd 0.3.
- **Against the predictions:** h2048 wd 0.3 (+0.0014) and both window contrasts (−0.0007 to +0.0009) are inside their ranges, and so is the best cross-fitted (+0.0014, range 0 to +0.003). h1024 wd 1 (−0.0043) is below its range (−0.002 to +0.003); wd 3 (−0.0277 / −0.0241) is far below (−0.006 to +0.002); width 2048 at wd 1 / 3 beats width 1024 by +0.004, outside the ±0.002 predicted. wd 0.3 is the interior optimum on the decay axis; the width axis stays at the edge but with a non-significant gain at 3× the compute.
- **Next:** (2) donor-dropout re-test on the unchanged M\*; the bit-identity check against 3d's p 0.3 runs applies (M\* unchanged).

### 2026-12-07: step 3e (2) donor-dropout re-test: M\* fixed before running
Written before the run; criteria and prediction as pre-registered above. M\* = width 1024, wd 0.3, window 51–60 (`mlp_recipe/3_wd/avg3_h1024_wd0.3_w51-60`, CV 0.6519; seeds 3–9 reference `mlp_recipe/3_wd/new7_h1024_wd0.3_w51-60`, CV 0.6556). Candidate: p 0.3 at window 51–60. Seeds run in the order 8245 (plumbing check against `5_donordrop/grid/p030/seed_8245`, stop if not bit-identical), 3–9, 1, 2. Kept iff the 7-seed difference is > 2 SE and > 0 on each repeat.

### 2026-12-07: step 3e results, (2) donor-dropout re-test: not kept
Numbers from `preds/mlp_recipe/3e_donordrop/selection.json`, `plumbing_check.json`, log `preds/mlp_recipe/retest_3e_donordrop.log` (intermediate).
- **What was done:** p 0.3 at window 51–60 on M\* (width 1024, wd 0.3), 10 CV runs (seeds 8245, 3–9, 1, 2), ~5.0 min each (≈ 50 min).
- **Plumbing check passed:** seeds 8245 / 1 / 2 are bit-identical at window 51–60 to 3d's `5_donordrop/grid/p030` runs (max |diff| 0).
- **Primary test, seeds 3–9:** 0.6572 vs `new7_h1024_wd0.3_w51-60` 0.6556, **+0.0016 ± 0.0012 (+1.3 SE): fails** (> 2 SE required); rep0 +0.0011, rep1 +0.0021 (both > 0). **Not kept**; M\* unchanged.
- **Side, seeds 8245 / 1 / 2 (not decisive, not independent):** 0.6553 vs 0.6519, +0.0034 ± 0.0013 (= 3d's result exactly, as predicted).
- **Per seed vs averaged:** single seeds 0.6470–0.6488 (mean 0.6479) vs M\*'s 0.6406–0.6430 (mean 0.6418): **+0.0061 per seed, +0.0034 at 3 seeds, +0.0016 at 7 seeds.** The gain shrinks with the number of seeds averaged, like a variance-type gain that seed averaging already provides.
- **Diagnostics (7 seeds):** by line K562 +0.0006, RPE1 −0.0007, Jurkat +0.0044 ± 0.0019, HepG2 +0.0020; by scored donors 1/2/3: +0.0030 / +0.0011 / +0.0005 (most on one-donor entries, as in 3d). Blend with sub 2: 3 seeds +0.0024 ± 0.0009 (w 0.70), 7 seeds 0.6621 vs 0.6612, +0.0009 ± 0.0009.
- **Against the prediction:** inside the range (+0.0005 to +0.003); the 3d near miss was mostly the selection on seeds 8245 / 1 / 2 plus the variance reduction that more seeds also give.

### 2026-12-07: step 3e final: no new network
Neither (1) nor (2) was kept, so, as pre-registered, no new final network was built: the final network stays **`a3_mlp_3d_avg10`** (CV 0.6562, rep0 0.6640, rep1 0.6485, val 0.6352; val + test fitted in 3d) and the incumbent stays `blend_sub2_a3mlp_3d_avg10` (CV 0.6615, submission 4). Nothing added to `experiments.csv` (no step-final model changed).
- **Lesson of 3e:** three changes that improve the single network (wd 1: +0.004 per seed at width 2048; donor dropout: +0.006 per seed; width 2048: about +0.001) give little or nothing after seed averaging. At this point most of what helps a single seed is variance reduction, and averaging seeds and checkpoints already supplies it. Gains that survive averaging must change the bias (inputs, model family, the blend), not the variance.
- **Next:** step 3c (re-tune sub 2 for the blend with `a3_mlp_3d_avg10`), then the step-3 final blend against the incumbent.

### 2026-12-07: step 3f (post-hoc two-recipe MLP ensemble), 3c and the step-3 final blend: plan, criteria and predictions, written before any run
**Not pre-registered (provenance).** After the step 3e results were seen, one candidate was proposed and measured on the existing OOF: an equal-weight ensemble (mean of the row-standardised predictions) of `a3_mlp_3d_avg10` and the 10-seed donor-dropout network (p 0.3, w51–60, width 1024, wd 0.3: 3e's `avg3_p030_w51-60` + `new7_p030_w51-60`). Reviewer's numbers: cross-fitted blend with sub 2 0.6634, +0.0019 ± 0.0004 over the incumbent `blend_sub2_a3mlp_3d_avg10` (0.6615), both repeats positive, w 0.75 in all 5 splits. Adding `mlp_recipe/3e_wd/avg3_h2048_wd0.3_w51-60` as a third member gave +0.0004 more. User decision (2026-12-07): build and test this one candidate, without the width-2048 member, before 3c. The ensemble weights are fixed (1/2, 1/2) and not fitted; the only post-hoc choice is the candidate itself. Hypothesis, different from 3e's: the donor-dropout network failed as a *replacement* for M\*; here it is a co-member that adds diversity seed averaging within one recipe cannot supply.
- **Piece 1 (3f), build:** val + test fits for the 10 donor-dropout seeds (`preds/a3_mlp_3e_dd/seed_*`; CV OOF from `preds/mlp_recipe/3e_donordrop/grid/p030`, with a refit check: seed 8245, rep 0, fold 0 bit-identical, else stop). Then `a3_mlp_3e_dd_avg10` and the ensemble `mlp_ens_3d_dd`.
  - **Reproduction (stop if it fails):** the cross-fitted blend with sub 2 must give CV 0.6634 ± 1e-4 and Δ vs incumbent +0.0019 ± 1e-4, both repeats > 0, split weights 0.75.
  - **Criteria (the three win criteria vs the incumbent, `blend.py --incumbent`):** cross-fitted Δ > 2 SE; > 0 on each repeat; repeat 1 at each blend's repeat-0 weight > 2 SE. Kept → the ensemble is the network for 3c, and `blend_sub2_mlpens` (sub 2 as is + ensemble) is 3c's reference R. Not kept → 3c runs against `a3_mlp_3d_avg10` and the incumbent.
  - **Diagnostics (no decision):** the 3-member blend with the width-2048 avg3 (OOF only). The **20-seed control**: M\* seeds 10–19 (CV only), `M*_avg20` = seeds 8245, 1–19, its blend with sub 2 vs `blend_sub2_mlpens`. It separates recipe diversity from seed count; no switch to M\*20 in this step.
  - **Predictions:** reproduction exact; P(kept) ≈ 0.85. The 1/N seed model predicts the blend gain from 10 → 20 seeds at +0.0003 to +0.0010, so ensemble − M\*20 (blend) ≈ +0.0005 to +0.0015.
- **Piece 2 (3c), re-tune sub 2 for the blend with the piece-1 network.**
  - **Grid, fixed (tie-break: default first, then in the listed order):** SVD rank {512, 256, 1024} × ridge α {1e4, 3e3, 3e4} × denoise weight {0.75, 0.5, 1.0} × KNN weight {0.5, 0, 0.25, 0.75, 1.0} × (k, temp) ∈ {(30, 0.05), (30, 0.02), (30, 0.1), (15, 0.05), (60, 0.05)}. 675 combinations, **567 distinct settings** once KNN weight 0 collapses the (k, temp) duplicates (count corrected before any run; first written as 675 distinct); scale floor stays 0.03.
  - **How it is computed:** each prediction = T(rank, α) + d·D(rank) + w_knn·K(rank, k, temp), computed from stored parts.
  - **Selection target = the blend:** (setting, w) are chosen jointly, w on blend.py's grid 0:1:0.05.
  - **Plumbing (stop if it fails):** the default setting rebuilt from the parts reproduces `preds/sub2_transfer_knn/oof.npy` (allclose 1e-5, CV within 1e-5).
  - **Criteria vs R:**
    - **K1:** c0 (the best setting + w on repeat 0) on repeat 1, minus R at its own repeat-0 w, > 2 SE.
    - **K2:** cross-fitted selection (setting + w chosen on 4/5 of the genes with `cv.gene_splits`) − R > 2 SE.
    - **K3:** cross-fitted selection − R > 0 on each repeat.
  - **Flags:** the selection is at a grid edge; the all-rows selection differs from c0.
  - **Kept →** `sub2_3c` (val + test refitted).
  - **Prediction:** gain 0 to +0.002; P(kept) ≈ 0.3; most likely movers KNN weight / temperature and denoise.
- **Piece 3, step-3 final blend:** (`sub2_3c` if kept, else sub 2) + (the ensemble if kept, else `a3_mlp_3d_avg10`). It must meet the three win criteria vs `blend_sub2_a3mlp_3d_avg10` on honest rows. If 3c is kept, these are 3c's cross-fitted selection rows (setting and w chosen out of fold), and the repeat-1 criterion uses c0 at its repeat-0 w. Otherwise blend.py's w cross-fit. Wins → `submissions/submission_5.csv` (format checks), `experiments.csv` row; else no submission and no row.

### 2026-12-07: step 3f results, piece 1 (ensemble built; stopped at the reproduction check)
Numbers from `preds/mlp_recipe/3f/{member_check.json, ensemble.json}`, logs `preds/mlp_recipe/3f_member.log`, `3f_ensemble.log`.
- **Build:** refit check passed (seed 8245, rep 0, fold 0 bit-identical to the 3e grid rows). Val + test fitted for the 10 donor-dropout seeds (`preds/a3_mlp_3e_dd/seed_*`; single-seed CV 0.6470–0.6488). `a3_mlp_3e_dd_avg10`: CV 0.6578 (rep0 0.6651, rep1 0.6505), val 0.6405; it equals 0.3·avg3 + 0.7·new7 of 3e (max |diff| 8.6e-7). The first version of this check re-standardised avg3/new7 and reported a false "DIFFERENT"; fixed, record rewritten.
- **Ensemble `mlp_ens_3d_dd`:** CV 0.6592 (rep0 0.6668, rep1 0.6517), val 0.6401. vs `a3_mlp_3d_avg10`: **+0.0030 ± 0.0006** (rep0 +0.0028, rep1 +0.0032, val +0.0050). Gain on every line (Jurkat +0.0045, HepG2 +0.0034, RPE1 +0.0025, K562 +0.0016) and largest on one-donor entries (+0.0043 / +0.0025 / +0.0020).
- **Blend with sub 2 (cross-fitted):** 0.6632 (rep0 0.6708, rep1 0.6557), val 0.6453, w0 0.75, split w [0.75, 0.75, 0.75, 0.75, 0.70]. **vs incumbent: +0.0017 ± 0.0004 (+4.1 SE), rep0 +0.0016, rep1 +0.0019, repeat 1 at w0 +0.0020 ± 0.0006 (+3.3 SE): all three win criteria met.**
- **Reproduction check FAILED (pre-registered stop):** targets CV 0.6634 ± 1e-4 and Δ +0.0019 ± 1e-4, all split w 0.75; measured 0.6632, +0.0017, one split at 0.70 (misses by 2e-4, about 0.5 SE). Five constructions tried (ours; DD as equal z(avg3), z(new7); members not re-standardised; flat 20-seed mean; mean of z(3d10), z(avg3), z(new7)): 0.6632–0.6633, +0.0017 to +0.0018, split 4 always 0.70. The gap is not explained by the construction; the reviewer's exact procedure is unknown (rounding, finer w grid or different splits are possible). `ensemble.json` records kept = false because the reproduction failed; 3c and the 20-seed control not run. Decision pending.
- **Resolution (2026-12-07, user decision):** the reviewer confirms the gap comes from their own split: they used their own random gene groups (seed 777), not `cv.gene_splits`, and did not pass on that detail. Our numbers (+0.0017 ± 0.0004, all three criteria met) are the official ones. **3f kept**: `mlp_ens_3d_dd` is the network for 3c, and `blend_sub2_mlpens` is 3c's reference R. `ensemble.json` was updated to kept = true, and `mlp_ens_3d_dd` was logged in `experiments.csv`. The 20-seed control, 3c and the final blend continue as pre-registered.
- **Diagnostic (no decision):** 3 members (+ width-2048 avg3): blend +0.0006 ± 0.0003 over the 2-member ensemble (reviewer: +0.0004). Not taken, as decided.
- **3c preparation (done before the stop, network-independent):** sub 2 parameterised via class attributes; port check bit-identical on rep 0 / fold 0 (`preds/sub2_tune/port_check.json`). Parts grid on the 10 CV folds done in 3.9 min (`preds/sub2_tune/parts.npz`, 27 parts). `select` not run.

### 2026-12-07: step 3f results, 20-seed control (diagnostic, pre-registered, no decision)
Numbers from `preds/mlp_recipe/3f/control20.json`, log `preds/mlp_recipe/3f_control20.log`. M\* seeds 10–19 (CV only, ~4.1 min each; single seeds 0.6402–0.6436); the rebuilt first 10 seeds equal `a3_mlp_3d_avg10` exactly.
- **Network:** `M*_avg20` 0.6570 vs `a3_mlp_3d_avg10` 0.6562: **+0.0008 ± 0.0002** (10 → 20 seeds). The ensemble (0.6592) − `M*_avg20`: **+0.0022 ± 0.0006 (+3.7 SE)**, rep0 +0.0019, rep1 +0.0025.
- **Blend with sub 2 (cross-fitted):** `M*_avg20` 0.6617 vs 0.6615: +0.0002 ± 0.0002 (w 0.70); ensemble blend 0.6632 vs `M*_avg20` blend: **+0.0015 ± 0.0005 (+3.4 SE)**.
- **Reading:** about 90 % of the ensemble's blend gain is recipe diversity, not seed count. Against the prediction: seed count +0.0002 on the blend (predicted +0.0003 to +0.0010, slightly below); ensemble − M\*20 +0.0015 (predicted +0.0005 to +0.0015, top of the range). Same 20 networks' compute, so the second recipe is the cheaper way to spend it.

### 2026-12-07: step 3c results: sub 2 re-tuned for the blend with the ensemble: not kept
Numbers from `preds/sub2_tune/{selection.json, selection_rows.npz, port_check.json}`, logs `preds/sub2_tune/{grid.log, select.log}` (intermediate: not in `experiments.csv`).
- **What was done:** the 567 pre-registered settings were scored from stored parts (10 CV folds × 3 SVD ranks, 3.9 min), with (setting, w) chosen jointly for the blend with `mlp_ens_3d_dd`. R = `blend_sub2_mlpens` (sub 2 as is), cross-fitted 0.6632.
- **Plumbing passed:** the parameterised port is bit-identical to sub 2 on rep 0 / fold 0. The default rebuilt from the parts matches sub 2's OOF (max |diff| 1.5e-7, CV 0.626286 both). The fast scorer matches `blend.analyse` (max |diff| 3.4e-8).
- **Selection:** c0 = rank 1024, α 3e3, denoise 0.5, KNN w 0.25, k 30, temp 0.02, blend w 0.75; all rows: the same but α 1e4 (CV 0.6641, inflated). **K1 +0.0001 ± 0.0005 (+0.3 SE), K2 cross-fitted 0.6635 − R +0.0003 ± 0.0002 (+1.0 SE), K3 rep0 +0.0006 / rep1 −0.0001: all fail → not kept.** sub 2 stays as is.
- **Flags:** the selection is at grid edges (rank 1024, denoise 0.5, temp 0.02), and the all-rows selection differs from c0.
- **Reading:** the splits agree on less denoising (0.5) and a sharper, lighter KNN term (temp 0.02, weight 0.25). The all-rows gain is +0.0009, but only +0.0003 survives the cross-fit. With the network at w 0.75, sub 2's settings barely matter to the blend.
- **Against the prediction:** inside the range (0 to +0.002); the movers were denoise and KNN temperature, as predicted, plus rank.

### 2026-12-07: step-3 final blend: `blend_sub2_mlpens` → submission 5
- 3f kept and 3c not kept, so the final blend is sub 2 + `mlp_ens_3d_dd` (`python -m src.blend --mlp mlp_ens_3d_dd --name blend_sub2_mlpens --incumbent blend_sub2_a3mlp_3d_avg10 --save --write-submission submissions/submission_5.csv`; log `preds/sub2_tune/final_blend.log`).
- **CV 0.6632** (rep0 0.6708, rep1 0.6557), val 0.6453 (incumbent: 0.6615, val 0.6419), w 0.75. **vs incumbent: +0.0017 ± 0.0004 (+4.1 SE), rep0 +0.0016, rep1 +0.0019, repeat 1 at w0 +0.0020 ± 0.0006 (+3.3 SE): all three win criteria met.** Logged in `experiments.csv`; `submissions/submission_5.csv` written (format checks passed; mean row r with submission 4 0.997). New incumbent: `blend_sub2_mlpens`.
- Caveat for the report: the network change behind it was chosen after the 3e results were seen (one candidate, fixed equal weights). The paired gain is +4.1 SE and both repeats are positive, but it was not pre-registered.

## Lessons / failures
- **A single MLP seed is not a reliable unit of comparison.**
  - Three seeds of the same network span 0.0047 in CV. That is more than the 2-SE threshold of most paired comparisons, so the seed alone can flip a verdict: MLP vs sub 2 is −0.0053 with one seed and −0.0006 with another.
  - Averaging the seeds gains +0.0199. Neural models are therefore compared, and submitted, as seed averages from now on.
- The fold spec "hide k lines per gene in test proportions" (first version of rule 1) cannot match the test: train genes already lost lines to the test, so it would have produced 72 % one-donor entries, far harder than the test. It was replaced by donor matching before any model was scored.
- The first donor-matched folds matched the donor counts but not which lines the donors were: the partner line was a donor for 64.8 % of held-out entries against 61.2 % in the test, which would have made CV slightly easy. Partner matching was added within each donor stratum, and the folds were regenerated before any model was scored.
- **More dropout does not help the A3 MLP** (step 3a): dropout 0.35 costs up to −0.008 and 0.5 costs −0.010 to −0.024 at every epoch count. The train/val gap is variance, not a lack of regularisation, and averaging fixes it better.
- **Per-line blend weights over-fit** (step 3a): −0.0004 ± 0.0002 against one shared weight.
- **Encoding donors separately, then pooling with learned line weights, hurts** (step 3b, 1a): −0.0036 ± 0.0018 cross-fitted against the A3 input (uniform mean of the raw donor profiles). The learned table did not recover the measured line affinities.
- **Learned donor-line weights on the raw profiles add nothing** (step 3b, 1a′): +0.0001 ± 0.0010 at the default recipe. The weights stay near uniform and mostly offset the lines' different response sizes. Whole-transcriptome SVD inputs (1b) give +0.0021 ± 0.0015 at 3 seeds, mostly on RPE1. On 7 fresh seeds this falls to +0.0012 ± 0.0014, with the two repeats of opposite sign: not kept. A single-seed gain can be mostly variance reduction, which seed averaging already provides.
- **Re-weighting the donors at the input does not help the A3 MLP** (step 3b, 2a0 and 2a):
  - z-scoring each donor before the mean: −0.0010 ± 0.0016;
  - n_cells weights n/(n+c): +0.0003 ± 0.0015 cross-fitted, c from {30, 100, 300}.
  - Together with 1a′ (+0.0001), three ways of re-weighting donors all land within ±0.001 of the uniform mean.
  - Raw n_cells mostly encode the line (K562's median is 7× HepG2's), so the n_cells weights shift trust between lines: Jurkat/K562 gain, RPE1/HepG2 lose.
- The sub 1/2 hyperparameters were tuned on the old random-entry folds and val, not inside these folds, so their CV may be slightly optimistic. New models tune on repeat 0 and confirm on repeat 1 (rule 5).
- **Decaying the learning rate is worse than averaging at a constant rate** (step 3d, (1)): cosine to 0 gives a better single network but loses after checkpoint and seed averaging (−0.0034 over 60 epochs, −0.0006 over 100); averaging weights (SWA) is below averaging predictions (−0.0006, −5 SE).
- **Equalising input scales hurts slightly** (step 3d, (2)): −0.0006 to −0.0011.
- **The grid edges matter** (step 3d, (3)): the weight-decay grid used earlier in the plan ({1e-4, 1e-3, 1e-2}) would have missed the effect; computing the actual shrinkage per step (exp(−lr·wd·steps)) before choosing the grid is what moved it to {1e-2, 1e-1, 3e-1}.
- **Per-seed gains that vanish after seed averaging** (step 3e): weight decay 1 (+0.004 per seed, −0.0001 at 3 seeds, width 2048) and donor dropout (+0.0061 per seed, +0.0034 at 3, +0.0016 at 7 seeds) mostly duplicate the variance reduction that seed averaging provides. Judge network changes at the number of seeds that will be used.
- **Near misses are not kept** (step 3d, (4) and (5)): two changes with positive cross-fitted gains (+0.0020, +0.0030) failed the repeat-1 replication; at 3 seeds, K1 (repeat-1 SE ≈ 0.0014–0.0020) needs a gain of ≈ +0.003–0.004 to pass.
- **A failed replacement can be a useful co-member** (step 3f): donor dropout did not beat the base recipe at 7 seeds (+0.0016, +1.3 SE), but averaged with it, it gives +0.0022 over 20 seeds of the base recipe. Judge a variant both as a replacement and as an ensemble member, at equal compute.
