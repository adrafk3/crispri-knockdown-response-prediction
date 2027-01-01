# Strategy: INF8245AE Knockdown Responses

Written 2026-12-06 from the competition files, Assignment 3, our two submissions, the leaderboard and the course lectures (L1–L10). Numbers marked *measured* were computed on the data; *estimates* are judgement and must be checked in CV.

---

## 1. Where we stand

| | Score |
|---|---|
| Best team (public) | 0.67491 |
| 10th place | 0.65607 |
| Us, submission 5 (CV 0.6632, not uploaded yet) | – |
| **Us (submission 4)** | **0.65984** |
| Us, submission 3 (rank 12) | 0.65194 |
| Us before step 2 (rank 19/20) | 0.62539 |
| Sample submission (baseline) | 0.43826 |

- Performance grade = (ours − baseline) / (best − baseline) ≈ **93.6%** now with submission 4 (90.3% with submission 3, 79% before step 2). Each +0.01 is worth ≈ +4 points of that percentage. Reaching 0.655 ≈ 92%, 0.665 ≈ 96%.
- 18 of 20 teams are between 0.633 and 0.675. The gap to the top is now ≈ 0.023 (it was ≈ 0.05 before step 2). Each further +0.01 is harder to get.
- Public vs private halves differ by ≈ 0.01 from which genes they contain (*measured*). Ranks inside the 0.65–0.675 pack will reshuffle on private. Robust CV matters more than the public score.

## 2. What the problem really is

It is **cross-cell-line transfer plus matrix completion**, not "predict a response from nothing":

- 2,050 knocked-down genes × 4 scored lines = 8,200 cells. 4,922 are in train, 3,278 in test (*measured*). Plus up to 2 extra-line measurements per gene.
- For a test (line L, gene g): we know g's response in 1–5 other lines (donors), and we know the responses in line L of ~1,230 *other* genes.
- So there are two sources of signal:
  1. **Across lines, same gene** (donors). The sample submission uses only this: 0.43.
  2. **Within line, similar genes** (genes whose knockdowns act alike, e.g. same complex, respond alike in L too). Submission 2's KNN term added +0.025 with this.
- Responses are already centred per line, so the generic stress response is removed. The remaining signal is gene-specific and noisy.

## 3. What we already know works (from our own work)

All CV numbers are on the frozen donor-matched folds (`experiments.csv` is the source of truth).

| Approach | CV | Val | Public |
|---|---|---|---|
| Donor mean (sample submission) | 0.440 | 0.429 | 0.438 |
| XGBoost long format, all features (A3) | – | 0.544 | – |
| Gene-specific ridge transfer + SVD denoising (sub 1) | 0.602 | 0.585 | 0.602 |
| A3 MLP, single seed 8245 | 0.621 | 0.605 | – |
| Sub 1 + in-line KNN (sub 2) | 0.626 | 0.611 | 0.625 |
| A3 MLP averaged over 3 seeds | 0.641 | 0.622 | – |
| 0.4 × sub 2 + 0.6 × 3-seed MLP (submission 3) | 0.653 | 0.636 | 0.652 |
| MLP, checkpoint average epochs 51–60, 10 seeds (step 3a) | 0.650 | 0.630 | – |
| 0.35 × sub 2 + 0.65 × that MLP (step 3a, not submitted) | 0.658 | 0.639 | – |
| MLP 2×1024, weight decay 0.3, checkpoint average 51–60, 10 seeds (step 3d) | 0.656 | 0.635 | – |
| **0.30 × sub 2 + 0.70 × that MLP (step 3d, submission 4)** | **0.6615** | 0.642 | **0.65984** |

Key points after step 2:
- The single MLP is **high-variance**: its CV moves by ~0.005 with the seed, training loss at epoch 40 is 0.28 vs ~0.39 on val, val peaks at epoch 33 and jumps ±0.003 between epochs. Averaging 3 seeds gave +0.020. Regularisation and seed averaging attack the same problem.
- The seed-averaged MLP is the strongest single model and still the basic A3 version: the most headroom.
- Sub 2 and the MLP make overlapping but different errors (per-entry score correlation 0.86); blending still adds +0.012 over the averaged MLP.
- Sub 2's hyperparameters have never been tuned inside these folds (rule 5); when they are, tune them **for the blend**, not alone.

## 4. Diagnostics measured on the data (use them)

- **Noise depends on n_cells.** Donor-mean Pearson by target n_cells quintile: 0.33 / 0.43 / 0.46 / 0.46 / 0.49. Weighting donors by n/(n+100) raises the donor mean from 0.4325 to 0.4403. A test entry's own n_cells is not given (test.csv has none), so weights and gates can only use donors' and training entries' n_cells.
- **Weak responses are hard.** Pearson by target response-norm quintile: 0.38 → 0.52. Weak knockdowns are mostly noise: shrink them harder.
- **Line affinity (same-gene Pearson, scored genes):**

| target \ donor | K562 | RPE1 | Jurkat | HepG2 | HCT116 | HEK293T |
|---|---|---|---|---|---|---|
| K562 | – | 0.335 | **0.420** | 0.385 | 0.315 | 0.307 |
| RPE1 | 0.335 | – | 0.274 | **0.417** | 0.338 | 0.210 |
| Jurkat | **0.420** | 0.274 | – | 0.282 | 0.248 | 0.253 |
| HepG2 | 0.385 | **0.417** | 0.282 | – | 0.324 | 0.220 |

  Donor weights should depend on the (target, donor) pair: K562 and Jurkat are both blood lines.
- **Extra lines are worth keeping** (0.433 with vs 0.400 without), with lower weight.
- **Val fold ≠ test shape.** Test genes are hidden in 1/2/3 scored lines (696/751/360 genes); val genes mostly in 1, and the val pool has fewer donors. That's why val < public.

## 5. Ranked ideas

Ordered by expected gain per hour. Each says why it should help, how to test it, and what's original about it for the report.

### Tier 0: foundation (do first, no score gain by itself)
**0.1 Test-shaped grouped CV + metric + OOF table.** Donor-matched folds as defined in PROTOCOL.md rule 1 (one hidden entry per gene; per-entry scored/extra donors and target line match the test; hiding k lines per gene cannot, see `docs/report_notes.md` → Validation), everything fitted inside the fold (L9: "every decision made from the data goes inside the folds"; "folds must match how new data arrive"). 5 folds × 2 repeats.
- Check: re-run sub 1 and sub 2 in it. CV should rank them like the public LB (0.602 < 0.625). If not, fix the CV before anything else.
- **Done 2026-12-06** (`src/cv.py`, `cv/folds.csv`). CV ranks sub 1 < sub 2 at +0.0247 ± 0.0017 and lands within 0.0015 of public for four submitted models (incl. submission 3); see `docs/report_notes.md` → Validation.

**0.2 Port the existing models** into the pipeline as OOF producers: ridge transfer (sub 1), transfer+KNN (sub 2), A3 MLP with Pearson loss, A3 XGBoost.
- Sub 1, sub 2, the donor mean and the A3 MLP are done (`src/models/`). The A3 MLP port reproduces val 0.6089 / 0.6051 exactly; CV 0.6210 (seed 8245). A3 XGBoost is not yet ported.

### Tier 1: high expected gain, low effort
**1.1 Blend sub 2 with the Pearson-loss MLP.** Standardise each row of each model, then a weighted average with the weight tuned on OOF. *Estimate: +0.01 to +0.02.*
- **Done 2026-12-06** (`src/blend.py`). With the 3-seed MLP: CV 0.6533, +0.0270 ± 0.0018 vs sub 2, w = 0.60 on the MLP (stable across repeats and gene splits). This is submission 3: public 0.65194 (+0.0266 over sub 2; CV predicted +0.0270). With the single-seed MLP: +0.0198 ± 0.0014.

**1.2 Reliability weighting by n_cells.** (a) Donor weights ∝ n/(n+c), c tuned. (b) Training-sample weights ∝ n/(n+c) in ridge/MLP losses, so noisy targets count less. *Measured +0.008 on the raw donor mean.* Original angle: a Bayesian view (L Bayesian: noise variance ∝ 1/n_cells; posterior mean = precision-weighted average).

**1.3 Line-pair donor weights.** Learn w[target line, donor line] (+ a missing-donor renormalisation). Cheap, interpretable. Sub 1's ridge partly does this; verify the MLP gets it (inputs = per-line donor profiles + availability mask, not just the average).

**1.4 Seed and fold ensembles of the MLP.** 5–10 seeds averaged (L10 "Deep ensembles"). *Estimate: +0.003 to +0.01.*
- *Measured 2026-12-06:* the single-seed CV spans 0.0047 across 3 seeds (SD 0.0024). Averaging 3 seeds gives **+0.0199 ± 0.0014**, far above the estimate (`a3_mlp_avg3`, CV 0.6409, now the best single model). Compare and submit neural models as seed averages only; more seeds are tested in step 3a, after the regularisation pass.
- *Measured in step 3a:* 5 / 10 seeds give +0.0041 / +0.0074 over 3 seeds (baseline recipe; the 1/N prediction written before was +0.0034 / +0.0060). Checkpoint averaging over epochs 51–60 adds +0.0018 ± 0.0006 on fresh seeds. Dropout 0.35/0.5 hurts. See `docs/report_notes.md`.

### Tier 2: higher ceiling, more work
**2.1 A better MLP (likely the strongest single model).**
- Inputs: each donor line's profile on all 6,546 genes compressed by PCA/SVD fitted in-fold (L7–8), an availability mask, the target line one-hot, donor n_cells, and the knocked-down gene's control expression in the target line (`baseline_expression.csv`; low expression → weak knockdown).
- Output: the 500 scored genes, maybe also an auxiliary output on all 6,546 genes (more signal per entry).
- Loss: corrected per-row Pearson (A3 Q2), possibly + small MSE.
- **Donor dropout (augmentation, L "Data augmentation"):** at training time randomly hide some donor lines of each example so that the model sees the same donor patterns as test (1–3 scored lines missing). Multiplies the training set and fixes the val/test mismatch. *Original.*
- Regularisation: dropout 0.2–0.5, weight decay; the epoch count is a **global hyperparameter chosen in CV** (never early-stop a fold on its own held-out entries: that leaks) (L2, L3, L10).

**2.2 In-line similarity model, done properly (KNN → kernel/GP).**
- Represent each knockdown by its donor-average SVD embedding (as sub 2). Predict the target-line response as a similarity-weighted combination of other genes' responses in that line.
- Upgrade: kernel ridge / GP regression on that similarity instead of top-k softmax (L "Gaussian processes, kernels and nearest neighbours"). Tune the kernel width in CV.
- Also try a similarity learned per line (the metric that best predicts in-line responses). *Original framing for the report: GP over the knockdown space.*

**2.3 Low-rank completion across lines (matrix/tensor completion).**
- Build a matrix genes × (line × measured gene), with missing blocks for unmeasured (line, gene) cells. Fill it by iterative truncated SVD (soft-impute: impute, SVD, reconstruct, repeat). This uses donors and in-line similarity *jointly*, which neither of our models does.
- Diverse from everything else → valuable in the stack. *Original.*

**2.4 Stacking meta-model.** Per-target-line linear meta-model (non-negative weights, ridge) on standardised OOF predictions. Optionally gate the weights by features such as donor count, donor n_cells, target-line, response norm of the donor mean (L9 "Stacking"; this is the top-2 team's hint). Fit only on OOF (L9: in-sample predictions overweight overfit models).

### Tier 3: only if time remains
- **3.1 XGBoost long format** (A3, 0.544): weak alone, but different errors; include in the stack only if it adds OOF gain.
- **3.2 Shrink toward 0 for low-confidence rows:** Pearson ignores scale, but in a blend a confident model should dominate rows where it is reliable. Make blend weights depend on the donors' n_cells and the donor count.
- **3.3 Multi-task across lines:** one model for all 4 lines with line embeddings vs one per line; compare in CV.
- **3.4 Null-knockdown detector (lead found 2026-12-06).** A knockdown that does nothing has a centred response ≈ −(line mean), which is a fully predictable pattern. Share of entries with r > 0.8 to it: RPE1 28 %, K562 9 %, HepG2 9 %, Jurkat 2 %. A uniform blend of sub 2 with −line mean gains only +0.0008, so the value is in predicting *which* rows are null (donor response norms, donor similarity to their own −line mean, target-gene control expression) and using that as a gating feature in the stack (2.4). Recompute the line mean inside each fold (see PROTOCOL.md data facts). Low priority until step 5 (stacking).

- **3.5 Longer training for the checkpoint-averaged MLP (flag from step 3a).** The winning window (epochs 51–60) ends at the last epoch trained, the edge of the pre-registered grid. Extending it after seeing the results would be selection on the results, so if tested, pre-register it as its own small test: e.g. windows of 10 epochs ending at 60 / 70 / 80, chosen with the same cross-fit, confirmed on fresh seeds. Expected gain small (the curve was already flattening: +0.0028 for the window ending at 40, +0.0032 at 60).

### Things not to spend time on
- Bigger architectures (transformers, deep nets): ~5k training entries, high noise. Regularised small models win here (L10 "Scale and inductive bias").
- Tuning on the public leaderboard: half the test is private with different genes.
- Predicting magnitudes or absolute levels: the metric ignores them.
- Any external data, annotations or pretrained embeddings: forbidden.

## 6. Plan

Revised 2026-12-06 after step 2 (public 0.65194, rank 12). Lessons: (1) the seed-averaged MLP is now the strongest single model (CV 0.6409 vs sub 2 0.6263) and is still the basic A3 version, so it has the most headroom; (2) single-seed MLP noise (CV range 0.0047 over 3 seeds) is larger than most gains we will test; (3) averaging 3 seeds alone gave +0.020, and the seed-scaling curve is predicted in step 3a (1/N variance model) and will be measured there. Sub 2 now carries only 0.4 of the blend, so its tuning is a side task.

| Step | Deliverable | Effort |
|---|---|---|
| 1 | `src/cv.py` (folds, metric, OOF utilities) + re-scored sub 1, sub 2. **Done 2026-12-06.** | High effort, careful |
| 2 | A3 MLP port, gene-grouped splitter, blend with sub 2 → submission 3. **Done 2026-12-06** (CV 0.6533, public 0.65194). | Short |
| 3a | **Done 2026-12-06.** Recipe kept: dropout 0.2, checkpoint average of epochs 51–60 (cross-fitted +0.0032 ± 0.0007 at 3 seeds, +0.0018 ± 0.0006 on fresh seeds). 10-seed MLP CV 0.6499; its blend with sub 2, `blend_sub2_a3mlp_reg_avg10`, has CV 0.6579, +0.0047 ± 0.0006 over submission 3, all six criteria met. N = 3 for MLP comparisons. Per-line weights not kept. Original spec: **Regularise, then scale seeds** (ideas 1.4 + 2.1 regularisation). Write the predicted gains into `docs/report_notes.md` before running (1/N variance model: 5 seeds ≈ +0.004, 10 seeds ≈ +0.007 over the 3-seed average, less after blending). (1) Small regularisation pass on the A3 MLP, every setting judged as a 3-seed average over the **existing seeds 8245, 1, 2**. The dropout-0.2 / epoch-40 candidate is the baseline and a check of the new per-epoch plumbing, in two parts: its **float32** epoch-40 OOF predictions (compared before casting to float16) must be bit-identical to `preds/a3_mlp/oof.npy` and `preds/a3_mlp/seed_{1,2}/oof.npy`; the 3-seed CV rebuilt from the float16 files must be within ~1e-4 of 0.6409. **Epochs cost one run per seed and dropout value:** there is no learning-rate schedule, so for each dropout value (0.2 / 0.35 / 0.5) train 60 epochs once and save the OOF predictions **at every epoch from 16 to 60** (the best epoch moves with dropout, and checkpoint averaging needs every epoch in its window). Save val/test only for the chosen configuration (refit it). Store per-epoch OOF in float16 (rows are standardised anyway) and keep all of epochs 16–60 until the selection is made (the averaging windows depend on the best epoch, which is not known in advance). **Candidate list, fixed in advance (~20):** epochs {25, 33, 40, 50, 60} × dropout {0.2, 0.35, 0.5}, plus checkpoint averages over the last 5 or last 10 epochs ending at each dropout value's best epoch, where "best epoch" = the best of the 5 listed epochs, chosen inside the same selection step (in the cross-fit: on the 4/5 training genes, never on all rows). Keep the grid coarse. **Selection:** choose on repeat 0, confirm on repeat 1, and report a **gene-grouped cross-fitted score** of the selection itself (choose the setting on 4/5 of the genes with `cv.gene_splits`, score it on the held-out 1/5, against the 3-seed baseline), because the best of ~20 noisy settings is inflated by ~2 paired SEs. (2) With the best recipe, average 5 and 10 seeds (8245, 1, 2, then 3, 4, … in order, so the 5-seed set is contained in the 10-seed set) and re-blend each with sub 2. Run **both the chosen recipe and the baseline recipe (dropout 0.2, epoch 40) on the new seeds 3–9** (CV only, ~8 min extra): the recipe was chosen on seeds 8245/1/2, so the new seeds are a fresh test of its gain, and having both recipes at 3, 5 and 10 seeds separates the recipe effect at fixed N from the seed-scaling effect. The recipe is selected on the MLP's own CV (simpler, no weight fitted inside the selection), but what counts is the blend: a re-blend is kept only if it beats submission 3's blend under the three win criteria, not merely the MLP baseline (a smoother MLP can sit closer to sub 2 and blend worse). Pick N for later MLP work (rule 9). (3) Cheap side test: per-line blend weights (two-model version of idea 2.4), cross-fitted by gene; expect +0.001 to +0.003. | Short |
| 3b | **Better MLP inputs (idea 2.1), strictly one change at a time, each judged as an N-seed average with its own regularisation check:** (1a) per-line donor profiles on the **same 500 scored genes** + availability mask, through a line-shared donor encoder with **identity-aware pooling** (pooling weights from a learned (target line × donor line) table or attention on line embeddings; **no n_cells yet**). Without donor identity the pooling collapses to the source mean. (1b) separately: **add** to each donor's 500 scored genes 128 in-fold SVD components of its 6,046 non-scored genes (a different hypothesis: more signal per donor). *Amended 2026-12-06 before any run:* the first spec replaced the 500 genes by an SVD of all 6,546, which drops the scored genes' detail and mixes two effects; adding keeps 1a's inputs, so 1b − 1a is one change. Plan and criteria: `docs/report_notes.md` → step 3b pre-registration. *Revised 2026-12-06 after 1a failed (−0.0036 ± 0.0018, stop rule):* (1a′) learned (target × donor) weights, softmax over the available donors, applied to the **raw** profiles before A3's first layer (init uniform, no mask input); (1b) on the **A3 network**: uniform donor mean of the 500 genes + mean of the donors' 128 SVD components. Each is judged separately against M\* with K1–K4; not combined yet. **Step 2a branch:** first **(2a0)**, pre-registered: z-score each donor's 500-gene profile before the uniform mean, no learned weights, in the A3 network (1a′'s learned table mostly offset line response sizes, e.g. RPE1 profiles are 2.6× HEK293T's, so the plain mean is implicitly weighted by response size; whether that helps or hurts is the question). Judged against M* with K1–K4. Then, since 1a′ failed, test n_cells as fixed donor weights n/(n+c) on **whichever mean wins (raw or z-scored)** in the A3 network, c ∈ {30, 100, 300} chosen by gene cross-fit (3 seeds each); if 1a′ is kept, add donor n_cells to its pooling logits as originally planned. *Results 2026-12-06:* 2a0 (z-score) −0.0010 ± 0.0016 and the n_cells fixed weights (c cross-fitted, best c = 100) +0.0003 ± 0.0015: neither kept; raw n_cells mostly encode the line (K562's median n is 7× HepG2's), so the weights shift trust between lines (Jurkat/K562 gain, RPE1/HepG2 lose); within-line n_cells weights would isolate reliability (not run; would need its own pre-registration). (2a) donor n_cells as an extra input to the pooling weights ("learned reliability-weighted pooling", idea 1.2). (2b) n_cells weighting of the **training targets** in the loss. (3) donor-dropout augmentation (original). Re-blend the best with sub 2 → submission 4 if it wins clearly against submission 3. **Closed 2026-12-06 (user decision): none of 1a, 1a′, 1b, 2a0, 2a kept; within-line n_cells weights not pursued; 2b and donor dropout moved to step 3d as changes (4) and (5)** (they change the training procedure, not the inputs). Reasons: five input changes were null or not significant for the network (1b is a weak positive: +0.0021 ± 0.0015 at 3 seeds, +0.0012 ± 0.0014 on 7 fresh seeds, +0.0009 in the blend; a diversity candidate for step 5). Within-line weights are closed for lack of power: an expected gain of ≤ +0.002 cannot pass K1/K2 at 3 seeds (paired SE ≈ 0.0015), and the fast stand-ins cannot show the network-specific line-shift loss (on the crude donor mean, shifting weight between lines helps; raw weights: +0.0094 donor mean, +0.0049 ridge, +0.0003 network; within-line: +0.0066, +0.0040, not run). *Correction 2026-12-06 (`docs/findings.md` → Review):* the earlier reading "2b negative on stand-ins (−0.002 to −0.010)" was an artefact: the per-line ridge stand-in used unnormalised sample weights, which raised its effective α (13.9 at c = 30, 20.7 at c = 100, vs the tuned 10). With weights normalised to mean 1 per line (α = 10), 2b on the stand-in gives +0.0020 ± 0.0003 at c = 30 (rep0 +0.0015, rep1 +0.0025) and +0.0017 ± 0.0005 at c = 100 (rep0 +0.0010, rep1 +0.0024). Stand-ins overstate network gains, so this is a preview, not a result. Donor dropout: its train/test motivation is gone (the network's scored-line training rows have 1/2/3 scored donors 32.9/45.8/21.3 % among rows with ≥ 1, vs the test's 33/46/21 %), but its augmentation (variance-reduction) motivation remains, which is 3d's thesis. | Medium |
| 3d | **Done 2026-12-07.** Kept: (3) width 1024 + weight decay 0.3 (+0.0078 ± 0.0012 at 3 seeds, +0.0066 ± 0.0009 on fresh seeds 3–9). Not kept: (1) LR schedule / SWA / longer training (best: constant to epoch 100, +0.0012, K1 fails), (2) input standardisation (−0.0006), (4) n_cells loss weights (+0.0020, K1/K3 fail on repeat 1), (5) donor dropout (p 0.3: +0.0030 ± 0.0013, K1 +1.8 SE fails). Final: `a3_mlp_3d_avg10` CV 0.6562 (+0.0063 over the 3a MLP); `blend_sub2_a3mlp_3d_avg10` CV **0.6615**, w 0.70, +0.0036 ± 0.0006 over the 3a incumbent, all criteria met: **new incumbent**. Details and flagged leads (grid edge: wd {0.3, 1, 3} × width {1024, 2048}; re-test of donor dropout and n_cells weights with fresh seeds as the primary test; 20 seeds) in `docs/report_notes.md` → step 3d. Original spec: **Training recipe of the A3 MLP** (the only lever that ever helped the network is variance reduction: seeds +0.020, checkpoint averaging +0.003, and 3a's best window ended at the last epoch trained, so training is noisy and unsettled). One change at a time, each judged as a 3-seed average (seeds 8245, 1, 2) against M\* = `a3_mlp_d020_w10to60_avg3` (CV 0.6441) with K1–K4 (K4 = 7 fresh seeds 3–9 vs `a3_mlp_d020_w10to60_new7`, > 0 overall and per repeat), candidates and predictions written in `docs/report_notes.md` before running, tie-break to the current recipe. Each kept change becomes the new M\* before the next one (its own seed 3–9 runs then become the K4 reference). *Amended 2026-12-06 after review (`docs/findings.md` → Review), before any run.* Changes, in order: (1) **learning-rate schedule + averaging, fixed candidate set.** Per seed, three runs: constant LR 1e-3 × 100 epochs (its first 60 epochs are M\*: plumbing check = its epoch 51–60 prediction average must reproduce M\*'s per-seed OOF), cosine decay to 0 over 60 epochs, cosine decay to 0 over 100 epochs. Candidates: constant: mean of the row-standardised predictions of the last 10 epochs ending at 60 (= M\*, the tie-break default), 70, 80, 90, 100 (covers idea 3.5), and SWA (average of the weights) over epochs 51–60; cosine 60 and cosine 100: final weights, last-10 prediction average, last-10 SWA. The network has no BatchNorm, so SWA needs no BN update. Averaging a fully decayed tail is nearly redundant (the weights barely move), so the informative contrast is decay-to-a-point vs averaging at constant LR. (2) **per-gene input standardisation at fixed input norm:** z-score each input gene over the pool's training rows, then one pool scalar restoring the raw mean row norm. Without it the inputs grow ~10× (per-gene RMS ≈ 0.095), which under Adam acts as a larger first-layer learning rate, i.e. a second change. Prediction −0.003 to +0.002 (it makes noisy low-variance genes learn as fast as the strong ones). (3) **weight decay × width:** wd {1e-2, 1e-1, 3e-1} × hidden {512, 1024}, plus M\* (1e-4, 512). With lr 1e-3 and ≈7,700 steps (60 epochs × ≈129 batches), AdamW's decay alone shrinks the weights by exp(−lr·wd·steps): 0.08 % at 1e-4, 7 % at 1e-2, 54 % at 1e-1, so the earlier grid {1e-4, 1e-3, 1e-2} spanned none to weak. (4) **2b, n_cells weights on the training targets:** per-row Pearson-loss weights n/(n+30) from each training entry's own n_cells (allowed: training entries, never the query), normalised to mean 1 within each line, so there is no line shift and no change of effective learning rate or regularisation. c = 30 from the noise fit in `docs/findings.md` §1 (b = 28), no c grid. Stand-in with normalised weights: +0.0020 ± 0.0003 (ridge, c = 30), which overstates what the network will get. (5) **donor-dropout augmentation:** for each training row and epoch, drop each donor independently with p ∈ {0.15, 0.3}, keeping ≥ 1; no dropout at prediction time. Motivation: augmentation / variance reduction (the train/test donor mismatch is gone); it is the strategy's original idea for the report. At the end: the final recipe at 10 seeds, optionally 20 (the 1/N model, c ≈ 0.025 fitted on the recipe's 3- and 10-seed CVs, predicts +0.0012 on the network and ≈ +0.0006 on the blend for ~20 min of compute), re-blended with sub 2 and judged against the incumbent blend `blend_sub2_a3mlp_reg_avg10` (CV 0.6579). **Expected:** variance-type gains shrink as seeds are added (3a's recipe: +0.0032 at 3 seeds, +0.0016 at 10) and the blend keeps about half, so ≈ +0.0005–0.0015 per kept change on the final blend; end-of-step-3 blend CV likely 0.659–0.661. Most likely winner: (1). No hard timebox (user: maximise the score first; time is not tight), but stop a change early if its pre-registered criteria clearly fail. | Medium |
| 3e | **Done 2026-12-07: nothing kept** (details in `docs/report_notes.md` → step 3e). **Grid extension + donor-dropout re-test (user decision 2026-12-07, before 3c: 3c tunes sub 2 to complement the final network, so the network is settled first).** (1) **Width × weight decay extension:** 3d's winner (hidden 1024, wd 0.3) sits at the edge of both axes. Grid: hidden {1024, 2048} × wd {0.3, 1, 3}, dropout 0.2, 60 epochs, constant LR (all else as 3d's M\*). Candidates, fixed in advance: for each of the 6 settings, last-10 prediction averages ending at 50 and at 60 (12 candidates; M\* = h1024 wd0.3 w51-60 first in the tie-break). 3 seeds (8245, 1, 2), judged against M\* = `mlp_recipe/3_wd/avg3_h1024_wd0.3_w51-60` (CV 0.6519) with K1–K4 (K4: 7 fresh seeds 3–9 vs `mlp_recipe/3_wd/new7_h1024_wd0.3_w51-60`, > 0 overall and per repeat). Plumbing check: the h1024 wd0.3 runs must reproduce M\*'s per-seed OOF. Flag (not decisive) if the winner is again at an edge (h2048 or wd 3). **Failure handling (amended 2026-12-07, before any run):** strong decay may collapse the network (wd 3: weights shrink ×0.997 per step, ≈ e^−23 over a run). A setting whose predictions are non-finite or constant on any fold/seed is recorded as failed, excluded from the candidates, and the grid continues (it does not stop the run). (2) **Donor dropout re-test, on the M\* resulting from (1):** a single pre-registered candidate, p = 0.3 (chosen in 3d on seeds 8245/1/2), **at M\*'s window as left by (1)** (no window choice, so it stays one candidate), so the **primary test is on fresh seeds 3–9**: kept if the 7-seed difference vs M\*'s seeds 3–9 is > 2 SE overall and > 0 on each repeat; the 3-seed result is reported but not decisive. No other n_cells / input re-tests. Predictions written in `docs/report_notes.md` before running. *Amended 2026-12-07 (user decision, before any run):* (2) is **skipped if (1) keeps width 2048** as the new M\* (if 2048 is selected but not kept, (2) runs at 1024); the p 0.3 re-runs of seeds 8245/1/2 must reproduce 3d's runs bit for bit at window 51–60 when M\* is unchanged (plumbing check); the final 10-seed network is built only if (1) or (2) is kept (else it stays `a3_mlp_3d_avg10`), with a blend diagnostic vs the incumbent (no decision before 3c). **Status:** pre-registered 2026-12-07 (`docs/report_notes.md` → step 3e). *(1) done 2026-12-07: not kept.* Best = width 2048 / wd 0.3 / w51–60, +0.0014 ± 0.0010 (K1 +0.2 SE, K2 +1.4 SE fail); wd 1 / 3 hurt at 3 seeds (−0.0043 / −0.0277 at width 1024) although wd 1 gives the best single seeds; M\* unchanged. *(2) done 2026-12-07: not kept:* p 0.3 on seeds 3–9 +0.0016 ± 0.0012 (+1.3 SE; rep0 +0.0011, rep1 +0.0021), 3-seed side +0.0034 (= 3d), per seed +0.0061: the gain shrinks with seeds averaged. **Step 3e closed 2026-12-07: nothing kept; the final network stays `a3_mlp_3d_avg10` (CV 0.6562), no new 10-seed run. Next: 3c.** **Order (amended 2026-12-07):** 3e (1) → 3e (2) → **final network at 10 seeds (val + test) → 3c** (sub 2 is tuned against the 10-seed network, because the blend weight depends on the network's noise: 0.60 at 3 seeds, 0.70 at 10) → final blend, judged against the incumbent `blend_sub2_a3mlp_3d_avg10` (CV 0.6615, submission 4). **Compute:** width 2048 ≈ 10–12 min per CV run; (1) ≈ 2–2.5 h, K4 at width 2048 ≈ 1.2 h more, total step 3e ≈ 4–5 h if (1) keeps width 1024, ≈ 6 h or more if it picks width 2048 (the donor-dropout re-test and the final 10-seed network then also run at 2048, ≈ 12 min per CV run): launch long runs under `caffeinate -i` (two 3d runs were slowed by the Mac sleeping). | Medium |
| 3f | **Done 2026-12-07: kept.** `mlp_ens_3d_dd` CV 0.6592 (+0.0030 ± 0.0006 vs `a3_mlp_3d_avg10`); blend with sub 2 `blend_sub2_mlpens` CV 0.6632, +0.0017 ± 0.0004 vs the incumbent, all three criteria met → submission 5 (the reviewer's 0.6634 / +0.0019 used their own gene groups, seed 777). 20-seed control: ensemble − 20 seeds of M\* +0.0022 ± 0.0006 (blend +0.0015 ± 0.0005), 10 → 20 seeds only +0.0008 (blend +0.0002): the gain is recipe diversity. Lead for step 5: more recipe-diverse members at equal compute. Original spec: **Post-hoc two-recipe MLP ensemble (not pre-registered; user decision 2026-12-07, before 3c).** Proposed by the reviewer after seeing 3e's OOF: equal-weight mean of the row-standardised `a3_mlp_3d_avg10` and the 10-seed donor-dropout network (p 0.3, w51–60), `mlp_ens_3d_dd`. Reviewer OOF: blend with sub 2 0.6634, +0.0019 ± 0.0004 vs the incumbent, w 0.75. Build val + test for the 10 donor-dropout seeds, reproduce those numbers (stop if not), judge with the three win criteria vs `blend_sub2_a3mlp_3d_avg10`. Width-2048 third member not taken (+0.0004, second post-hoc choice). Diagnostic: 20-seed M\* control (seeds 10–19, CV only). Plan, criteria, predictions: `docs/report_notes.md` → step 3f. | Short |
| 3c | **Done 2026-12-07: not kept** (567 settings, cross-fitted +0.0003 ± 0.0002 vs the ensemble blend, K1 +0.3 SE, rep1 −0.0001; sub 2 unchanged; `src/models/sub2_tune.py`). Original spec: After 3e and its final 10-seed network. *Amended 2026-12-07 (before any run):* the network is the 3f ensemble if 3f is kept, and the reference is then the blend of sub 2 with it; grid, criteria (K1–K3 on the blend, (setting, w) chosen jointly) and predictions in `docs/report_notes.md` → step 3f. Re-tune sub 2 inside the folds **for the blend with that final 10-seed network** (score the re-blend against the incumbent, not sub 2 alone): SVD rank, ridge α, KNN k / temperature / weight. *Amended 2026-12-06:* a pre-registered coarse grid, the setting chosen by gene cross-fit (`cv.gene_splits`: choose on 4/5 of the genes, score on the held-out 1/5, rotate) and kept only under K1–K3 against the incumbent blend (rule 5). Side task: ~2 s per fit. | Short |
| 4 | **New model families, at least one finished whatever its score** (originality is graded): kernel/GP in-line model 2.2 and/or soft-impute 2.3, each with an honest CV and its contribution to the stack | Medium |
| 5 | Stacking 2.4 on all OOF (+ gating features, idea 3.4) → final candidates | Short |
| 6 | Final pick: best CV stack + a conservative candidate (submission 3 or its successor: simple, stable weight) | Short |

*Update 2026-12-07 (end of step 3):* the incumbent is now `blend_sub2_mlpens` (CV 0.6632, submission 5, written, not yet uploaded); later submissions must beat it under the three win criteria (`--incumbent blend_sub2_mlpens`). A new submission must pass the three win criteria **against the current best blend** (`blend_sub2_a3mlp_3d_avg10` after step 3d, CV 0.6615; `blend_sub2_a3mlp_reg_avg10` after step 3a; submission 3 = `blend_sub2_a3mlp_avg3` is the last one uploaded; `python -m src.blend --incumbent`), not against sub 2. **User decision (2026-12-06): no upload before the end of step 3.** *Changed 2026-12-07 (user decision):* `blend_sub2_a3mlp_3d_avg10` was written as submission 4 right after step 3d, before 3c; later candidates must beat it. At the end of step 3 (after 3e and 3c), the final blend becomes **submission 5** if it beats the incumbent `blend_sub2_a3mlp_3d_avg10` (submission 4, public 0.65984) under the three win criteria; otherwise there is no new submission. Later uploads: after steps 4 and 5, if they beat the then-current best blend.

## 7. For the report (originality is graded)

Track each of these as you go, with CV numbers:
- Test-shaped grouped CV and why the provided val fold underestimates test.
- Reliability (n_cells) weighting as Bayesian precision weighting.
- Seed averaging + regularisation of a high-variance network (step 2–3a), with the 1/N prediction written before measuring.
- Learned reliability-weighted pooling of donors (identity-aware pooling + n_cells, step 3b).
- Donor-dropout augmentation to match test donor patterns.
- In-line GP/kernel model over knockdown similarity.
- Soft-impute completion across lines.
- Stacking on OOF predictions, with what each model contributes.

---

## 8. Course syllabus mapped to this problem

Source: INF8245AE Fall 2026 lectures (773 pages). ★ = directly useful here.

| Lecture | Topics | Use for this competition |
|---|---|---|
| L1 | Course intro, grading (Kaggle = 15%, report + presentation, originality) | Context |
| L2 | Basis functions, overfitting, ★ ridge/lasso, gradient methods | Ridge transfer model; choosing λ in CV |
| L3 | ★ Early stopping, ★ k-nearest neighbours, bias–variance, ERM | MLP stopping; in-line KNN (sub 2) |
| L4 | Logistic regression, cross-entropy, Newton | – |
| L5 | SVM, hinge loss, duality, ★ kernels | Kernel similarity for 2.2 |
| L6 | Perceptron → MLP, training hidden representations | MLP basics |
| L7 | ★ Training failures, initialisation, ★ preprocessing inputs/targets, ★ PCA | Input scaling, SVD/PCA of donor profiles |
| L8 | PCA, Fisher LDA, trees, ★ bagging, random forests, interpretability | Bagging/seed ensembles; feature importance for the report |
| L9 | Boosting, ★ XGBoost, ★ stacking, ★ cross-validation and leakage, novelty detection, PU learning | Core of the plan: OOF stacking, grouped folds, leakage rules |
| L9b (Bayesian) | ★ Dropout = ridge, ★ data augmentation, ★ Bayesian linear regression, ★ Gaussian processes ↔ kernels ↔ KNN, ★ input-dependent noise, ★ deep ensembles, MC dropout | n_cells precision weighting, donor-dropout augmentation, GP in-line model, MLP ensembles |
| L10 | ★ CV, training NNs, optimisers, training dynamics, ★ dropout & limiting overfitting, ★ scale and inductive bias | MLP training recipe; keep models small |

Most relevant slides if someone needs a refresher: stacking (L9 pp. 468–476), CV and leakage (L9 pp. 477–491), GP/kernels/KNN (pp. 586–602), deep ensembles and MC dropout (pp. 667–671), dropout and augmentation (pp. 525–535, 750–761).
