# Findings: residual analysis and lead hunting (2026-12-06)

Written outside the main pipeline, from the saved out-of-fold predictions in `preds/` and the data files. **Exploratory**: these analyses were not pre-registered and used quick prototypes, so they are good for ruling ideas *down*, not for proving them. Every number below uses the frozen folds (`cv/folds.csv`, hash 7a38ded18b), the competition metric (per-row Pearson, NaN-skipped), and paired gene-level bootstrap SEs (2,000 resamples of genes unless noted). Blend gains are **cross-fitted by gene**: genes split into 5 random groups (seed 321), the weight chosen on 4 groups and scored on the 5th, rotated. "Best blend" = `blend_sub2_a3mlp_reg_avg10` = 0.35 · z(sub 2) + 0.65 · z(`a3_mlp_d020_w10to60_avg10`), CV 0.6579 (z = row-standardised).

These findings are the evidence behind the decision to close the input side of step 3b and move to step 3d (the training recipe). They should be read critically.

---

## 1. Where the best blend loses points (per-entry CV scores, sliced)

| What predicts a low score | Lowest → highest quintile (blend CV) |
|---|---|
| Target entry's own n_cells (unknown at test time) | 0.520 → 0.736 |
| Donor agreement (mean pairwise Pearson between the entry's donors) | 0.497 → 0.786 |
| Target response norm (RMS over scored genes) | 0.566–0.629 (lowest two) → 0.761 |
| Donor-mean norm | 0.594–0.601 → 0.773 |
| Number of scored donors (1 / 2 / 3) | 0.648 / 0.657 / 0.676 |
| Target line | Jurkat 0.587, HepG2 0.647, RPE1 0.685, K562 0.714 |

- In **every** slice the ordering is the same: blend > MLP > sub 2, with the blend about +0.008 above the MLP. No slice exists where sub 2 beats the MLP on average (sub 2 is better on 35 % of individual entries, but which ones is barely predictable: the largest Spearman correlation of (MLP − sub 2) with any available feature is −0.13, donor agreement).
- **Loss concentration:** in z-space, 1 − r = ½ · mean_j (z(pred)_j − z(truth)_j)². The top 20 scored genes carry 14 % of the loss and the top 50 carry 26 %: HIST1H4C, NEAT1, MALAT1, HIST1H1C, MKI67, GAS5, HSPA5, SQSTM1, HMGB2, ZFAS1, TUBA1B, TMSB10, FTL, TUBB4B, H2AFZ. These are high-variance proliferation / stress programmes (loss vs truth variance across genes: r = 0.97). Per-gene correlation of prediction vs truth across entries: median 0.63 (5–95 %: 0.52–0.75).
- **Noise-ceiling estimate (low confidence):** fitting blend r ≈ a · sqrt(n/(n + b)) on the target's n_cells gives a = 0.775, b = 28; a perfect model would score ≈ 0.85 against these noisy truths. Treat as "headroom exists in model quality", not as a precise ceiling.

## 2. Ideas tested on the best blend's OOF (post-processing / combination)

All cross-fitted by gene. None helps.

| Idea | Gain vs best blend |
|---|---|
| Per-gene calibration slope (shared or per line, ridge λ ∈ {10, 100, 1000} toward 1) | −0.0005 to −0.0015 |
| Per-gene two-model blend weights (shared or per line) | −0.0005 to −0.0018 |
| Low-rank projection of predictions onto top-k PCs of the fold's pool responses (per line or all lines; k ∈ {20, 50, 100, 200}; full or 50 % mix) | −0.0005 to −0.059 |
| Sign-preserving power transform, γ ∈ {0.7, 0.85, 1.15, 1.3, 1.6} | all negative (γ = 1 optimal) |
| Non-negative stacking of existing OOFs (sub 2, recipe avg10, baseline avg10, sub 1, donor mean, in-line prototype), Nelder–Mead per split | −0.0003 to +0.0000 |
| Gated blending: separate weights per bin of donor agreement, number of donors, donor "null-ness", optionally with a z(−line mean) component | −0.0003 to +0.0001 |
| Residual correction: per (line, gene) ridge of the z-residual on donor fitness (mean / min / max log(n_cells / line median)), log donor-mean norm, donor agreement, target-gene baseline expression, nd, ne; with or without per-gene intercepts; all genes or top 20 / 50 loss genes | −0.0000 to −0.0078 |

Residuals on the top-50 loss genes do correlate with donor-mean norm (mean |r| 0.11–0.18, max 0.34) and donor fitness (mean |r| 0.04–0.12, max 0.26), but correcting them does not improve the per-row Pearson.

## 3. New model families (fold-isolated prototypes)

- **In-line collaborative filtering (plan A):** similarity between genes g and h = mean, over g's donor lines where both are measured, of the Pearson between their full 6,546-gene profiles in that line (pairwise only, hidden rows masked). Prediction = top-k softmax(s/T)-weighted mean of the h responses in the target line, excluding hidden rows. Best of k ∈ {10, 20, 50, 100, 200} × T ∈ {0.02, 0.05, 0.1, 0.2} on repeat 0: k = 50, T = 0.2, **CV 0.5264**. Added to the best blend: **weight 0 in all 5 splits, +0.0000**. Added to the MLP alone: +0.0007 ± 0.0003; to sub 2 alone: +0.0010 ± 0.0003 (sub 2's KNN term already carries this information). Per-entry score correlation with the blend: 0.75.
- **Soft-impute (plan C):** genes (2,050) × (6 lines × 500 scored genes), hard-impute with randomized SVD, hidden blocks masked; tested on one fold only (repeat 0, fold 0): best ≈ 0.515 (k = 10, 100–300 iterations) vs the blend's 0.670 on the same fold. Not pursued (crude implementation, one fold: moderate confidence).
- **Per-line linear transfer (ridge from the donor mean to the target, fold-isolated):** α = 10: CV 0.6038 (α = 3: 0.6028, α = 1: 0.5820, α = 100: 0.5611). Added to the best blend: **±0.0000** (weight ~0).

## 4. Data checks

- **Centring:** training column means per line are exactly 0, so responses are centred on training entries only (README); no constraint on test entries can be derived.
- **Expression-aware transfer:** converting each donor through baseline expression (log1p → log fold change with pseudocount ε ∈ {0.1, 0.5, 1, 3}, or the linearised factor b/(1 + b)) before averaging: +0.0005 ± 0.0001 on the donor mean (vs the uncentred average; the uncentred average itself is −0.0247 vs the centred one). Scored genes are expressed in every line (min ≈ 0.5 CP10K; only 0.2 % differ > 10× between K562 and HepG2). Negligible.
- **Donor aggregation on the donor mean:** median −0.0188, trimmed mean −0.0059; extra-line weight × 0.5 / 0.75 / 1.5: −0.0064 / −0.0017 / −0.0014; n_cells weights n/(n + 100): +0.0094 ± 0.0010.
- **Train / CV / test donor structure:** the MLP's training rows (scored-line targets, full train) have 0/1/2/3 scored donors at 7/31/42/20 %; test entries 0/33/46/21 %. Extra donors match (0/1/2: 10/6/84 % vs 10/7/84 %). CV and test entries also match on donor fitness and donor-mean norm. So donor dropout's main motivation (a train/test mismatch in donor patterns) is weak.

## 5. Fast stand-ins for step 3b changes (and their limits)

Stand-ins: the plain donor mean, and the per-line ridge of §3 (α = 10, CV 0.6038), both fold-isolated.

| Change | Donor mean | Ridge stand-in | Real network (CC's 3b runs) |
|---|---|---|---|
| Donor n_cells weights, raw n/(n + c), c = 100 | +0.0094 ± 0.0010 | +0.0049 ± 0.0012 | **+0.0003 ± 0.0015** |
| Donor n_cells weights, within-line r/(r + c), r = n / line median, c = 1 | +0.0066 ± 0.0007 | +0.0040 ± 0.0009 | not run |
| Training-target weights n/(n + c), c = 30 / 100 (≈ 2b) | – | −0.0022 / −0.0098 (vs 0.6038) | not run |

The stand-ins **overstate** network gains (raw weights: +0.005 on ridge, +0.0003 on the network), so they are previews, not results. Within-line weights spread the gain more evenly across lines but did no better than raw ones on either stand-in.

## 6. Conclusions drawn (to be challenged)

1. No large gain was found in post-processing, combination, new simple families, or the data structure. High confidence for the post-processing / combination tests; moderate for the prototypes.
2. Five input changes to the network (1a, 1a′, 1b, 2a0, 2a) were null; only variance reductions ever helped it (seeds +0.020, checkpoint averaging +0.003), and step 3a's best window ended at the last epoch trained. Hence step 3d: learning-rate decay + weight averaging, per-gene input standardisation, weight decay / width.
3. Realistic end of step 3: blend CV ≈ 0.660–0.663 (likely), 0.6579 if nothing passes.

---

## Review pass (2026-12-06)

A read-only review of the sections above, plus one re-check (the normalised 2b stand-in). Neither was pre-registered. The resulting spec changes are in `docs/strategy.md` §6, rows 3b, 3d and 3c.

**What holds**
- **§2:** the post-processing and combination nulls; all are cross-fitted by gene.
- **§3:** the new simple families add nothing to the blend. The in-line similarity model gets weight 0, consistent with sub 2's KNN term already carrying that information.
- **§4, the training rows' donor mix:** exact by counting. A train gene hidden in h test lines contributes 4 − h scored-line training rows with 3 − h scored donors each: 360 / 1,502 / 2,088 / 972 rows, i.e. 0 / 1 / 2 / 3 donors = 7.3 / 30.5 / 42.4 / 19.7 %. Among rows with ≥ 1 donor that is 32.9 / 45.8 / 21.3 %, against the test's 33 / 46 / 21 %. The train/test mismatch argument for donor dropout is therefore right.

**Corrected**
- **§5, the 2b stand-in (training-target weights):** the "negative" result was an artefact. The per-line ridge used unnormalised sample weights, so smaller weights acted as a larger ridge penalty: effective α 13.9 at c = 30 and 20.7 at c = 100, against the tuned 10. §3's own α curve falls by 0.043 between α = 10 and 100.
  - Re-run with weights normalised to mean 1 per line (α = 10): c = 30 **+0.0020 ± 0.0003** (rep0 +0.0015, rep1 +0.0025); c = 100 **+0.0017 ± 0.0005** (rep0 +0.0010, rep1 +0.0024).
  - Unnormalised, as in §5: −0.0022 and −0.0098.
  - Stand-ins overstate network gains (§5), so this is a preview, not a result. 2b moves to step 3d as change (4), with per-line mean-1 weights n/(n+30).

**Weak, and how the decision now uses them**
- **§4 / §6, donor dropout:** only the mismatch motivation is gone. The augmentation motivation remains (several donor subsets per training row, a variance reducer, which is 3d's thesis), and this is the strategy's original idea for the report. Moved to step 3d as change (5).
- **§5, within-line n_cells weights:** closing them is right, but the reason is power, not the stand-ins.
  - The expected gain (≤ +0.002) is below what K1/K2 can detect at 3 seeds (paired SE ≈ 0.0015).
  - The stand-ins cannot show the network-specific loss from shifting weight between lines: on the crude donor mean that shift *helps*, while on the network raw weights cost RPE1 −0.0025 and HepG2 −0.0021.
- **§6.2, "five input changes were null":** 1b is a weak positive, not a null: +0.0021 ± 0.0015 at 3 seeds, +0.0012 ± 0.0014 on 7 fresh seeds, +0.0009 ± 0.0010 in the blend. Keep it as a diversity candidate for step 5.
- **§1, loss concentration:** the r = 0.97 between a gene's loss and its truth variance follows from the narrow spread of per-gene correlations (0.52–0.75). Errors scale with signal size, and no gene is singled out, so it is not a lead.
- **§1, noise ceiling:** n_cells of the same gene correlate across lines (Spearman 0.15–0.60 between scored lines, 0.89 between HCT116 and HEK293T). The fit on the target's n_cells therefore also absorbs donor noise: b = 28 overstates target noise, and 0.85 is likely a lower bound on a perfect model's score.
- **§6.3, the forecast:** optimistic. Variance-type gains shrink as seeds are added (3a's recipe: +0.0032 at 3 seeds, +0.0016 at 10), and the blend keeps about half. Expect ≈ +0.0005–0.0015 per kept 3d change on the final blend, and an end-of-step-3 blend CV of 0.659–0.661.

**3d spec amendments** (in `docs/strategy.md` §6, row 3d):
- a fixed candidate set for the learning-rate schedule: constant 100 epochs (its first 60 are M\*, which gives a plumbing check), cosine 60, cosine 100; prediction vs weight (SWA) averaging;
- per-gene input standardisation at a fixed input norm (otherwise it doubles as a first-layer learning-rate change);
- weight decay {1e-2, 1e-1, 3e-1} instead of {1e-4, 1e-3, 1e-2}: at lr 1e-3 over ≈7,700 steps, AdamW shrinks the weights by only 0.08 % / 7 % at 1e-4 / 1e-2, against 54 % at 1e-1;
- 2b and donor dropout added as changes (4) and (5);
- optionally 20 seeds for the final model (1/N model: +0.0012 on the network, ≈ +0.0006 on the blend).
