## Submission 1

- Validation score (public score on kaggle) : 0.60227


## Submission 2

- Validation score (public score on kaggle) : 0.62539


## Submission 3

- Blend of sub 2 and the Assignment 3 MLP averaged over 3 seeds; rows standardised, 0.4 × sub 2 + 0.6 × MLP (`python -m src.blend --mlp a3_mlp_avg3 --name blend_sub2_a3mlp_avg3`).
- CV 0.6533 (+0.0270 ± 0.0018 vs sub 2), val 0.6358.
- Validation score (public score on kaggle) : 0.65194 (submitted 2026-12-06; rank 12)


## Submission 4

- Blend of sub 2 and the step-3d MLP (2×1024, AdamW weight decay 0.3, dropout 0.2, mean of row-standardised predictions at epochs 51–60, 10 seeds = `a3_mlp_3d_avg10`); rows standardised, 0.3 × sub 2 + 0.7 × MLP (`blend_sub2_a3mlp_3d_avg10`, written from `preds/blend_sub2_a3mlp_3d_avg10/test.npy` with `src.blend.write_submission`).
- CV 0.6615 (+0.0083 vs submission 3, +0.0036 ± 0.0006 vs the step-3a blend, all win criteria met), val 0.6419. Mean row correlation with submission 3: 0.985.
- Written 2026-12-07, before step 3c (user decision). Validation score (public score on kaggle) : 0.65984 (submitted 2026-12-07; CV − public = 0.0017; gain over submission 3: +0.0079 public vs +0.0083 CV)


## Submission 5

- Blend of sub 2 (unchanged; step 3c kept nothing) and the step-3f two-recipe MLP ensemble `mlp_ens_3d_dd` = equal-weight mean of the row-standardised `a3_mlp_3d_avg10` (10 seeds, 2×1024, wd 0.3, w51–60) and `a3_mlp_3e_dd_avg10` (the same recipe with donor dropout p 0.3, 10 seeds); rows standardised, 0.25 × sub 2 + 0.75 × ensemble (`blend_sub2_mlpens`, written by `src.blend --incumbent blend_sub2_a3mlp_3d_avg10 --write-submission`).
- CV 0.6632 (rep0 0.6708, rep1 0.6557), val 0.6453; +0.0017 ± 0.0004 vs submission 4's blend (+4.1 SE), all three win criteria met. Mean row correlation with submission 4: 0.997 (min 0.893).
- The ensemble was proposed after step 3e's results were seen (not pre-registered by origin; see `docs/report_notes.md` → step 3f).
- Written 2026-12-07. Validation score (public score on kaggle) : not submitted yet.

## submission_7_stack_final.csv (2026-12-18)
Stack of 22 components (transfer, in-line kernel ridge, global kernel ridge with line coupling, the two
line-pair transfer maps, the four network recipes, the null pattern), weights fitted by maximising the
competition metric and cross-fitted over the gene-grouped splits.
Cross-fitted CV **0.6675**, in-sample 0.6683, val 0.6507. Against submission 5's blend: +0.0040 ± 0.0008
(+5.2 SE), positive in all four lines and at 1, 2 and 3 donors. Built by
`python -m src.models.stack --name stack_final --components ...` then `python -m src.models.submit stack_final <path>`.
Details in `docs/step4_notes.md`.

## submission_8_stack_safe.csv (2026-12-18)
The conservative selection: the same method with 7 components, one per family, almost all weights positive.
Cross-fitted CV 0.6666, val 0.6492; against submission 5's blend +0.0031 ± 0.0006 (+4.8 SE). Chosen as the
second final submission because the private half of the test set holds different knocked-down genes and this
stack has far fewer offsetting weights between near-duplicate kernel variants.

## submission_FINAL_best.csv / submission_FINAL_safe.csv (2026-12-18)
The two files to upload. `best` = `stack_v2`, 24 components (the 22 of `stack_final` plus the tensor
factorisation `tensor_a` and the learned attention `attn_a_avg5`): cross-fitted CV **0.6678**, val 0.6507,
against submission 5's blend +0.0043 ± 0.0008 (+5.4 SE). `safe` = `stack_safe2`, 8 components, one per family,
almost all weights positive: CV 0.6669, val 0.6496. Both pass the format checks and reproduce their
`preds/<name>/test.npy` on re-reading (row correlation 1.0000000). They supersede submission_7/8, which came
from the same stack without the last two families (0.6675 / 0.6666).

## submission_9_stack_v4.csv (2026-12-18) and submission_10_stack_v5.csv (2026-12-19)
`stack_v4` = 27 components, cross-fitted CV 0.6688, public **0.66719**.
`stack_v5` = 29 components (`stack_v4` plus the two gene-symbol models `symnn_a`, `symnn_p4`), cross-fitted
CV 0.6691, public **0.66738**; +0.00027 +/- 0.00012 (+2.3 SE) over `stack_v4`, positive in both repeats and
in 3 of 4 lines.

### CV to public calibration (three points, same stacking method)
    stack_v2  CV 0.6678 -> public 0.66631
    stack_v4  CV 0.6688 -> public 0.66719
    stack_v5  CV 0.6691 -> public 0.66738
Slope ~0.85, offset ~0.0017, residuals under 0.0002. Public 0.670 needs CV ~0.6717.

### Final pair selected (2026-12-19)
`submission_10_stack_v5.csv` and `submission_9_stack_v4.csv`, i.e. the two highest cross-fitted CV.
Deliberately NOT a "best + conservative" pair. `final_pair.py` (4,000 random half-splits of the 1,660 OOF
genes) measures the private-half lottery directly: per-candidate private sd 0.0059, correlation between any
two candidates 0.947-1.000, and E[max] of every pair equals the better candidate alone to within 0.00000 --
including `stack_v5` + `sub2_transfer_knn`, 0.044 apart in CV. The second slot has no measurable coverage
value, so it goes to the second-best CV rather than to a decorrelated hedge. Row correlation between the two
files: mean 0.99952, min 0.9975.
