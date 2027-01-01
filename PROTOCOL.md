# Evaluation protocol

These are the rules the project held itself to. They are referenced throughout `docs/` as
"PROTOCOL.md rule N". They were fixed early, before most of the modelling, and not relaxed
afterwards — which is the only reason the cross-validation numbers below can be trusted to
the third decimal.

## The metric

Pearson correlation between the predicted and true response over the 500 scored genes, per
entry, then averaged over entries.

- The knocked-down gene is skipped when it is itself a scored gene (its true value is NaN).
- A constant row has no correlation and scores 0, so no model may emit one; the fallback is
  the donor mean.
- Only each row's *pattern* matters: an additive offset and a positive rescaling leave the
  score unchanged. Every model's output is therefore row-standardised before blending, and
  blend weights are fitted on standardised rows.

## Rule 1 — cross-validation must mimic the test set entry by entry

The naive split does not work here. The released training genes have *already* lost 1 to 3
scored lines to the test set, so hiding `k` lines per gene cannot reproduce a test entry's
situation. Instead:

- Hide **one** scored-line entry per selected gene.
- Choose the genes so the held-out entries match the test set's per-entry distributions:
  scored-line donors 1/2/3 at 33/46/21 %, target line about 25 % each, extra-line donors
  (both 84 %, one 7 %, none 9 %) as closely as feasible.
- 5 folds x 2 repeats, fixed seeds, frozen in `results/folds.csv`.
- A hidden entry vanishes **completely** from its fold: not a label, not a donor, not a
  nearest-neighbour reference, not in any SVD or scaling statistic. Every other entry,
  including the two extra lines, stays.

Report the mean CV, the per-repeat CV, and for any model comparison the paired difference
with a gene-level bootstrap standard error. A change is real only if the paired difference
exceeds **2 SE**. Never compare one model's repeat-0 score against another's mean CV.

`folds.csv` is frozen (hash `7a38ded18b`). Every out-of-fold prediction file and every row
of `results/experiments.csv` refers to it, so regenerating it would invalidate all of them.

## Rule 2 — every model writes out-of-fold predictions

`preds/<model>/oof.npy` in the row order of `folds.csv`, plus `test.npy`. Nothing is
compared or stacked from anything else.

## Rule 3 — stacking only on out-of-fold predictions

Rows standardised first. Any meta-model or blend weight fitted on out-of-fold predictions
must itself be validated with folds **grouped by gene**, because genes recur across the two
repeats. Cross-fitting is not optional: picking the best of many noisy settings inflates
the winner, and the inflation here is of the same order as the gains being chased.

## Rule 4 — the experiment log holds main results only

`results/experiments.csv` gets one row per step's final model, plus any model that was
submitted or became a blend component: date, model, config, CV, validation, public score.
Intermediate results — grid candidates, seed averages along the way, re-blends that failed
the win criteria — are summarised in that step's notes under `docs/`, failures included,
and kept in the step's own output files.

## Rule 5 — choose submissions by cross-validation, never by the public leaderboard

The public leaderboard is a sanity check. When choosing among many configurations, tune on
repeat 0 and confirm the winner on repeat 1. Repeat 1 is not independent of repeat 0 (the
243 three-donor genes appear in both), so for gains under about 0.005 the gene-grouped
check is required as well. For a hyperparameter grid that means: choose the setting on 4/5
of the genes, score it on the held-out 1/5, rotate, and report *that* cross-fitted score.

## Rule 6 — pipeline code as scripts, notebooks only for exploration

Seeds fixed everywhere. Training is deterministic on CPU: refitting a seed reproduces its
out-of-fold predictions bit for bit, and this was checked rather than assumed.

## Rule 7 — format checks before every submission

Columns, ids, finiteness, no constant rows. Then re-read the written CSV and correlate it
row by row against the `test.npy` it came from.

## Rule 8 — write the report as you go

After every step, an entry in `docs/report_notes.md`: the idea, why it should help, what
was done, the CV score, kept or dropped. **Failures recorded too.** Numbers cited by path,
never from memory.

## Rule 9 — neural variants are compared only as seed averages

A single MLP's CV moves by about 0.005 with the random seed — more than most of the gains
being tested. Variants are compared as row-standardised averages over the same N seeds
(N >= 3), and the per-seed spread is reported alongside. Several changes in this project
looked like clear wins on one seed and vanished entirely after seed averaging; rule 9 is
what caught them.

## Data handling

The competition permitted only the provided files: no external perturbation, expression or
annotation data, no pretrained biological models, no gene embeddings. Any ML method was
allowed. The dataset itself is not redistributed here — see the README.
