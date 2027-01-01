# Predicting CRISPRi knockdown responses across cell lines

A Kaggle competition entry for a graduate machine-learning course (Polytechnique Montréal,
Fall 2026). The task: given a gene that has been knocked down by CRISPR interference in one
cell line, predict how the expression of 500 scored genes changes — using measurements of
the *same* knockdown in *other* cell lines.

**Final score: 0.66738** mean per-entry Pearson correlation on the public leaderboard, from
**0.43826** for the provided baseline. 18 of the 20 teams finished between 0.633 and 0.675;
the top entry was 0.67491.

The interesting part of this repository is not the score. It is the measurement discipline:
a frozen, test-shaped cross-validation protocol, paired gene-level bootstrap standard errors
on every comparison, and **every negative result written down** — which in this project means
most of them.

---

## The problem

Genes do not act in isolation. Knocking one down shifts the expression of many others.
Perturb-seq measures these shifts at scale: knock down a gene with CRISPRi, then read out
the transcriptome by single-cell RNA sequencing, pooling cells with the same perturbation
into one pseudobulk profile.

| | |
|---|---|
| Training entries | 8,497 (one per line × knockdown) |
| Cell lines | 6 — K562, RPE1, Jurkat, HepG2 scored; HCT116, HEK293T as donors only |
| Knocked-down genes | 2,050 |
| Measured genes | 6,546, of which 500 are scored |
| Test entries | 3,278 |

The response of an entry is `log(1 + CP10K)` in knockdown cells minus the same in control
cells, then centred by the mean response of that cell line — so the generic stress response
is already removed and what remains is specific to the knocked-down gene. The value of the
knocked-down gene itself is missing.

The structure that makes the task tractable: **every test knockdown was measured in at least
one other cell line, and that measurement is in the training data.** So the central question
is transfer — how does a knockdown's effect in K562 tell you about its effect in Jurkat? —
and the provided baseline, simply averaging the donor lines, already scores 0.438.

## What is actually hard here

Three things, and they took a while to see clearly:

**1. The metric is scale-free.** Only each row's *pattern* over the 500 genes matters; an
offset and a positive rescaling change nothing. That rules out most off-the-shelf losses and
makes row standardisation mandatory before any blending.

**2. Naive cross-validation is wrong by construction.** The released training genes have
*already* lost 1 to 3 scored lines to the test set. Hiding `k` lines per gene therefore
cannot reproduce a test entry's donor situation, and any split that ignores this gives
optimistic numbers. The protocol here hides **one** scored-line entry per gene and selects
genes so the held-out entries match the test set's donor-count and target-line
distributions. See [PROTOCOL.md](PROTOCOL.md) rule 1.

**3. The signal ceiling is low and the noise is large.** Entries pooled from few cells are
genuinely noisy: the donor-mean correlation is 0.33 for the lowest `n_cells` quintile
against 0.49 for the highest. An honest oracle — pick the 10 best donor neighbours using the
truth on 250 genes, score on the other 250 — reaches only 0.737. Nearly all of that headroom
sits on the entries whose *own* measurement is noisiest, which is headroom no model can take.

## Approach

The final model is a **stack of 29 components** whose weights are fitted by maximising the
competition metric directly (L-BFGS on precomputed per-row Gram matrices) and cross-fitted
over gene-grouped splits. The components span eight families:

| Family | What it does | Files |
|---|---|---|
| Gene-specific ridge transfer | Per-target-line ridge from donor profiles to scored-gene corrections, on 512 uncentred SVD directions | `sub1_transfer.py` |
| In-line nearest neighbours | KNN over knockdowns within the target line, on donor-profile similarity | `sub2_transfer_knn.py` |
| Kernel ridge | In-line, and global with a learned 6×6 line-coupling matrix (12 variants) | `gkrr.py`, `mkrr.py` |
| Line-pair transfer maps | One ridge map per ordered (donor line → target line) pair, partly shared | `xfer.py` |
| Neural networks | MLPs on donor profiles, Pearson loss, checkpoint averaging over epochs 51–60, 10 seeds | `a3_mlp.py`, `mlp_recipe.py`, `mlp3.py` |
| Tensor factorisation | Low-rank completion of the (line × knockdown × gene) tensor | `tensor.py` |
| Learned attention | Attention over donor entries instead of a fixed average | `attn.py` |
| Gene-symbol models | Nearest neighbours over knocked-down gene *symbols* — paralogues and family members share responses | `symnn.py`, `symkrr.py` |
| Null-knockdown pattern | Many knockdowns do nothing; their centred response is ≈ −(line mean) | `donor_mean.py` |

Score progression across the competition, each step measured in cross-validation before
being submitted:

| | Model | CV | Public |
|---|---|---|---|
| Baseline | donor mean (provided) | 0.4398 | 0.43826 |
| 1 | ridge transfer + SVD denoising | 0.6016 | 0.60227 |
| 2 | \+ in-line KNN | 0.6263 | 0.62539 |
| 3 | \+ MLP, blended | 0.6533 | 0.65194 |
| 4 | tuned MLP recipe, 10 seeds | 0.6615 | 0.65984 |
| 5 | 24-component stack | 0.6678 | 0.66631 |
| 6 | 27-component stack | 0.6688 | 0.66719 |
| **7** | **29-component stack** | **0.6691** | **0.66738** |

By the end, cross-validation predicted the public score to within 0.0002 across three
consecutive submissions (slope ≈ 0.85, offset ≈ 0.0017). That calibration is what made it
possible to reject small changes without spending submissions on them.

## Negative results

Most of what was tried did not work. Keeping a written record of that is the part of this
project I would defend hardest, because it is what stopped the stack from accumulating
components that only looked good once. A selection, all with paired gene-level bootstrap
standard errors, in [`docs/step5_notes.md`](docs/step5_notes.md):

| Idea | Why it should have worked | Result |
|---|---|---|
| **Per-line output heads** | Line couplings are very uneven (K562↔Jurkat 0.42, RPE1↔HEK293T 0.21), so a shared head must average them | **−0.0223 (−11.8 SE).** The shared head is not averaging couplings away, it is pooling six lines of gradient into one map. Per-line maps get a sixth of the data each and Jurkat collapses |
| **Donor weighting by reliability** | Weighting donors by cell count × line agreement improves the donor mean by +0.0154 (**+16.7 SE**) | **−0.0015** in the network. A defect in a hand-built summary statistic is not a defect in a model handed the same raw material — the network already infers donor composition and corrects for it internally |
| **Auxiliary supervision** | Force the network to also reproduce the 6,046 *non-scored* genes, compressed onto 128 orthonormal directions | −0.0005. The other genes carry nothing about the scored 500 beyond what the donors already give |
| **`baseline_expression.csv`** | The only permitted description of a cell line, and no model had read it | Mechanism real, value nil: +0.00004 as a gate, correlation +0.039 as a donor weight against +0.103 for the cell count already in use |
| **Shrinking the stack weights** | 29 components with large cancelling weights look like a variance problem | Monotonically worse for all three shrinkage targets. The cancellation is signal, not noise. (The regulariser as first written was *inert* — it penalised raw weights under a scale-invariant score. Finding that was the only reason the test meant anything) |
| **Diversified network recipes** | Three more MLP recipes at 5 seeds each | 0.6691 → 0.6690. Same architecture, same inputs: the stack already covered them |

Two methodological lessons came out of these, both recorded at the time rather than
reconstructed afterwards: an intermediate statistic improving by 16 SE predicts nothing
about the model that consumes it, and a regulariser has to be verified to *do something*
before its null result can be believed.

One more, about competition strategy rather than modelling: the second of the two permitted
final submissions turned out to be worth nothing as a hedge. Simulating the private-half
lottery directly — 4,000 random half-splits of the 1,660 cross-validated genes —
gave a per-candidate standard deviation of 0.0059 but a correlation of 0.947–1.000 between
*any* two candidates, so the expected maximum of every pair equalled the better candidate
alone to within 0.00000. Both slots went to the two highest-CV models.
([`analysis/final_pair.py`](analysis/final_pair.py))

## Layout

```
PROTOCOL.md     the evaluation rules, fixed before the modelling and not relaxed after
src/cv.py       data loading, metric, folds, fold runner, scoring, paired comparisons
src/blend.py    two-model blending with cross-fitted weights
src/models/     one file per model family (22 modules)
analysis/       one-off probes: oracles, noise ceilings, residual structure, the final-pair lottery
docs/           running notes for every step, failures included
results/        experiment log, submission log, the frozen fold assignment
```

Entry points are uniform: `python -m src.models.<name>` runs the 10 cross-validation fits
plus validation and test, checks fold isolation, finiteness and constant rows, writes
out-of-fold and test predictions, and appends a row to the experiment log.

## Running it

**The dataset is not in this repository and cannot be redistributed.** It is licensed
CC BY-NC-SA 4.0 for course use only, and derives from published Perturb-seq experiments
credited in the competition's own attribution file. The code expects the competition files
under `data/`; without them it will not run. `results/folds.csv` is included because the
cross-validation design is the part worth inspecting, and it holds only entry identifiers
and donor counts — no expression values.

```
pip install -r requirements.txt
python -m src.models.donor_mean     # reproduces the provided baseline, 0.4398
python -m src.models.stack --name stack_v5 --components ...
```

Everything was trained on a laptop CPU (Apple M5, 16 GB, no CUDA). One MLP fold takes 90 to
155 seconds; a three-seed comparison costs about 30 minutes of wall time. That constraint
shaped the work: roughly three ideas could be tested per day, which is a strong argument for
measuring carefully rather than searching broadly.

## Reuse

No licence is granted. This code is published to be read, not reused: under default copyright
it is all rights reserved. Get in touch if you want to do something with it.

The competition dataset is not in this repository and is not mine to license in any case — it
is distributed under CC BY-NC-SA 4.0 for course use only.
