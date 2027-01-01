# Step 5 — where the remaining error is, and what is left to take (2026-12-18)

Starting point: `stack_v2`, cross-fitted CV **0.6678**, public **0.66631** (`submission_FINAL_best.csv`).
Step 4 closed the search from the model side ("the donor information is spent", `docs/step4_notes.md` §8).
This step asks the question the other way round — *how much is there to take, and where* — and then takes
what is actually there. All numbers are on the frozen folds `cv/folds.csv` (hash 7a38ded18b).

## 1. The ceiling, measured with an honest oracle

Our models all predict a held-out entry as a weighted combination of pool entries. So the question is not
"what is the best possible prediction" but "what is the best combination of entries that already exist,
and how far from it are we". An oracle that picks the ten entries of the **target line** whose true
responses correlate best with the held-out truth bounds every such model.

Picking on the truth and scoring on the same truth would reward fitting the measurement noise, so the
oracle is split: the ten neighbours are chosen by their correlation with the truth on a random **half of
the scored genes**, and the prediction is scored on the **other half** (`probe_oracle2.py`). Its selection
can no longer exploit the noise it is scored against.

| scored on the 250 held-out genes | all | n<43 | n<76 | n<152 | n>=152 |
|---|---|---|---|---|---|
| `stack_v2` | 0.6787 | 0.5730 | 0.6462 | 0.7023 | **0.7866** |
| honest oracle, 10 in-line neighbours | **0.7366** | 0.6801 | 0.7240 | 0.7494 | **0.7891** |
| headroom | +0.058 | **+0.107** | +0.078 | +0.047 | **+0.003** |

**The whole headroom is in the entries pooled from few cells.** On the cell-rich quarter we are within
0.003 of what any in-line neighbour method can do: there is nothing left there, and the ceiling of 0.79 is
the measurement noise of the target, not a model failure. On the poorest quarter a set of ten existing
entries would score 0.68 against our 0.57.

By target line (fold 0, ~57 entries each, so indicative): RPE1 +0.119, HepG2 +0.060, K562 +0.028,
Jurkat +0.020. Jurkat is our worst line (CV 0.596 against K562's 0.724) and has almost no headroom — its
responses are simply less structured (its top 50 PCs hold 0.78 of the variance against 0.87–0.88 for the
other lines). K562 is our best line because its entries pool far more cells (median 336 against 45–79).

## 2. Why the headroom is not reachable from the donors

The headroom is real but it is not information we have. The oracle reads 250 genes of the entry's own
measurement; we only have the same knockdown measured in *other* lines, and for a gene that is poorly
measured in the target line it is poorly measured everywhere (an essential gene kills cells in every line).
Measured on fold 0 (`probe_nn.py`), each available description of a knocked-down gene recovers this much of
the oracle's ten-neighbour set, and scores this much on its own:

| description of the knocked-down gene | top-10 score | overlap with the oracle set |
|---|---|---|
| oracle (the truth) | 0.7597 | 1.00 |
| donor latent (what `gkrr` uses) | 0.5984 | 0.19 |
| donor profile over the 500 scored genes | 0.6057 | 0.22 |
| shared symbol stem | 0.2486 | 0.08 |
| column of the gene in the target line | 0.1349 | 0.03 |
| donor latent + symbol + column | 0.6098 | 0.20 |

## 3. Two descriptions of a gene that no model had used

**The symbol.** `target_symbol` is a column of train.parquet and test.csv and had never been read. Members
of a complex share a stem and a number (RPL13 / RPL15, PSMB5 / PSMB6, NDUFA8 / NDUFB3). Two knockdowns of
the same line that share a stem have a row correlation of **0.20–0.36**, against 0.005–0.016 for an
arbitrary pair; 58 % of the knocked-down genes have between 2 and 60 stem partners. The mean response of a
query's same-stem partners *in the target line* scores **0.46** on the 54 % of entries it covers, with no
donor information at all (`probe_sym.py`).

**The column.** 1,765 of the 2,050 knocked-down genes are themselves measured, so for a query (L, g) the
column of gene g in the pool's line-L block is observed even though its row is not: it says how g reacts to
every other knockdown. Factorising the line's block and mapping the gene's loading to the response with a
kernel ridge scores **0.25** on the 87 % of entries it covers (`probe_cols2.py`), again with no donors.

Both are real signal and both are **nearly redundant with the donor latent**: two genes of one complex have
similar donor profiles too, so the cosine kernel already connects them. Added to `gkrr`'s kernel as extra
channels (`src/models/symkrr.py`), the symbol is worth about +0.001 at its best weight (sym_w 0.05) and the
column channel is negative at every weight. Added to the finished stack, +0.0002 and +0.0001.

## 4. What else was tested and is not there

| idea | result |
|---|---|
| Per-gene shrinkage of the prediction by how much the donors disagree about that gene (the one thing a kernel ridge cannot express: its coefficients are shared by all 500 genes) | the best coefficient fitted **on the held-out entries themselves** is exactly 0 — not even an in-sample gain (`probe_shrink.py`) |
| Projecting the prediction on the target line's own top-k PCs | never better than k = 500; the prediction already holds 91 % of its energy in the top 20 PCs against the truth's 67 %, so it is if anything over-smoothed |
| Per-PC gains in the target line's basis | +0.0022 at k=50 fitted in-sample on 57 entries per line — within its own overfitting |
| Rescaling the prediction's component along the null pattern −m_L (the prediction's projection on it is 0.31 against the truth's 0.20 in K562, slope 0.54–0.74) | the optimum is b = 0.00: the apparent bias is regression to the mean. Cross-fitted per line: −0.0001 (`probe_null2.py`) |
| Re-weighting the SVD components of the latent (U S^a, a < 1) so that the specific directions count | +0.040 on a top-10 KNN (0.598 → 0.638) but **nothing in the kernel ridge** (0.6579 → 0.6569 at best): a ridge over all 8,268 references with learned coefficients does not need a sharp ranking |
| Per-gene Wiener filter on the donors, with the noise model fitted from the 1/n_cells dependence of the squared response (median gain 0.06 at n=20, 0.62 at n=500) | +0.003 on a top-10 KNN at exponent 0.5, negative at 1.0 |
| Nonlinearity in the donor → target map | none: the target is 1.00 and 0.98 of the linear fit in the extreme donor deciles |
| Stack weights per number of scored donors, shrunk toward the global ones | 0.6678 → 0.6679 |

## 5. What was taken

| change | cross-fitted CV |
|---|---|
| `stack_v2` (24 components, step 4c) | 0.6678 |
| + `mkrr_a`, `xfer_b`, `xfer_c` (already computed, never stacked) | **0.6688** |

Forward selection over all 30 available components, cross-fitted by gene, stops at six
(`mlp_ens_3d_dd`, `gkrr_corr`, `sub2_transfer_knn`, `xfer_k`, `mkrr_a`, `tensor_a`) for 0.6673 — so the
large stack is not carrying dead weight, and a six-component version costs only 0.0015.

## 6. On the gap to the leaderboard

The public leaderboard's top is 0.688 and we are at 0.666. Part of that gap is not model quality. The
public half has about 1,639 entries and the per-entry score has a standard deviation near 0.25, so one
submission's public score differs from its private score by about 0.01 (`PROTOCOL.md` records the same
figure). A team that uploads 40 submissions and keeps the best *on the public leaderboard* collects a
large part of that noise; the leaders have 13 to 43 entries each. Our selection is made on the
cross-validated score, which is what the private half will measure.

## 7. Step 5b: four more ideas, measured (2026-12-18)

Public confirmation first: `stack_v4` (27 components, cross-fitted CV 0.6688) scored **public 0.66719**,
against `stack_v2`'s 0.66631 at CV 0.6678. So +0.0010 of CV turned into +0.00088 of public score — the
cross-fitted CV is tracking the leaderboard essentially one for one, which is what rule 5 relies on.

| idea | why it should help | result |
|---|---|---|
| Two symbol components (`symnn_a`, `symnn_p4`) added to the 27 | the gene symbol is the only description of the knocked-down gene that is not a function of its donors | 0.6688 → **0.6691** (in-sample 0.6700, 29 components) |
| Three diverse MLP recipes at 5 seeds (`mlp3_rel_avg5` 0.6546, `mlp3_d3_avg5` 0.6528, `mlp3_sc_avg5` 0.6473) added to the 29 | more diversity in the strongest family | 0.6691 → 0.6690 (32 components): nothing. Same architecture on the same inputs — the stack already spans them |
| **Direction shrinkage of the stack weights** (`stack_reg.py`) | `stack.py` passes `l2` on the raw w, but `score_of` is scale-invariant, so that penalty only shrinks the norm and never the direction — it is inert. The honest regulariser blends the fitted direction with a reference direction | no: the cross-fitted score falls monotonically in alpha for all three references (equal weights 0.6691 → 0.6599, non-negative 0.6691 → 0.6650, best single 0.6691 → 0.6580), and choosing alpha inside the training genes gives 0.6689 against 0.6691 unshrunk. **The large cancelling weights are not a variance problem** |
| **The knocked-down gene's baseline expression** (`probe_base.py`) | `baseline_expression.csv` is loaded into `cv.Dataset` and **no model has ever read it**. CRISPRi can only lower a gene that is expressed, so for a target barely expressed in the target line the true centred response should sit near the null pattern −m_L, which the donors cannot know | the sign is right and the size is useless. Across quintiles of log1p(CP10K) of the target gene in its own line: nullness 0.100/0.061/0.104/0.163/−0.007, stack row score 0.6556/0.6578/0.6531/0.6692/0.6810, corr(expr, nullness) −0.090, corr(expr, row score) +0.076. Gating the prediction toward the null pattern by that feature, cross-fitted by gene: **+0.00004** over the plain stack, and the expression term adds +0.00004 over a constant gate |
| Re-weighting each donor by how well the target gene is expressed **in the donor line** | a donor measured where the gene is silent should be a weaker witness | none: over 7,108 (query, donor) pairs the donor's correlation with the truth by quintile of donor expression is 0.327/0.307/0.308/0.312/0.325, corr +0.039, against +0.103 for the donor's log cell count, which the models already use |

`baseline_expression.csv` is the only cell-line description the rules allow, so it is the obvious thing to
reach for; on this task it carries nothing, in either of the two ways it can enter. Worth stating in the
report as a measured negative rather than an untried idea.

**Auxiliary supervision on the non-scored genes (`aux_svd`, 2026-12-19).** New option in `src/models/mlp3.py`:
besides the 500 scored genes the network gets 128 extra heads trained to reproduce the response of the 6,046
*non-scored* genes, compressed onto the right singular vectors of that block (computed in-fold, rows centred
and normalised before projecting, so the basis is orthonormal and a Pearson loss on the coordinates is a
Pearson loss on the reconstruction). This is the full `aux` task at 1 % of its output width — `aux` itself
needed over 30 min per fold and was abandoned in step 5a. Three seeds (8245, 1, 2), against
`a3_mlp_3d_avg3` on exactly the same seeds: **0.6520 vs 0.6525, −0.0005 ± 0.0009 (−0.6 SE)**, and as a
30th stack component −0.00003. Not kept. The other 6,046 genes carry no information about the scored 500
beyond what the donors already give.

## 8. Step 5c: the donor average was never weighted (2026-12-19)

`a3_mlp.source_profiles` builds the input of **every network in the stack** — the strongest family, and the
one the stack leans on — as the *plain* mean of the same knockdown's response over all other lines. HCT116
and HEK293T count as much as the scored lines, although they come from a different laboratory and agree
about half as well, and 84 % of test entries have both of them. A query with one scored donor and two extra
donors therefore gets two thirds of its input from the weak pair. The network is told only the *target*
line (a one-hot); it never learns which lines the mean came from, and a mean cannot be un-mixed.

Ordered line-pair agreement (mean correlation between the same knockdown's response in two lines, from the
pool, `probe_dw.py`), donor line down, target line across:

| | K562 | RPE1 | Jurkat | HepG2 |
|---|---|---|---|---|
| K562 | – | 0.335 | 0.420 | 0.385 |
| RPE1 | 0.335 | – | 0.274 | 0.417 |
| Jurkat | 0.420 | 0.274 | – | 0.282 |
| HepG2 | 0.385 | 0.417 | 0.282 | – |
| HCT116 | 0.315 | 0.338 | 0.248 | 0.324 |
| HEK293T | 0.307 | 0.210 | 0.253 | 0.220 |

Donor mean against the truth on the 2,288 OOF rows, with no training at all:

| weighting | CV | 1 donor | 2 | 3 | K562 | RPE1 | Jurkat | HepG2 |
|---|---|---|---|---|---|---|---|---|
| plain (current input) | 0.4398 | 0.4170 | 0.4423 | 0.4696 | 0.4769 | 0.4421 | 0.3874 | 0.4529 |
| cells `(n/(n+20))^2` | 0.4484 | 0.4239 | 0.4514 | 0.4800 | 0.4856 | 0.4440 | 0.4043 | 0.4598 |
| agreement | 0.4456 | 0.4204 | 0.4479 | 0.4796 | 0.4780 | 0.4503 | 0.3969 | 0.4575 |
| **agreement x cells** | **0.4551** | 0.4284 | 0.4579 | 0.4905 | 0.4884 | 0.4553 | **0.4124** | 0.4645 |

Paired, gene-bootstrapped: cells +0.0087 ± 0.0008 (+10.3 SE), agreement +0.0058 ± 0.0005 (+12.5 SE),
both **+0.0154 ± 0.0009 (+16.7 SE)**. The gain is largest on Jurkat, which is the stack's weakest line
(0.5975 against K562's 0.7250).

This is not another component to stack: it is a correction to the input of the dominant family. It also
explains why `rel_in` (step 5a, 0.6546 at 5 seeds, nothing in the stack) did nothing — it handed the network
the donor count, the pooled cells and the line flags, but still a plain mean. The missing piece was never
"which lines", it was a better average. The kernel models were never exposed to this: `gkrr` multiplies the
gene similarity by a learned line coupling `C[L, L']`, so it has been line-aware all along, which is part of
why it reaches 0.6491 where the plain donor mean reaches 0.4398.

New option `donor_w` in `src/models/mlp3.py` (`none` / `cells` / `agree` / `both`), with the agreement table
computed from each fold's own pool. Degenerate check: at unit weights the weighted path reproduces the plain
mean to 1.2e-07 (float32 rounding), same NaN pattern, same donor counts. Variants `mlp3_dw` (both),
`mlp3_dwa` (agree), `mlp3_dwc` (cells). Three seeds of `mlp3_dw` running, against `a3_mlp_3d_avg3` (0.6525)
on the same seeds.

**Result (2026-12-19): not kept.** `mlp3_dw_avg3` (donor_w = both, seeds 8245/1/2) scores **CV 0.6510
against the reference's 0.6525**: −0.0015 ± 0.0012 (−1.2 SE overall; rep0 −0.0036 ± 0.0018, rep1
+0.0006 ± 0.0017, val +0.0027 ± 0.0020). As a 30th stack component, −0.00003. By line it is mixed —
Jurkat 0.5778 → 0.5826 and HepG2/K562/RPE1 all slightly down — which is the shape of noise, not of a gain.

So the +0.0154 the weighting is worth **at the donor-mean level** carries none of the way into the network.
The reading: with 6,546 inputs and the target-line one-hot, the network can already infer the donor mix from
the profile itself and discount it internally, and pre-weighting the mean only destroys information it was
using. A defect in a hand-built summary statistic is not automatically a defect in a learned model that is
handed the same raw material — worth stating in the report, since the probe was convincing (+16.7 SE) and
still predicted nothing about the model.

## 9. Choosing the two final submissions is worth nothing (2026-12-19, `final_pair.py`)

The grade uses the better of two selected submissions on the private half, and the two halves hold
different knocked-down genes, so which half a model wins on is a lottery over genes. That lottery is
reproducible on our own OOF rows: draw a random half of the 1,660 genes, score each candidate on it, repeat
4,000 times.

| candidate | CV | private mean | private sd |
|---|---|---|---|
| `stack_v5` | 0.6700 | 0.6701 | 0.0059 |
| `stack_v4` | 0.6697 | 0.6698 | 0.0059 |
| `stack_v2` | 0.6686 | 0.6687 | 0.0059 |
| `mlp_ens_3d_dd` | 0.6595 | 0.6596 | 0.0062 |
| `gkrr_corr` | 0.6498 | 0.6499 | 0.0060 |
| `sub2_transfer_knn` | 0.6263 | 0.6264 | 0.0065 |

The half-split sd is 0.0059, which reproduces the ~0.01 public-private difference recorded in `PROTOCOL.md`
(0.0059 x sqrt(2) = 0.0083). But the correlation between any two candidates' private scores is **0.947 to
1.000** — even between `stack_v5` and `sub2_transfer_knn`, which are 0.044 apart in CV — and
**E[max] of every pair equals the better candidate alone, to five decimals (+0.00000)**.

A gene that is hard is hard for every model, so nearly all of the lottery's variance is shared and the
better model wins on essentially every half. **The second final submission buys nothing.** Earlier in this
project the gain from a deliberately decorrelated second pick was put at about +0.002 by hand; measured, it
is zero. Select the two best by CV and spend no effort on which is second — all of it belongs in the single
best model.

**Per-line output head** (`mlp3_hl`, `head="per_line"`: shared depth-2 trunk, one linear output map per
target line, all maps initialised identically, routed by the existing one-hot). Motivated by the very
uneven line couplings (K562 to Jurkat 0.42, RPE1 to HEK293T 0.21): a single shared head has to average them.
3 seeds (8245, 1, 2) against `a3_mlp_3d_avg3` on the same seeds:

    mlp3_hl_avg3   CV 0.6302 (rep0 0.6375, rep1 0.6230)   val 0.6044
    difference     -0.0223 +/- 0.0019  (-11.8 SE)   rep0 -10.0 SE, rep1 -7.5 SE, val -9.4 SE

By line K562 0.6916 / RPE1 0.6644 / Jurkat 0.5526 / HepG2 0.6126 -- Jurkat, the line with the fewest
entries, collapses. Decisively rejected, the largest negative of step 5. The shared head is not averaging
the couplings away: it is pooling 6 lines' worth of gradient into one map, and per-line maps get a sixth
of the data each. With 1,200-odd entries per line that trade is catastrophic. The one-hot already lets the
trunk condition on the target line, which is apparently enough.
