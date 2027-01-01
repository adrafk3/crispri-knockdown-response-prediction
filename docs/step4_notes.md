# Step 4 — new families and stacking (2026-12-18)

Everything below uses the frozen folds `cv/folds.csv` (hash 7a38ded18b), the competition metric, and the
the working rules in PROTOCOL.md. The step-3 pipeline was rebuilt from scratch in this session and reproduces its
published numbers, so every comparison here is on the same rows:

| rebuilt | CV | previously logged | val |
|---|---|---|---|
| `donor_mean` | 0.4398 | 0.43977 | 0.4290 |
| `sub1_transfer` | 0.6016 | 0.60160 | 0.5854 (port check passed, test r = 1.0000000 vs `submission_1.csv`) |
| `sub2_transfer_knn` | 0.6263 | 0.62629 | 0.6107 (port check passed vs `submission_2.csv`) |
| `a3_mlp_3d_avg10` | 0.6565 | 0.65623 | 0.6363 |
| `a3_mlp_3e_dd_avg10` | 0.6580 | — | 0.6406 |
| `mlp_ens_3d_dd` | 0.6595 | 0.65923 | 0.6407 |
| `blend_sub2_mlpens` (submission 5) | 0.6635 | 0.66325 | 0.6457 (public 0.66154) |

## 1. The new family: a global kernel ridge with line coupling (`src/models/gkrr.py`)

Submission 2 holds the two signals of the problem apart: a per-line ridge that transfers the donor profile,
and a KNN term inside the target line. Step 3's network only ever saw the first one. The model below holds
both in a single kernel ridge.

Every entry is described by `z`, the reliability-weighted mean of the SVD-512 latents of its donors'
responses (weights `(n/(n+20))^2` from the donors' cell counts). The references are the pool entries of
**all six lines**, and the kernel between a query `(L, g)` and a reference `(L', h)` is

    k = C[L, L'] * exp( (cos(z_g, z_h) - 1) / gamma ),    C[L, L] = 1,  C[L, L'] = beta otherwise

solved as `(K + lambda * diag(1/reliability)) a = Y`, with each reference's ridge penalty divided by its own
reliability `n/(n+50)`, and the reference responses standardised row by row (the metric only sees patterns).

Two limits show why the single kernel contains both signals. With `beta = 0` it is the in-line kernel ridge:
a smoother over the other knockdowns of the target line, i.e. submission 2's KNN term with every reference
instead of thirty and with a proper ridge. And the reference `(L', g)` — *the same knockdown in another line*,
whose donor latent is almost exactly the query's — carries kernel weight `~ C[L, L']`, so the donor-mean
transfer appears automatically with a learned per-line weight.

Measured on the frozen folds:

| model | CV | val |
|---|---|---|
| `sub2_transfer_knn` (the previous best single model) | 0.6263 | 0.6107 |
| `krr_a` — in-line only (`beta = 0`) | 0.6365 | 0.6188 |
| **`gkrr_a` — with line coupling (`beta = 0.3`)** | **0.6491** | **0.6322** |

`gkrr_a` beats the whole of submission 2 by **+0.0228 CV** and `krr_a` by +0.0126 ± 0.0010 (+13 SE). It is
deterministic, has no seeds to average, and its full CV + val + test run takes about two minutes.

The hyperparameters are flat around the chosen point (`beta` 0.25–0.35 all within 0.0003 of each other on
three folds; `gamma`, `lambda`, the donor weights and the SVD rank likewise), so this is not a tuned fit.
What does matter: the reference reliability weights (removing them costs ~0.01), standardising the reference
responses (+0.005), and including the extra lines among the references (+0.0035).

## 2. Stacking on the metric itself (`src/models/stack.py`)

The weights are fitted by maximising the competition metric directly rather than a squared error. With every
component standardised row by row, the score of a weight vector `w` on entry `n` is
`(w·c_n)/sqrt(w' G_n w)`, where `c_n[k] = <component k, truth>` and `G_n[k,l] = <component k, component l>`.
Those two small arrays are precomputed once per entry, so the objective and its gradient are free and L-BFGS
solves it exactly. The weights are then cross-fitted over the gene-grouped splits (rule 3), which is what
the table below reports; the in-sample value is given next to it and the two agree to 0.0005, so the stack
is not overfitting its weights.

## 3. What did not work (tested, on the same folds)

| idea | result |
|---|---|
| A network taking both channels (donor profile **and** the in-line kernel ridge, whose training-row values are exact leave-one-out predictions, so train and test rows see the same thing) | 0.6489 vs 0.6521 for the plain network, same seed, same three folds — **worse** |
| The same, as an additive correction to the kernel ridge (`output = z(kernel) + r·net`) | 0.6434 / 0.6445 — clearly worse |
| Loss on all 6,546 measured genes instead of the 500 scored ones | 0.6516 vs 0.6521 — nothing, and three times slower |
| Learned diagonal metric for the kernel (fitted in closed form so that `sum_k w_k z_qk z_rk` predicts the response agreement of reference pairs — no pair is ever formed explicitly) | 0.6269–0.6581 vs 0.6594 — the plain SVD metric is better at every regularisation and every mix |
| Line-by-line similarity instead of donor means (`src/models/mkrr.py`) | CV 0.6115 alone, and no weight in the stack |
| Denoising the reference responses with their own leave-one-out predictions | −0.001 to −0.004 |
| Denoising the *donors* before the kernel | −0.002 to −0.010 (it collapses the similarity structure) |
| Multi-scale kernels, a linear kernel term, a coupling scaled by the measured line agreement | all within noise of the single-width kernel |
| Stack weights per target line (shrunk toward the global ones) | flat, 0.6647 → 0.6644 |
| More kernel variants in the stack (eight of them) | 0.6646 → 0.6645: the family saturates |

The one small positive outside the main line: shrinking the **donors of the network** toward their own
leave-one-out predictions, +0.002 at one seed on three folds — kept only as an extra recipe for ensemble
diversity, not as a claim.

## 4. Directed line-to-line transfer (`src/models/xfer.py`)

Every model above treats the donor's cell line as a **scalar**: the kernel multiplies the gene similarity by
a coupling `C[L, L']`, and the network averages the donors into one profile before it is told which line it
must predict. None of them can therefore express a *rewiring* between lines — "the module that answers in
RPE1 appears as a different module in K562". This model can. For each ordered pair (source line `L'`, target
line `L`) it fits a ridge map

    A[L'->L] :  latent of the response of gene g in L'  ->  response of gene g in L over the 500 scored genes,

trained on every knockdown measured in both lines (1,000–1,800 genes per pair, well above the latent
dimension). The source side is L2-normalised and the target side is centred and normalised, since the metric
only sees a row's pattern; an unpenalised intercept lets the map keep the target line's own mean pattern. A
query's prediction is the reliability-weighted mean of the maps applied to each of its donors. A kernel
version (`kernel=True`) replaces the linear map with a kernel ridge over the same shared genes.

| model | CV | val |
|---|---|---|
| `xfer_a` — linear map, rank 512, `lam` 0.5, 20 % mixed with a line-agnostic map | 0.6253 | 0.6097 |
| `xfer_k` — kernel version, `lam_k` 0.3, donors weighted by their pair's leave-one-out quality | 0.6263 | 0.6100 |
| `xfer_c` — linear map into the top 128 response PCs | 0.6174 | 0.6021 |

Alone the family is below the global kernel (0.6491), but it is the *only* component that is not a function
of the donor mean, and it survives the stack with a small, very stable weight (split sd 0.008). Weighting a
donor by how well its line pair transfers (measured by exact leave-one-out over the pair's shared genes,
`_quality`) is worth +0.001; the number of cells already captures most of that information.

## 5. Also tested and rejected in this step

| idea | result |
|---|---|
| Recalibrating the finished prediction in the basis of the response's principal components (gains per PC fitted on the metric, basis taken from the two never-scored extra lines so that it cannot leak) | +0.0002 at 4–24 PCs — the prediction's gene-space calibration is already right |
| Using the **transpose** of the response matrix: to predict the effect of knocking down *g* on gene *h*, read what happened to *g* when *h* was knocked down in the same line | the matrix is not symmetric: corr(R[g,h], R[h,g]) = +0.008 (K562), +0.009 (RPE1), +0.001 (Jurkat), +0.014 (HepG2), and only 264 of the 500 scored genes are ever knocked down |
| A direct path from the donor profile to the network's output (learned scalar or per-gene gain added to the net's prediction) | 0.6544 / 0.6517 vs 0.6521 at the same seed — within seed noise |
| SVD of the donor profile over the non-scored genes as extra network inputs (`mlp3_svd`, 5 seeds) | 0.6548 alone; adds 0.0000 to the stack |
| Per-gene standardisation of the targets inside the kernel solve (`col_std`) | 0.6534–0.6574 vs 0.6594 |

## 6. The two final stacks

| stack | components | cross-fitted CV | in-sample | val | rep0 / rep1 |
|---|---|---|---|---|---|
| `stack_final` | 22 | **0.6675** | 0.6683 | 0.6507 | 0.6756 / 0.6594 |
| `stack_safe` | 7 | 0.6666 | 0.6668 | 0.6492 | 0.6740 / 0.6591 |
| `blend_sub2_mlpens` (submission 5, public 0.66154) | 2 | 0.6635 | — | 0.6457 | 0.6708 / 0.6553 |

Paired against submission 5's blend, with the stack's per-row scores taken from the gene-grouped
cross-fitting so that no weight ever saw the row's own gene (`cmp_stack.py`):

- `stack_final` **+0.0040 ± 0.0008 (+5.2 SE)**; by line HepG2 +0.0033, Jurkat +0.0048, K562 +0.0040, RPE1 +0.0039; by number of scored donors 1/2/3 +0.0053 / +0.0029 / +0.0043.
- `stack_safe` **+0.0031 ± 0.0006 (+4.8 SE)**, positive in every line and every donor count as well.

`stack_safe` exists because the 22-component stack carries large offsetting weights between near-duplicate
kernel variants (gkrr_a +0.70 against krr_a −0.40 and gkrr_g10 −0.36). Those weights are stable across the
gene-grouped splits, and the cross-fitted score is the honest estimate for unseen genes, but the private half
of the test set holds *different* knocked-down genes, so the seven-component stack — mostly positive weights,
one component per family — is the safer of the two final selections and costs only 0.0009 of CV.

Files: `submissions/submission_7_stack_final.csv`, `submissions/submission_8_stack_safe.csv` (both pass the
format checks of `src/blend.check_submission`, and re-reading each file reproduces `preds/<name>/test.npy`
with a per-row correlation of 1.0000000).

## 7. Starting from the data instead of the pipeline (step 4c)

The six models above all read the same thing: the donors' mean response, a 500-number vector formed before any
model starts. Their predictions correlate 0.86 to 0.97 with each other per entry, which is why each new family
added at most 0.001 to the stack. This section rebuilds from the tensor itself, and records what that bought.

### Where the remaining loss actually is

Score of `stack_final` by octile of the **target** entry's cell count (the quantity that sets how noisy the
truth is; it is unknown at prediction time, so no model can use it):

| n_cells | 2–31 | 32–47 | 48–63 | 64–87 | 88–122 | 123–192 | 193–371 | 376–1875 |
|---|---|---|---|---|---|---|---|---|
| score | 0.494 | 0.605 | 0.643 | 0.655 | 0.729 | 0.739 | 0.739 | 0.746 |

The score saturates at about 0.75 (0.755 for the richest 5 %) and collapses to 0.49 for the poorest. Roughly
half of the distance to 1.0 is the measurement noise of the target, which is irreducible: the per-entry Pearson
is taken against a noisy truth, and since the optimal prediction of a zero-mean-noise target is still the
conditional mean of the signal, no reweighting or calibration can recover it.

### `src/models/tensor.py` — latent factors on the tensor

`R[L, g, :] ~ u_g . A_L . B`: an embedding `u_g` per knocked-down gene, learned jointly from every line that
measured it, a decoder `A_L` per cell line, a shared gene basis `B`; weighted alternating least squares, each
block in closed form, rows centred and normalised so that every entry weighs the same as in the metric.
`pool_embeddings()` returns the exact leave-one-out embedding of every pool row (the row's own measurement
removed from its own embedding), which differs from the plain one by 34 % on average.

| variant | fold 0 |
|---|---|
| dim 64 / 128 / 192 / 256 (rank 256) | 0.607 / 0.625 / 0.631 / 0.632 |
| fitted on the 500 scored genes only | 0.587–0.590 |
| embedding on all genes, decoder refitted on the scored genes | 0.617–0.624 |

Full CV 0.6203 (val 0.6010). Fitting on the scored genes alone is clearly worse: the 6,046 unscored genes are
what pins the embedding down. Standalone it is the weakest family here, and it adds +0.0002 to the stack.

### `src/models/attn.py` — learned attention, a neural kernel

`prediction = sum_r softmax(<Wz_q, Wz_r>/tau + bias[L_q, L_r]) y_r` over the target line's entries plus the
query's donors, `W`, `tau` and the 6x6 line bias learned end-to-end against the metric, `z` the same unit-norm
donor latent gkrr uses. Best single seed on fold 0: 0.6447 (dim 128, weight decay 1.0, 60 epochs); five-seed
average CV 0.6348, against **0.6491 for gkrr's fixed cosine kernel**. Initialising `W` to the identity, so that
the model *starts* on gkrr's kernel, gives 0.6392 — worse still. Mixing the attention and the direct network in
one network with a learned gate: 0.6502, below the plain network's 0.6626 at the same seed.

The reason the fixed kernel wins is informative and worth stating in the report: gkrr solves a **ridge**, whose
coefficients on the references may be *negative*, while a softmax attention can only form a convex combination.
The expressiveness that matters here is the sign of the reference weights, not the similarity measure.

### Everything else tried in this step, and rejected

| idea | fold 0 (reference: the same seed's plain network, 0.6626) |
|---|---|
| The tensor embedding as an extra network input (leave-one-out for training rows) | 0.6442 (dim 128), 0.6458 (dim 256) |
| The embedding *instead of* the donor profile | 0.6471 — nearly as good as the raw 500 numbers, so it is not a worse summary, just not a better one |
| Each source line's response given separately (6 x 500 inputs + presence flags), so the first layer can transfer per line pair as `xfer` does | 0.6448; with weight decay 1.0 / 3.0: 0.6472 / 0.6177 |
| Donor reliability as input (donor count, pooled cells, which lines are present) | 0.6599 |
| Training only on the four scored lines (the extra lines stay donors) | 0.6542 |
| Three hidden layers / one hidden layer | 0.6589 / 0.6345 |
| A gain per measured gene on the finished prediction, fitted on the metric and cross-fitted by gene | 0.6683 -> 0.6681, gains within 0.91–1.10 even unregularised |

### What this step produced

`stack_v2` = the 22 components of `stack_final` plus `tensor_a` and `attn_a_avg5`: cross-fitted CV **0.6678**,
val 0.6507, against submission 5's blend **+0.0043 ± 0.0008 (+5.4 SE)**, positive in all four lines and at 1, 2
and 3 donors. `stack_safe2` = eight components, one per family: 0.6669, val 0.6496.
Files: `submissions/submission_FINAL_best.csv`, `submissions/submission_FINAL_safe.csv`.

The honest conclusion: rebuilding from the tensor confirmed the diagnosis (the donor mean is not a lossy
summary -- an embedding learned from the whole tensor matches it but does not beat it) and bought 0.0003. The
gap to the leaders is not in the representation of the donors, nor in the calibration of the output, nor in the
similarity measure of the kernel; those three are now measured and closed.

## 8. Residual analysis: proving our own ceiling (step 4d)

Public score of `submission_FINAL_best.csv` (= `stack_v2`): **0.66631**, against a cross-fitted CV of 0.6678 —
0.0015 apart, exactly the tracking recorded in `PROTOCOL.md`, and +0.0048 over submission 5's 0.66154 where the
CV predicted +0.0043. The stack's offsetting weights transfer to unseen genes.

Before looking for more architectures we asked the question that should have come first: **is what the stack
misses structured, or is it noise?** The residual of an entry is the part of its row-standardised truth that is
orthogonal to its prediction — what the prediction cannot explain at its own best scaling. Entries in the top
quartile of cell count (n_cells >= 192, 574 of 2,288, score 0.7426) are reported separately: there the truth is
nearly noise-free, so a residual is model error, not measurement error. Code: `resid.py`, `resid2.py`.

| question | all entries | cell-rich entries |
|---|---|---|
| Shared residual subspace: variance of held-out entries explained by 20 directions learned on the others | 0.347 (random subspace 0.040) | 0.341 (0.040) |
| Same knockdown, different lines: correlation between the two residuals | **−0.064** (different genes +0.001) | **−0.106 ± 0.030** |
| Residual aligned with the donor mean / with the null pattern | −0.018 / −0.004 | −0.017 / +0.037 |
| Bias per measured gene (rms, against what pure noise gives) | 0.0212 (0.0209) | 0.0547 (0.0417) |

The shared subspace looks dramatic but is not evidence of anything: gene responses are strongly correlated, so
*any* residual lies in a low-rank gene subspace. What matters is whether an individual entry's direction inside
it can be predicted. The same-gene correlation is the informative line: it is **negative**, not positive. A
leftover gene-level component would make it positive; a prediction sitting near the cross-line mean makes
deviations from that mean mechanically anti-correlated, which is what we see. The donor information is spent.

### The decisive test

Two different model classes were asked to predict the residual, both validated with the knocked-down gene held
out, and with a control showing the machinery finds signal when there is signal:

| predictor of the residual | all | cell-rich |
|---|---|---|
| kernel smoothing over donor-profile latents (gkrr's kernel, gamma 0.3–1.0, coupling 0.3–1.0) | −0.002 to +0.009 | +0.012 to +0.022 |
| ridge map from the donor profile and the line to the residual (lam 30–3000) | +0.001 to +0.007 | +0.015 to +0.020 |
| the mean residual of the same cell line | −0.005 | −0.004 |
| *control: the same kernel smoothing applied to the truth instead of the residual* | *+0.425* | — |

And what exploiting that skill would be worth, since a prediction `p + c*e_hat` scores
`sqrt(proj^2 + (rho*sqrt(1-proj^2))^2)` at the best `c`:

| | score now | score with the residual exploited | gain |
|---|---|---|---|
| all entries | 0.6686 | 0.6686 | **+0.00003** |
| cell-rich entries | 0.7426 | 0.7427 | **+0.00015** |

**Conclusion.** What the stack misses is, to within a few thousandths of a correlation, orthogonal to
everything we can build from a knockdown's cross-line signature and its cell line — the information this
competition provides. Two unrelated function classes agree, on the entries where noise cannot be blamed, and
the control rules out a broken test. This closes the search from our side: the remaining distance to the
leaders is not more signal waiting in these features, and the twenty-odd architecture variants of sections 3,
5 and 7 failing is the same fact seen from the other end.

What it does **not** prove: that no feature construction exists which carries signal. It tests predictability
from the donor-profile latents and from the donor profile itself. A representation nobody here has written
could still hold something — `baseline_expression.csv`, the only description of a cell line the rules allow,
is used by our models only as a line index, and remains the least explored input in the data.
