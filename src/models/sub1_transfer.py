"""Submission 1: the competition entry's first model, reimplemented as a pipeline component.

Gene-specific ridge transfer + SVD denoising (public 0.60227). Behaviour is unchanged from the original
exploratory version; the only edits are structural, so that the model fits the fold runner and can be
held to PROTOCOL.md rule 1:
- the original globals (R, TRUE_SCORED, meta_line, meta_gene, SCORED_IDX, scored_genes, len(meta)) became
  attributes set in fit() from the pool, so the model can see nothing outside its fold;
- fit() takes the pool Dataset; its rows are the original pool_rows, in the same order;
- predict(queries) converts the query table to the original list of (line, gene) and calls
  predict_entries(entries).
Constants, arithmetic and seeds are unchanged, and the equivalence was checked against the original
test predictions rather than assumed. Step 3c made the four hyperparameters class attributes whose
defaults are the original constants (same values, same arithmetic).

    python -m src.models.sub1_transfer
"""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from src import cv

NAME = "sub1_transfer"

RNG_SEED = 0

SCORED_LINES = ["K562", "RPE1", "Jurkat", "HepG2"]
EXTRA_LINES = ["HCT116", "HEK293T"]
ALL_LINES = SCORED_LINES + EXTRA_LINES
SCORED_LINES_SET = set(SCORED_LINES)

TRANSFER_RANK = 512
TRANSFER_ALPHA = 10000.0
TRANSFER_SCALE_FLOOR = 0.03
TRANSFER_DENOISE_WEIGHT = 0.75

CONFIG = {"svd_rank": TRANSFER_RANK, "svd_n_iter": 3, "svd_seed": RNG_SEED, "ridge_alpha": TRANSFER_ALPHA,
          "scale_floor": TRANSFER_SCALE_FLOOR, "denoise_weight": TRANSFER_DENOISE_WEIGHT}


def transfer_masked_ridge(features, target, alpha, tolerance=1e-3, max_iter=80):
    """Approximate the masked ridge objective by self-consistent label imputation."""
    observed = np.isfinite(target)
    if not observed.any(axis=0).all():
        raise ValueError('A scored gene has no observed training response.')
    filled = np.where(observed, target, 0).copy()
    missing_rows = np.unique(np.nonzero(~observed)[0])
    model = Ridge(alpha=alpha)
    for _ in range(max_iter):
        model.fit(features, filled)
        if not len(missing_rows):
            return model
        estimate = model.predict(features[missing_rows])
        missing = ~observed[missing_rows]
        old = filled[missing_rows]
        change = np.max(np.abs(estimate[missing] - old[missing]))
        filled[missing_rows] = np.where(missing, estimate, old)
        if change < tolerance:
            model.fit(features, filled)
            return model
    raise RuntimeError(f'Missing-label imputation failed to converge; max change {change:.6g}')


class GeneTransferModel:
    """Learn scored-gene corrections from same-knockdown donor profiles."""

    # hyperparameters as attributes (step 3c); the defaults are the notebook's constants, so the port is unchanged
    rank = TRANSFER_RANK
    alpha = TRANSFER_ALPHA
    scale_floor = TRANSFER_SCALE_FLOOR
    denoise = TRANSFER_DENOISE_WEIGHT

    def set_pool(self, pool):
        """The notebook's globals, restricted to the pool."""
        R_raw = pool.R
        self.meta_line = pool.meta["line"].to_numpy()
        self.meta_gene = pool.meta["target_gene"].to_numpy()
        self.R = np.nan_to_num(R_raw, nan=0.0)
        self.TRUE_SCORED = R_raw[:, pool.scored_idx]
        self.SCORED_IDX = pool.scored_idx
        self.scored_genes = pool.scored_genes
        self.n_meta = len(pool)

    def donor_rows(self, entries):
        donors = np.full((len(entries), len(ALL_LINES)), -1, dtype=int)
        for i, (target_line, gene) in enumerate(entries):
            for j, line in enumerate(ALL_LINES):
                if line != target_line:
                    donors[i, j] = self.lookup.get((line, gene), -1)
        return donors

    def donor_features(self, donors):
        available = donors >= 0
        counts = available.sum(axis=1)
        if np.any(counts == 0):
            raise ValueError('A requested entry has no donor in the supplied pool.')
        base = np.zeros((len(donors), len(self.scored_genes)), dtype=np.float32)
        latent = np.zeros((len(donors), len(ALL_LINES), self.rank), dtype=np.float32)
        for j in range(len(ALL_LINES)):
            present = available[:, j]
            base[present] += self.R[donors[present, j]][:, self.SCORED_IDX]
            latent[present, j] = self.latent[donors[present, j]]
        base /= counts[:, None]
        scale = np.sqrt(np.mean(base ** 2, axis=1) + self.scale_floor ** 2)
        x = np.concatenate([latent.reshape(len(donors), -1) / scale[:, None],
                            available.astype(np.float32)], axis=1)
        projected = (latent.sum(axis=1) / counts[:, None]) @ self.svd.components_[:, self.SCORED_IDX]
        return x, base, scale, projected

    def fit(self, pool):
        self.set_pool(pool)
        pool_rows = np.arange(len(pool))
        pool_rows = np.asarray(pool_rows, dtype=int)
        self.lookup = {}
        for i in pool_rows:
            key = (self.meta_line[i], self.meta_gene[i])
            if key in self.lookup:
                raise ValueError(f'Duplicate experiment in donor pool: {key}')
            self.lookup[key] = i
        if len(pool_rows) <= self.rank:
            raise ValueError('The training pool is too small for the selected SVD rank.')
        with threadpool_limits(limits=4):
            self.svd = TruncatedSVD(self.rank, random_state=RNG_SEED, n_iter=3).fit(self.R[pool_rows])
            self.latent = np.zeros((self.n_meta, self.rank), dtype=np.float32)
            self.latent[pool_rows] = self.svd.transform(self.R[pool_rows])
            queries = np.array([i for i in pool_rows if self.meta_line[i] in SCORED_LINES_SET])
            entries = [(self.meta_line[i], self.meta_gene[i]) for i in queries]
            donors = self.donor_rows(entries)
            keep = (donors >= 0).any(axis=1)
            self.excluded_without_donors = int((~keep).sum())
            queries, donors = queries[keep], donors[keep]
            x, base, scale, _ = self.donor_features(donors)
            residual = (self.TRUE_SCORED[queries] - base) / scale[:, None]
            self.models = {}
            for line in SCORED_LINES:
                mask = self.meta_line[queries] == line
                if not mask.any():
                    raise ValueError(f'No training queries for {line}.')
                self.models[line] = transfer_masked_ridge(x[mask], residual[mask], self.alpha)
        return self

    def predict_entries(self, entries):
        entries = list(entries)
        with threadpool_limits(limits=4):
            x, base, scale, projected = self.donor_features(self.donor_rows(entries))
            prediction = base.copy()
            query_lines = np.array([line for line, _ in entries])
            for line in SCORED_LINES:
                mask = query_lines == line
                if mask.any():
                    prediction[mask] += self.models[line].predict(x[mask]) * scale[mask, None]
            if not np.isin(query_lines, SCORED_LINES).all():
                raise ValueError('Prediction requested for a line without a trained model.')
            prediction += self.denoise * (projected - base)
        if not np.isfinite(prediction).all():
            raise ValueError('Transfer model produced non-finite predictions.')
        return prediction

    def predict(self, queries):
        return self.predict_entries(list(zip(queries["line"], queries["target_gene"])))


def port_check(name, notebook_val, submission_csv, notebook_excluded=30):
    """Check that a port reproduces its notebook: val score, submitted test predictions, no-donor count."""
    def check(scores, model):
        test = np.load(cv.PREDS_DIR / name / "test.npy")
        agreement = cv.compare_to_csv(test, cv.ROOT / "submissions" / submission_csv)
        val_ok = abs(scores["val"] - notebook_val) <= 5e-4
        test_ok = agreement["mean_row_pearson"] >= 0.9999
        excluded_ok = model.excluded_without_donors == notebook_excluded
        print(f"port check: val {scores['val']:.4f} vs notebook {notebook_val:.4f} [{'OK' if val_ok else 'MISMATCH'}]\n"
              f"  test vs submissions/{submission_csv}: mean row Pearson {agreement['mean_row_pearson']:.7f}, "
              f"min {agreement['min_row_pearson']:.7f}, max |diff| {agreement['max_abs_diff']:.1e} "
              f"[{'OK' if test_ok else 'MISMATCH'}]\n"
              f"  no-donor training entries in the full fit: {model.excluded_without_donors} vs notebook "
              f"{notebook_excluded} [{'OK' if excluded_ok else 'MISMATCH'}]")
        ok = val_ok and test_ok and excluded_ok
        return (f"port check {'passed' if ok else 'FAILED'}: val {scores['val']:.4f} vs notebook {notebook_val:.4f}, "
                f"test vs {submission_csv} row r {agreement['mean_row_pearson']:.6f} "
                f"(max|diff| {agreement['max_abs_diff']:.1e}), no-donor {model.excluded_without_donors}")
    return check


if __name__ == "__main__":
    cv.run_model(NAME, GeneTransferModel, CONFIG, public=0.60227,
                 notes="submission 1 reimplemented, unchanged behaviour; hyperparameters inherited "
                       "(tuned on the old random-entry folds and val)",
                 compare_with="donor_mean", check=port_check(NAME, 0.5854, "submission_1.csv"))
