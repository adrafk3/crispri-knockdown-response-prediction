"""Donor mean: the sample-submission rule.

For a query (line L, gene g), the mean response of g in every other line of the pool, extra lines included,
ignoring missing values. It is the calibration point of the CV (public 0.43826) and a check of the data
path: fitted on all of train it must reproduce data/sample_submission.csv.

    python -m src.models.donor_mean
"""

import numpy as np

from src import cv

NAME = "donor_mean"
CONFIG = {"donors": "all other lines in the pool (scored + extra)", "weights": "uniform", "nan": "ignored"}


class DonorMean:
    def fit(self, pool):
        self.Y = pool.Y
        self.lines = pool.meta["line"].to_numpy()
        self.rows_of_gene = pool.meta.groupby("target_gene").indices
        return self

    def predict(self, queries):
        out = np.zeros((len(queries), self.Y.shape[1]), dtype=np.float32)
        for i, (line, gene) in enumerate(zip(queries["line"], queries["target_gene"])):
            rows = [j for j in self.rows_of_gene.get(gene, []) if self.lines[j] != line]
            if not rows:
                raise ValueError(f"no donor for {line} {gene}")
            block = self.Y[rows]
            counts = (~np.isnan(block)).sum(axis=0)
            mean = np.nansum(block, axis=0) / np.maximum(counts, 1)
            out[i] = np.where(counts > 0, mean, 0.0)  # only the knocked-down gene's own column, never scored
        return out


def check_sample_submission(scores, model):
    test = np.load(cv.PREDS_DIR / NAME / "test.npy")
    agreement = cv.compare_to_csv(test, cv.DATA_DIR / "sample_submission.csv")
    print(f"vs sample_submission.csv: mean row Pearson {agreement['mean_row_pearson']:.7f}, "
          f"min {agreement['min_row_pearson']:.7f}, max |diff| {agreement['max_abs_diff']:.1e}")
    ok = agreement["mean_row_pearson"] > 0.99999 and abs(scores["val"] - 0.4290) < 5e-4
    if not ok:
        print("WARNING: donor mean does not reproduce the sample submission / notebook val 0.4290")
    return (f"check: test vs sample_submission.csv row r {agreement['mean_row_pearson']:.6f}, "
            f"max|diff| {agreement['max_abs_diff']:.1e}; val vs notebook 0.4290" + ("" if ok else " [MISMATCH]"))


if __name__ == "__main__":
    cv.run_model(NAME, DonorMean, CONFIG, public=0.43826,
                 notes="sample-submission rule (calibration point)", check=check_sample_submission)
