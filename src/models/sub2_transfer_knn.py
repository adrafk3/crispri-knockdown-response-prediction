"""Submission 2: submission 1 plus an in-line KNN term, reimplemented as a pipeline component.

Submission 1's transfer model + a k-nearest-neighbour term inside the target cell line (public 0.62539).
The transfer part is imported from sub1_transfer rather than duplicated. Same structural edits as in
sub1_transfer: the original globals became attributes set from the pool, fit() takes the pool Dataset
(its rows are the original pool_rows, same order), and predict_entries is the original predict(entries).

    python -m src.models.sub2_transfer_knn
"""

import numpy as np

from src import cv
from src.models.sub1_transfer import (
    ALL_LINES, SCORED_LINES, SCORED_LINES_SET, TRANSFER_RANK, CONFIG as TRANSFER_CONFIG, GeneTransferModel,
    port_check,
)

NAME = "sub2_transfer_knn"

KNN_K = 30
KNN_TEMP = 0.05
KNN_WEIGHT = 0.5

CONFIG = {**TRANSFER_CONFIG, "knn_k": KNN_K, "knn_temp": KNN_TEMP, "knn_weight": KNN_WEIGHT}


class TransferKNNModel(GeneTransferModel):
    """Gene transfer model plus a nearest-neighbour term inside the target line."""

    knn_k = KNN_K          # step 3c: attributes, defaults = the notebook's constants
    knn_temp = KNN_TEMP
    knn_weight = KNN_WEIGHT

    def avg_latent(self, donors):
        available = donors >= 0
        counts = available.sum(axis=1)
        latent = np.zeros((len(donors), self.rank), dtype=np.float32)
        for j in range(len(ALL_LINES)):
            present = available[:, j]
            latent[present] += self.latent[donors[present, j]]
        latent /= counts[:, None]
        return latent / (np.linalg.norm(latent, axis=1, keepdims=True) + 1e-9)

    def fit(self, pool):
        super().fit(pool)
        pool_rows = np.arange(len(pool))
        pool_rows = np.asarray(pool_rows, dtype=int)
        refs = np.array([i for i in pool_rows if self.meta_line[i] in SCORED_LINES_SET])
        donors = self.donor_rows([(self.meta_line[i], self.meta_gene[i]) for i in refs])
        keep = (donors >= 0).any(axis=1)
        self.ref_rows, donors = refs[keep], donors[keep]
        self.ref_latent = self.avg_latent(donors)
        self.ref_response = np.nan_to_num(self.TRUE_SCORED[self.ref_rows])
        return self

    def knn_predict(self, entries):
        query_latent = self.avg_latent(self.donor_rows(entries))
        query_lines = np.array([line for line, _ in entries])
        query_genes = np.array([gene for _, gene in entries])
        out = np.zeros((len(entries), len(self.scored_genes)), dtype=np.float32)
        for line in SCORED_LINES:
            q = np.where(query_lines == line)[0]
            if not len(q):
                continue
            r = self.meta_line[self.ref_rows] == line
            sim = query_latent[q] @ self.ref_latent[r].T
            sim[query_genes[q][:, None] == self.meta_gene[self.ref_rows[r]][None, :]] = -np.inf
            top = np.argpartition(-sim, self.knn_k, axis=1)[:, :self.knn_k]
            s = np.take_along_axis(sim, top, axis=1)
            w = np.exp((s - s.max(axis=1, keepdims=True)) / self.knn_temp)
            w /= w.sum(axis=1, keepdims=True)
            out[q] = np.einsum('nk,nkg->ng', w, self.ref_response[r][top])
        return out

    def predict_entries(self, entries):
        entries = list(entries)
        prediction = super().predict_entries(entries) + self.knn_weight * self.knn_predict(entries)
        if not np.isfinite(prediction).all():
            raise ValueError('KNN model produced non-finite predictions.')
        return prediction


if __name__ == "__main__":
    cv.run_model(NAME, TransferKNNModel, CONFIG, public=0.62539,
                 notes="submission 2 reimplemented, unchanged behaviour; hyperparameters inherited "
                       "(tuned on the old random-entry folds and val)",
                 compare_with="sub1_transfer", check=port_check(NAME, 0.6107, "submission_2.csv"))
