"""Novelty guard: flag questions unlike anything the router trained on, and send them to GPT-4.

For each question, find its k closest TRAIN questions (by embedding) and take the average
distance. The "unfamiliar" cutoff is set from train questions only, so that `flag_share`
of them (5% by default) would be flagged.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors


class NoveltyGuard:
    def __init__(self, k=10, flag_share=0.05):
        self.k, self.flag_share = k, flag_share

    def fit(self, train_embeddings):
        x = np.asarray(train_embeddings, dtype=float)
        self._nn = NearestNeighbors(n_neighbors=self.k + 1, metric="cosine").fit(x)
        dist, _ = self._nn.kneighbors(x)
        self.own_score_ = dist[:, 1:].mean(axis=1)  # column 0 is the question itself (distance 0)
        self.cutoff_ = self.cutoff_for(self.flag_share)
        return self

    def cutoff_for(self, flag_share):
        """The cutoff that would flag `flag_share` of the TRAIN questions."""
        return float(np.quantile(self.own_score_, 1.0 - flag_share))

    def score(self, embeddings):
        """Average distance to the k closest train questions. Bigger = less familiar."""
        dist, _ = self._nn.kneighbors(np.asarray(embeddings, dtype=float), n_neighbors=self.k)
        return dist.mean(axis=1)

    def flag(self, embeddings, flag_share=None):
        cutoff = self.cutoff_ if flag_share is None else self.cutoff_for(flag_share)
        return self.score(embeddings) > cutoff


def send_flagged_to_frontier(probs, flagged):
    """Set the predicted failure chance to 1.0 for flagged questions.

    No cutoff is >= 1.0, so `route` falls through to the frontier for them. Nothing else changes.
    """
    return {target: np.where(flagged, 1.0, p) for target, p in probs.items()}
