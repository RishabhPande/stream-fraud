"""Online learning scorer: logistic regression trained one label at a time.

The rules scorer is frozen at deploy time. A real streaming system gets a
second chance: labels arrive late (chargebacks, analyst verdicts) and the
model can retrain incrementally on each one. OnlineLogisticScorer does
exactly that, in the same delayed-label spirit as CostAwareThreshold:

- score(txn, feats) -> ScoreResult, same shape as RiskScorer.score, so the
  two are drop-in comparable. The score is a probability, so the natural
  flag threshold is 0.5, not the rules scorer's 0.6.
- learn(txn, feats, is_fraud) -> one SGD step on the labeled example,
  using the features as they were when the txn was scored.

Features are standardized with per-feature running (Welford) mean and
variance maintained over labeled examples, so plain SGD stays stable
without a batch pass. Reasons list the learned features pushing the score
up, largest contribution first. Coarser than the rules' reasons, but the
weights themselves are inspectable, which is the usual trade.

Cold start is honest: before the first label arrives the model knows
nothing and scores everything 0.0. Expect a warm-up period where the
rules baseline beats it; the point of the example is what happens after.
"""

from __future__ import annotations

import math

from stream_fraud.features import FeatureVector
from stream_fraud.scorer import ScoreResult
from stream_fraud.stream import Transaction


def _features(txn: Transaction, feats: FeatureVector) -> list[float]:
    """Fixed-order numeric vector from a txn and its velocity features."""
    since = feats.time_since_last_txn
    # A refund or reversal is a negative amount, which log1p cannot take
    # below -1. It adds no spend, so the log features read it as zero.
    return [
        math.log1p(max(txn.amount, 0.0)),             # amount (log)
        float(feats.count_5m),                        # 5m velocity
        float(feats.count_1h),                        # 1h velocity
        math.log1p(max(feats.amount_1h, 0.0)),        # 1h spend (log)
        math.log1p(max(feats.amount_24h, 0.0)),       # 24h spend (log)
        float(feats.distinct_merchants_1h),           # merchant spread 1h
        math.log1p(since) if since >= 0 else 0.0,     # gap since last txn
        1.0 if since < 0 else 0.0,                    # first txn for card
        1.0 if 0 <= since < 60 else 0.0,              # rapid repeat (<60s)
        1.0 if txn.mcc == "6012" else 0.0,            # cross-border MCC
    ]


FEATURE_REASONS = [
    "large amount",
    "high 5m velocity",
    "high 1h velocity",
    "high 1h spend",
    "high 24h spend",
    "many merchants in 1h",
    "long gap since last txn",
    "first txn for card",
    "rapid repeat",
    "cross-border MCC",
]

N_FEATURES = len(FEATURE_REASONS)


class OnlineLogisticScorer:
    """Incremental logistic regression over velocity features."""

    def __init__(
        self,
        threshold: float = 0.5,
        lr: float = 0.1,
        fraud_weight: float = 1.0,
        l2: float = 0.0,
    ):
        self.threshold = threshold
        self.lr = lr
        self.fraud_weight = fraud_weight  # gradient weight for fraud examples
        self.l2 = l2                       # L2 pull toward 0 per step
        self._w = [0.0] * N_FEATURES
        self._b = 0.0
        # running standardization stats over labeled examples (Welford)
        self._mean = [0.0] * N_FEATURES
        self._m2 = [0.0] * N_FEATURES
        self.n_learned = 0
        self.n_fraud = 0

    def _standardize(self, x: list[float]) -> list[float]:
        if self.n_learned == 0:
            return list(x)
        out = []
        for i, v in enumerate(x):
            var = self._m2[i] / (self.n_learned - 1) if self.n_learned > 1 else 0.0
            std = math.sqrt(var) if var > 0 else 1.0
            out.append((v - self._mean[i]) / std)
        return out

    def _update_stats(self, x: list[float]) -> None:
        n = self.n_learned + 1
        for i, v in enumerate(x):
            delta = v - self._mean[i]
            self._mean[i] += delta / n
            self._m2[i] += delta * (v - self._mean[i])

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)

    def score(self, txn: Transaction, feats: FeatureVector) -> ScoreResult:
        if self.n_learned == 0:
            return ScoreResult(
                score=0.0,
                reasons=["cold start: no labels yet"],
                flagged=False,
            )
        xs = self._standardize(_features(txn, feats))
        z = self._b + sum(w * v for w, v in zip(self._w, xs))
        p = self._sigmoid(z)
        contrib = sorted(
            ((w * v, name) for w, v, name in zip(self._w, xs, FEATURE_REASONS)),
            reverse=True,
        )
        reasons = [name for c, name in contrib if c > 0.1][:3]
        if not reasons:
            reasons = ["no strong learned signals"]
        return ScoreResult(
            score=round(p, 3),
            reasons=reasons,
            flagged=p >= self.threshold,
        )

    def learn(self, txn: Transaction, feats: FeatureVector, is_fraud: bool) -> None:
        """One SGD step on a labeled example (features as scored)."""
        x = _features(txn, feats)
        self._update_stats(x)
        # Welford's mean and M2 now include this example; standardize
        # with the same sample count before computing the gradient.
        self.n_learned += 1
        xs = self._standardize(x)
        z = self._b + sum(w * v for w, v in zip(self._w, xs))
        err = self._sigmoid(z) - (1.0 if is_fraud else 0.0)
        step = self.lr * err * (self.fraud_weight if is_fraud else 1.0)
        for i in range(N_FEATURES):
            self._w[i] -= step * xs[i] + self.lr * self.l2 * self._w[i]
        self._b -= step
        if is_fraud:
            self.n_fraud += 1

    def weights(self) -> dict[str, float]:
        """Current weights by feature name, for inspection."""
        return {name: round(w, 4) for name, w in zip(FEATURE_REASONS, self._w)}
