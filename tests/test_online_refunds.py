"""A refund must not crash the online scorer."""
from datetime import datetime, timedelta, timezone

from stream_fraud.features import VelocityFeatures
from stream_fraud.online import OnlineLogisticScorer
from stream_fraud.stream import Transaction

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _txn(minute, amount):
    return Transaction(tx_id=f"t{minute}", card_id="c1", amount=amount,
                       merchant="m", mcc="5411", ts=START + timedelta(minutes=minute))


def test_refund_larger_than_recent_spend_is_scored_and_learned():
    features, scorer = VelocityFeatures(), OnlineLogisticScorer()
    first = _txn(0, 20.0)
    scorer.learn(first, features.update(first), False)
    refund = _txn(1, -30.0)
    feats = features.update(refund)
    assert feats.amount_24h == -10.0
    assert 0.0 <= scorer.score(refund, feats).score <= 1.0
    scorer.learn(refund, feats, False)
