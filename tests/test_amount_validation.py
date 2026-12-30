"""One bad amount must not disable a card's spending baseline."""
from datetime import datetime, timedelta, timezone

import pytest

from stream_fraud.features import VelocityFeatures
from stream_fraud.scorer import RiskScorer
from stream_fraud.stream import Transaction

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _txn(day, amount):
    return Transaction(tx_id=f"t{day}", card_id="c1", amount=amount,
                       merchant="m", mcc="5411", ts=START + timedelta(days=2 * day))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_bad_amount_is_rejected_and_the_baseline_survives(bad):
    features, scorer = VelocityFeatures(), RiskScorer()
    for day in range(8):
        txn = _txn(day, 20.0)
        scorer.score(txn, features.update(txn))
    with pytest.raises(ValueError, match="finite"):
        features.update(_txn(8, bad))
    spike = _txn(9, 500.0)
    result = scorer.score(spike, features.update(spike))
    assert any(r.startswith("amount anomaly") for r in result.reasons)
