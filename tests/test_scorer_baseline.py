from datetime import datetime, timedelta, timezone

from stream_fraud.features import VelocityFeatures
from stream_fraud.scorer import RiskScorer
from stream_fraud.stream import Transaction


def score_history(amounts):
    """Score one card's purchases, a day apart so only the baseline matters."""
    features, scorer = VelocityFeatures(), RiskScorer()
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    results = []
    for day, amount in enumerate(amounts):
        txn = Transaction(f"tx_{day}", "card_1", amount, "Netflix", "4899",
                          start + timedelta(days=2 * day))
        results.append(scorer.score(txn, features.update(txn)))
    return results


def test_jump_from_a_flat_baseline_is_reported():
    result = score_history([9.99] * 6 + [3000.0])[-1]

    assert result.score == 0.5
    assert result.reasons[0].startswith("amount anomaly")


def test_a_few_cents_on_a_near_flat_baseline_is_not_an_anomaly():
    result = score_history([9.99] * 6 + [10.00, 10.20])[-1]

    assert result.score == 0.0
    assert result.reasons == ["no risk signals"]


def test_repeating_the_usual_amount_stays_quiet():
    assert all(r.score == 0.0 for r in score_history([9.99] * 12))
