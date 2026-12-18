"""Tests for OnlineLogisticScorer."""

from datetime import datetime, timedelta, timezone

from stream_fraud.features import FeatureVector, VelocityFeatures
from stream_fraud.online import OnlineLogisticScorer
from stream_fraud.scorer import RiskScorer
from stream_fraud.stream import Transaction, TransactionStream

BASE = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def _txn(amount=20.0, merchant="Target", mcc="5411", minute=0):
    return Transaction(
        tx_id="t", card_id="c1", amount=amount, merchant=merchant, mcc=mcc,
        ts=BASE + timedelta(minutes=minute),
    )


def _feats(count_5m=1, count_1h=1, amount_1h=20.0, amount_24h=20.0,
           merchants=1, since=600.0):
    return FeatureVector(
        count_5m=count_5m, count_1h=count_1h, amount_1h=amount_1h,
        amount_24h=amount_24h, distinct_merchants_1h=merchants,
        time_since_last_txn=since,
    )


def _burst_pair():
    """A card-testing style txn (fraud) and an ordinary txn (legit)."""
    fraud = (_txn(amount=5.0, merchant="TestMerchant", minute=1),
             _feats(count_5m=6, count_1h=6, amount_1h=30.0, amount_24h=30.0,
                    merchants=1, since=5.0))
    legit = (_txn(amount=25.0, minute=2),
             _feats(count_5m=1, count_1h=2, amount_1h=45.0, amount_24h=200.0,
                    merchants=2, since=3600.0))
    return fraud, legit


def test_cold_start_scores_zero():
    s = OnlineLogisticScorer()
    res = s.score(*_burst_pair()[0])
    assert res.score == 0.0
    assert not res.flagged
    assert "cold start" in res.reasons[0]


def test_learns_separable_pattern():
    s = OnlineLogisticScorer()
    (ftxn, ffeats), (ltxn, lfeats) = _burst_pair()
    for _ in range(60):
        s.learn(ftxn, ffeats, True)
        s.learn(ltxn, lfeats, False)
    fraud_res = s.score(ftxn, ffeats)
    legit_res = s.score(ltxn, lfeats)
    assert fraud_res.score > 0.5 and fraud_res.flagged
    assert legit_res.score < 0.5 and not legit_res.flagged
    assert s.n_learned == 120 and s.n_fraud == 60


def test_scores_stay_in_unit_interval():
    s = OnlineLogisticScorer()
    (ftxn, ffeats), (ltxn, lfeats) = _burst_pair()
    for _ in range(200):  # heavy one-sided training must not blow up sigmoid
        s.learn(ftxn, ffeats, True)
    for txn, feats in ((ftxn, ffeats), (ltxn, lfeats)):
        assert 0.0 <= s.score(txn, feats).score <= 1.0


def test_deterministic_no_rng():
    (ftxn, ffeats), (ltxn, lfeats) = _burst_pair()
    scorers = [OnlineLogisticScorer(), OnlineLogisticScorer()]
    for s in scorers:
        for _ in range(10):
            s.learn(ftxn, ffeats, True)
            s.learn(ltxn, lfeats, False)
    assert scorers[0].weights() == scorers[1].weights()
    assert scorers[0].score(ftxn, ffeats) == scorers[1].score(ftxn, ffeats)


def test_reasons_name_learned_signals():
    s = OnlineLogisticScorer()
    (ftxn, ffeats), (ltxn, lfeats) = _burst_pair()
    for _ in range(60):
        s.learn(ftxn, ffeats, True)
        s.learn(ltxn, lfeats, False)
    res = s.score(ftxn, ffeats)
    assert res.reasons
    assert "velocity" in " ".join(res.reasons) or "rapid repeat" in res.reasons


def test_fraud_weight_amplifies_fraud_gradient():
    (ftxn, ffeats), _ = _burst_pair()
    plain, weighted = OnlineLogisticScorer(), OnlineLogisticScorer(fraud_weight=5.0)
    plain.learn(ftxn, ffeats, True)
    weighted.learn(ftxn, ffeats, True)
    assert weighted.score(ftxn, ffeats).score > plain.score(ftxn, ffeats).score


def test_online_beats_rules_on_bursts_after_warmup():
    """On the real stream with 200-txn delayed labels, the learner should
    catch far more card-testing fraud than the frozen rules baseline,
    which rarely reaches its 0.6 threshold on bursts alone."""
    from collections import deque

    stream = TransactionStream(n=3000, fraud_rate=0.02, seed=42)
    vf = VelocityFeatures()
    rules, online = RiskScorer(), OnlineLogisticScorer()
    pending = deque()
    caught = {"rules": 0, "online": 0}
    frauds = 0
    for txn in stream:
        f = vf.update(txn)
        if txn.is_fraud:
            frauds += 1
            if rules.score(txn, f).flagged:
                caught["rules"] += 1
            if online.score(txn, f).flagged:
                caught["online"] += 1
        pending.append((txn, f))
        if len(pending) > 200:
            t0, f0 = pending.popleft()
            online.learn(t0, f0, t0.is_fraud)
    assert frauds > 200
    assert caught["online"] > 3 * caught["rules"]
    assert caught["online"] / frauds > 0.5


def test_first_label_centers_features_before_weight_update():
    s = OnlineLogisticScorer()
    fraud, _ = _burst_pair()
    s.learn(*fraud, is_fraud=True)
    assert s.n_learned == 1
    assert all(weight == 0.0 for weight in s.weights().values())
    assert s.score(*fraud).score == 0.512


def test_second_label_uses_two_sample_variance_for_gradient():
    import math

    s = OnlineLogisticScorer()
    txn = _txn()
    s.learn(txn, _feats(count_5m=1), is_fraud=True)
    s.learn(txn, _feats(count_5m=5), is_fraud=False)

    # Mean = 3 and sample variance = 8, so the second feature is
    # (5 - 3) / sqrt(8). The first label updated only the bias (+0.05).
    expected = -0.1 / (1 + math.exp(-0.05)) / math.sqrt(2)
    weights = s.weights()
    assert weights.pop("high 5m velocity") == round(expected, 4)
    assert all(weight == 0.0 for weight in weights.values())
    assert (s.n_learned, s.n_fraud) == (2, 1)
