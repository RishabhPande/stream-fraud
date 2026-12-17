"""Replay a simulated stream with a drift injected at a known point.

Runs the features + scorer once and feeds every score to a PSI monitor, a
KS monitor and a Page-Hinkley monitor, recording when each one first alarms.
Pure stdlib; the figure in examples/drift_replay.py is drawn from this output.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from stream_fraud.ks import KSMonitor
from stream_fraud.drift import DriftMonitor
from stream_fraud.page_hinkley import PageHinkleyMonitor
from stream_fraud.features import VelocityFeatures
from stream_fraud.scorer import RiskScorer
from stream_fraud.stream import TransactionStream


@dataclass
class ReplayResult:
    n: int
    drift_at: int | None
    scores: list[float] = field(default_factory=list)
    psi: list[float] = field(default_factory=list)       # 0.0 until the current window fills
    ks: list[float] = field(default_factory=list)        # 0.0 until the current window fills
    ph: list[float] = field(default_factory=list)        # Page-Hinkley margin, streaming from txn 1
    psi_alarm_at: int | None = None
    ks_alarm_at: int | None = None
    ph_alarm_at: int | None = None


def replay(
    n: int = 3000,
    drift_at: int | None = 1200,
    seed: int = 42,
    fraud_rate: float = 0.02,
    window: int = 400,
    psi_threshold: float = 0.25,
    ks_alpha: float = 0.001,
    ph_delta: float = 0.02,
    ph_threshold: float = 20.0,
) -> ReplayResult:
    """Score `n` transactions, injecting drift at index `drift_at` (None = no drift)."""
    stream = TransactionStream(n=n, fraud_rate=fraud_rate, seed=seed)
    feats, scorer = VelocityFeatures(), RiskScorer()
    psi_mon = DriftMonitor(reference_window=window, current_window=window, psi_threshold=psi_threshold)
    ks_mon = KSMonitor(reference_window=window, current_window=window, alpha=ks_alpha)
    ph_mon = PageHinkleyMonitor(delta=ph_delta, threshold=ph_threshold)
    out = ReplayResult(n=n, drift_at=drift_at)
    for i, txn in enumerate(stream):
        if drift_at is not None and i == drift_at:
            stream.inject_drift()
        s = scorer.score(txn, feats.update(txn)).score
        psi_mon.update(s)
        ks_mon.update(s)
        ph_mon.update(s)
        p, c, h = psi_mon.check(), ks_mon.check(), ph_mon.check()
        out.scores.append(s)
        out.psi.append(p.psi)
        out.ks.append(c.statistic)
        out.ph.append(h.statistic)
        if out.psi_alarm_at is None and p.drifted:
            out.psi_alarm_at = i
        if out.ks_alarm_at is None and c.drifted:
            out.ks_alarm_at = i
        if out.ph_alarm_at is None and h.drifted:
            out.ph_alarm_at = i
    return out


def compare(seeds=range(1, 21), **kw) -> dict:
    """Run `replay` with and without drift over several seeds.

    Only the FIRST alarm per run is recorded. For each detector (PSI, KS,
    Page-Hinkley) and seed: delay (txns from drift to first alarm, None if
    that alarm came before the drift or never came), early (first alarm
    before the drift point), never (no alarm at all) and
    false_alarm_no_drift (any alarm on the matching no-drift stream).
    With drift_at=None, replay each seed once and report only stationary
    outcomes: delay is None and early is False.
    Seeds 1..20 by default, all reported, none dropped.
    """
    drift_at = kw.pop("drift_at", 1200)
    rows = []
    for seed in seeds:
        d = replay(seed=seed, drift_at=drift_at, **kw)
        q = d if drift_at is None else replay(seed=seed, drift_at=None, **kw)
        row = {"seed": seed}
        for name in ("psi", "ks", "ph"):
            at = getattr(d, f"{name}_alarm_at")
            early = drift_at is not None and at is not None and at < drift_at
            row[name] = {
                "delay": None if drift_at is None or at is None or early else at - drift_at,
                "early": early,
                "never": at is None,
                "false_alarm_no_drift": getattr(q, f"{name}_alarm_at") is not None,
            }
        rows.append(row)
    return {"rows": rows, "drift_at": drift_at}
