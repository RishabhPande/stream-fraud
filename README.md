# stream-fraud

A pedagogical demo of a **real-time transaction scoring pipeline**: a
simulated card-transaction stream, sliding-window velocity features, an
interpretable risk scorer, and drift detection for when fraud patterns shift.

This is a teaching skeleton, not production infrastructure. Every piece is
pure Python stdlib — no Kafka, no Flink, no dependencies — so you can read
the whole thing in an afternoon and see how the parts fit together.

## The pipeline

```
TransactionStream → VelocityFeatures → RiskScorer → DriftMonitor
   (simulated)       (per-card sliding     (rules + z-score,   (PSI on score
                      windows: 5m/1h/24h)   0-1 + reasons)      distribution)
```

1. **Stream** (`stream_fraud/stream.py`) — generates legit traffic plus two
   fraud patterns: card-testing bursts (5–8 rapid small txns) and large
   cross-border txns. `inject_drift()` switches the fraud pattern mid-stream,
   simulating a ring changing tactics.
2. **Features** (`stream_fraud/features.py`) — per-card sliding windows kept
   in bounded deques: `count_5m`, `count_1h`, `amount_1h`, `amount_24h`,
   `distinct_merchants_1h`, `time_since_last_txn`. Memory stays flat no
   matter how long the stream runs.
3. **Scorer** (`stream_fraud/scorer.py`) — rules (velocity burst, amount
   anomaly via per-card Welford z-score, large cross-border txn,
   single-merchant hammering) producing a 0–1 score with human-readable
   reasons. A skeleton for a real streaming scoring service.
4. **Drift** (`stream_fraud/drift.py`) — tracks PSI (population stability
   index) of the score distribution between a frozen reference window and a
   rolling current window. PSI ≥ 0.25 → drifted.

### Velocity event-time order

`VelocityFeatures.update()` includes the current transaction and expects
nondecreasing timestamps **per card**. Equal timestamps are allowed, and two
cards may arrive in different time order. A late transaction raises `ValueError`
before changing the card's history. Without this check, a late event could count
future transactions in its windows and move the previous-transaction clock
backward. The 5-minute, 1-hour and 24-hour lower bounds remain inclusive.

This is a rejection policy, not event-time buffering or a watermark engine.
Reorder late data upstream if it needs to be scored.

## Quickstart

```bash
python -m venv .venv && .venv/bin/pip install pytest
.venv/bin/python -m pytest tests/ -q
PYTHONPATH=. .venv/bin/python examples/quickstart.py
```

Expected output: ~2,000 txns scored in well under a second (~10µs/txn),
fraud detection around 50%+ at ~0% false positives with the rules baseline,
and the drift monitor firing a few hundred txns after the pattern switch.

## Drift replay: PSI vs KS vs Page-Hinkley

`stream_fraud/ks.py` adds `KSMonitor`, a two-sample Kolmogorov-Smirnov test on the score
distribution with the same `update()` / `check()` interface as `DriftMonitor`. It is an
experimental option for comparison, not a replacement for PSI. Its `alpha` is the level of a
single test; the monitor repeats the test on overlapping windows of bursty scores, so `alpha` is
not the monitor's false-alarm rate. Measure that on no-drift replays.

`stream_fraud/page_hinkley.py` adds `PageHinkleyMonitor`, a streaming change-point
detector: no reference window, just an O(1)-memory cumulative sum over the scores
that alarms once the running mean has moved by more than `delta` for long enough.
Same `update()` / `check()` interface. Its `delta` and `threshold` are sensitivity
knobs with no probabilistic meaning (same caveat as KS), and an alarm resets the
accumulator, so the detector re-calibrates on the post-drift stream instead of
latching. Experimental option, not a replacement for PSI.

`stream_fraud/replay.py` replays a stream with drift injected at a known transaction and records
when each detector first alarms. `examples/drift_replay.py` draws the figure below
(needs `matplotlib`; the library stays stdlib):

![Drift replay: rolling score, PSI, KS statistic, Page-Hinkley margin, and delays across 20 seeds](docs/drift_replay_ph.png)

```bash
pip install matplotlib && PYTHONPATH=. python examples/drift_replay.py
```

All data is synthetic. Seeds 1-20, drift at txn 1200, reference and window 400; Page-Hinkley
delta 0.02, threshold 20 (picked by sweeping on these same 20 seeds, so read its win as a hint,
not a theorem). On this setup, over those 20 seeds, PSI's first alarm came 121-362 txns after the
drift in 18 runs. KS alarmed after the drift in 11 runs (189-1499 txns) and never alarmed in 8.
Page-Hinkley alarmed after the drift in all 20 runs (64-595 txns). On the matching no-drift
replays, PSI/KS/Page-Hinkley alarmed in 4/20, 6/20 and 0/20 seeds. A first alarm before the drift
point counts as an early alarm (PSI 2/20, KS 1/20, Page-Hinkley 0/20), not a detection. Every seed
is in the figure. Small windows and a bursty score stream make the windowed detectors noisy; this
is a teaching comparison, not a tuned benchmark.

## Interactive drift demo

`docs/drift-demo/` builds a self-contained "Catch the drift" page: watch the scored stream play
out, guess where the fraud pattern changed, then reveal when PSI, KS and Page-Hinkley actually
alarmed on that seed. Rebuild it from the real replay code (stdlib only):

```bash
PYTHONPATH=. python scripts/build_drift_demo.py   # -> docs/drift-demo/index.html
```

Open the generated file in any browser; there is nothing to install. Every series in the page is
regenerated from `stream_fraud.replay` on each build, and `tests/test_drift_demo.py` fails if the
embedded data ever disagrees with the library.

## Cost-aware thresholds

A fixed 0.6 flag threshold treats a $3 card-test and a $3,000 chargeback
as equally worth catching. `CostAwareThreshold` (see
`stream_fraud/threshold.py`) replaces it with a dollar-driven one: it
buffers labeled (score, is_fraud, amount) observations — the delayed
label feedback a streaming system actually gets — and sweeps candidate
thresholds for the cheapest total cost. Equal-cost ties choose the higher threshold
(fewer reviews); the returned threshold keeps the observed score precision so rounding
does not change which transactions are flagged. Cost figures are rounded for display:

- flagged fraud → analyst confirmation ($2)
- flagged legit → review + customer friction ($8)
- missed fraud → the full transaction amount

`examples/cost_threshold_example.py` compares default, F1-optimal, and
cost-optimal thresholds before and after the drift injection. With cheap
card-testing fraud, the tuner picks a precision-first threshold (0.55)
that F1-optimal would overrule with 500+ expensive false positives;
with $900–4,000 chargebacks, it converges with F1 at 0.55 and beats the
stale fixed baseline by ~$1,400 per 6,000 txns.

## Online learning

The rules scorer is frozen at deploy time. `OnlineLogisticScorer`
(`stream_fraud/online.py`) is not: it is a logistic regression over the
velocity features (plus amount, repeat-gap, and cross-border signals),
standardized by running Welford stats and trained one SGD step at a time
as delayed labels arrive, the same label feedback loop the threshold
tuner consumes. It returns the same `ScoreResult` shape as the rules
scorer, with reasons naming the learned features pushing the score up.

`examples/online_learning_example.py` runs both scorers over 6,000 txns
with labels delayed by 200 txns, drift injected halfway. The honest
result cuts both ways. Pre-drift, on card-testing bursts, the learner
warms up fast (25% detection in the first 500 txns, 70% in the next)
and finishes at 72% caught against the rules baseline's 3%, which
rarely reaches its 0.6 threshold on bursts alone. Post-drift the
learner pays for its label delay: it catches its first cross-border
fraud 202 txns after the switch, dips to 65% for one block, then
recovers to 100% with zero false positives, but the rules scorer,
which has a hard-coded cross-border rule, never dips and wins the
phase 100% to 94%.

## What's deliberately missing (roadmap)

- [ ] Kafka/Flink adapter replacing the simulated stream
- [x] Online learning: scorer that retrains incrementally as labels arrive,
  `stream_fraud/online.py` (`examples/online_learning_example.py`)
- [ ] Feature store (offline/online parity) instead of in-memory deques
- [x] Cost-aware thresholds: tune the flag threshold by $ loss, not F1 —
  `stream_fraud/threshold.py` (`examples/cost_threshold_example.py`)
- [x] Page-Hinkley streaming change-point detector (O(1) memory, no reference
  window) — `stream_fraud/page_hinkley.py`, compared against PSI and KS in
  `examples/drift_replay.py`
- [ ] Multi-pattern drift: detect *which* pattern shifted, not just *that* it did

## Not for production

Amounts, merchants, and fraud patterns are synthetic. The scorer is a
rules baseline — a real system would use a trained model, proper label
feedback loops, and adversarial review. Don't point this at real money.

### Monitor input checks

`DriftMonitor` (PSI) requires positive integer bin/window sizes, a finite
nonnegative PSI threshold, and finite probability scores in `[0, 1]`.
Invalid inputs raise `ValueError` before changing either window. Zero PSI
thresholds and probability endpoints are supported.

`KSMonitor` requires positive integer reference/current windows and check cadence,
and a finite `0 < alpha < 1`. `PageHinkleyMonitor` requires finite positive
`delta` and `threshold` and an integer `warmup >= 0`. Both reject boolean,
non-numeric and non-finite scores with `ValueError` before changing state.
`ks_statistic` requires two non-empty samples of finite real values.
These checks catch bad inputs; they do not validate calibration or turn repeated
monitor checks into a statistical false-alarm guarantee.
