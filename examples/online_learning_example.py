"""Online learning example: a scorer that retrains as labels arrive.

The rules scorer is frozen at deploy time. OnlineLogisticScorer is not:
every transaction is scored first, and its label (chargeback, analyst
verdict) arrives LABEL_DELAY transactions later and triggers one SGD
step. This is prequential evaluation, test then train, the honest way
to measure a streaming learner.

Setup: 6,000 txns, drift injected at txn 3,000 (card-testing bursts ->
large cross-border txns, fraud rate x6), labels delayed by 200 txns.
Both scorers see the same stream; results are reported per 500-txn block
and per phase.

What the run shows (seed 42):
- Warm-up is real: the online scorer starts cold (25% detection in the
  first block) but passes 70% by the second block and settles at 80-88%
  on card-testing bursts, a pattern the rules baseline mostly misses at
  its 0.6 threshold (3% overall pre-drift).
- Drift costs the learner one block: it catches its first cross-border
  fraud 202 txns after the switch (the label delay, almost exactly),
  dips to 65% for that block, then reaches 100% and holds it with zero
  false positives. The rules scorer never dips, because it has a
  hard-coded cross-border rule, and wins the post-drift phase 100% to 94%.
"""

from collections import deque

from stream_fraud.features import VelocityFeatures
from stream_fraud.online import OnlineLogisticScorer
from stream_fraud.scorer import RiskScorer
from stream_fraud.stream import TransactionStream

N = 6000
INJECT_AT = 3000
LABEL_DELAY = 200
BLOCK = 500


def tally(stats, res, is_fraud):
    if res.flagged and is_fraud:
        stats[0] += 1
    elif res.flagged:
        stats[1] += 1
    elif is_fraud:
        stats[2] += 1


def fmt(stats):
    tp, fp, fn = stats
    det = tp / (tp + fn) if (tp + fn) else 0
    return f"{tp:3d}/{tp + fn:3d} caught ({det:4.0%})  fp={fp}"


def main():
    stream = TransactionStream(n=N, fraud_rate=0.02, seed=42)
    vf = VelocityFeatures()
    rules, online = RiskScorer(), OnlineLogisticScorer()
    pending = deque()  # (txn, feats) scored, label not yet arrived
    phases = {p: {"rules": [0, 0, 0], "online": [0, 0, 0]}
              for p in ("pre-drift", "post-drift")}
    first_cb_catch = None

    print(f"{'block':>13} | {'rules':^28} | {'online (delayed labels)':^28}")
    for i, txn in enumerate(stream):
        if i == INJECT_AT:
            stream.inject_drift()
            print("--- drift injected at txn 3000: card-testing bursts "
                  "-> large cross-border ---")
        f = vf.update(txn)
        phase = "pre-drift" if i < INJECT_AT else "post-drift"
        if i % BLOCK == 0:
            block = {"rules": [0, 0, 0], "online": [0, 0, 0]}
        results = {"rules": rules.score(txn, f),
                   "online": online.score(txn, f)}
        for name, res in results.items():
            tally(block[name], res, txn.is_fraud)
            tally(phases[phase][name], res, txn.is_fraud)
        if (txn.fraud_mode == "cross_border" and first_cb_catch is None
                and results["online"].flagged):
            first_cb_catch = i - INJECT_AT
        if i % BLOCK == BLOCK - 1:
            print(f"{i - BLOCK + 1:5d}-{i:<7d} | {fmt(block['rules']):^28} "
                  f"| {fmt(block['online']):^28}")
        pending.append((txn, f))
        if len(pending) > LABEL_DELAY:
            old_txn, old_f = pending.popleft()
            online.learn(old_txn, old_f, old_txn.is_fraud)

    print()
    for phase in ("pre-drift", "post-drift"):
        print(f"{phase}: rules  {fmt(phases[phase]['rules'])}")
        print(f"{phase}: online {fmt(phases[phase]['online'])}")
    print(f"first cross-border fraud caught {first_cb_catch} txns after "
          f"drift (label delay is {LABEL_DELAY})")
    print(f"learned weights after {online.n_learned} labels "
          f"({online.n_fraud} fraud):")
    for name, w in online.weights().items():
        print(f"  {name:<24} {w:+.3f}")


if __name__ == "__main__":
    main()
