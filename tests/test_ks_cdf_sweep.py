from itertools import combinations_with_replacement, product
from unittest.mock import patch

from stream_fraud.ks import ks_statistic


def test_ks_matches_direct_cdf_on_unequal_tied_samples():
    samples = [s for n in range(1, 5)
               for s in combinations_with_replacement(range(3), n)]
    for a, b in product(samples, repeat=2):
        expected = max(abs(sum(v <= x for v in a) / len(a)
                           - sum(v <= x for v in b) / len(b))
                       for x in set(a) | set(b))
        assert ks_statistic(list(reversed(a)), list(reversed(b))) == expected


def test_ks_sweep_does_not_build_a_second_sorted_union():
    a = list(range(0, 1000, 2))
    b = list(range(1, 1000, 2))
    # Count sorts structurally rather than relying on elapsed time.
    with patch('stream_fraud.ks.sorted', wraps=sorted, create=True) as sorting:
        assert abs(ks_statistic(a, b) - 1 / 500) < 1e-15
    assert sorting.call_count == 2
