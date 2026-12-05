import numpy as np

from recsys.metrics import gains_from_ranks, target_ranks

# Three examples over a 4-song catalog.
LOGITS = np.array([
    [0.9, 0.1, 0.2, 0.3],  # true song 0 has the top score      -> rank 1
    [0.9, 0.1, 0.2, 0.3],  # true song 2: only 0.9, 0.3 beat it  -> rank 3
    [0.5, 0.5, 0.5, 0.1],  # true song 1 ties with 0 and 2       -> rank 1
])
TARGETS = np.array([0, 2, 1])


def test_ranks_count_strictly_higher_scores():
    np.testing.assert_array_equal(target_ranks(LOGITS, TARGETS), [1, 3, 1])


# --- gains_from_ranks ---

def test_gains_from_ranks():
    # rank 1 -> 1/log2(2) = 1.0, rank 3 -> 1/log2(4) = 0.5, rank 11 is past k = 10
    np.testing.assert_allclose(gains_from_ranks([1, 3, 11]), [1.0, 0.5, 0.0])


def test_gain_is_zero_past_k():
    np.testing.assert_allclose(gains_from_ranks([1, 3, 1], k=2), [1.0, 0.0, 1.0])


def test_gains_from_ranks_rank_zero_means_no_target():
    gains = gains_from_ranks(np.array([1, 0, 3]))
    np.testing.assert_allclose(gains, [1.0, 0.0, 0.5])
    assert np.isfinite(gains.mean())
