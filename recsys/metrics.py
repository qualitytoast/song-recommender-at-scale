"""Ranking metrics on numpy arrays.

A rank is 1 + the number of songs scored strictly higher than the true one (1 = the model's top
pick; ties go the true song's way, v1's convention), and a case's NDCG@10 gain is 1/log2(1 + rank)
if rank <= 10, else 0 (v1's definitions). Ranks over the whole catalog are computed on the GPU a
chunk at a time (recsys.model.rank_targets), since the full score table doesn't fit; the functions
here take those ranks, or each case's top songs.
"""
import numpy as np


def target_ranks(logits, targets):
    """Rank of each true song among all songs from a full (n_examples, vocab_size) score table: the
    plain definition, which tests check the chunked GPU ranking and the baselines against."""
    targets = np.asarray(targets)
    true_scores = logits[np.arange(len(targets)), targets][:, None]
    return np.sum(logits > true_scores, axis=1) + 1


def gains_from_ranks(ranks, k=10):
    """Per-example NDCG gain from target ranks: 1/log2(1 + rank) if 1 <= rank <= k, else 0
    (rank 0 = no such target, as in multi_target_gains). With one relevant song per example the
    ideal DCG is 1, so NDCG is just this gain."""
    ranks = np.asarray(ranks)
    found = (ranks >= 1) & (ranks <= k)
    return np.where(found, 1.0 / np.log2(np.where(found, ranks, 1) + 1), 0.0)


def target_weights(n, decay):
    """Weight of each of n target songs: decay ** (steps ahead - 1), so 1 for the next song."""
    return decay ** np.arange(n, dtype=np.float64)


def multi_target_gains(ranks, weights, k=10):
    """Per-case NDCG@k when several songs are right, each as relevant as its weight: ranks (cases, n) of each
    case's target songs (0 = no such target: past the playlist's end, outside the vocab or a repeat). The sum of
    weight / log2(1 + rank) over targets in the top k, over the best possible sum (the targets' weights, largest
    first, at ranks 1, 2, ...). With one target per case it is gains_from_ranks."""
    ranks = np.asarray(ranks)
    valid = ranks > 0
    w = np.where(valid, np.broadcast_to(np.asarray(weights, dtype=np.float64), ranks.shape), 0.0)
    found = valid & (ranks <= k)
    dcg = np.where(found, w / np.log2(np.where(found, ranks, 1) + 1.0), 0.0).sum(axis=1)
    best = -np.sort(-w, axis=1)[:, :k]
    idcg = (best / np.log2(np.arange(2, best.shape[1] + 2))).sum(axis=1)
    return np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1.0), 0.0)


def later_precision(top, playlist, end, keys, last, n_songs):
    """Per case: the share of its top songs (cases, k) that its playlist goes on to contain, the target or any song
    after it. playlist, end (cases,): its playlist (data.case_playlists) and its target's index in the split's
    songs; keys, last: data.last_positions of the split (a song counts if it appears at or after end)."""
    q = np.asarray(playlist, dtype=np.int64)[:, None] * n_songs + np.asarray(top)
    at = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    return ((keys[at] == q) & (last[at] >= np.asarray(end)[:, None])).mean(axis=1)


def artist_variety(top, song_artist, last_songs):
    """Per case: (how many different artists its top songs (cases, k) have, the share of them by the artist of
    its last input song)."""
    artists = np.asarray(song_artist)[np.asarray(top)]
    ordered = np.sort(artists, axis=1)
    distinct = (ordered[:, 1:] != ordered[:, :-1]).sum(axis=1) + 1
    return distinct, (artists == np.asarray(song_artist)[last_songs][:, None]).mean(axis=1)
