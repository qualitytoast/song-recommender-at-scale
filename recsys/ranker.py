"""Second stage: rerank the retriever's shortlist with a candidate-aware transformer.

Stage 1, the retriever (SongRecommender), scores every song with one dot product
between the playlist vector h and each song's output vector, and keeps the top K
(the shortlist). The top K are found by exact search (every song scored) or by
an IVF index in a FAISS search process (only the songs in the nprobe clusters
nearest the query are scored; recsys/search.py), set by the config's `search`.
Training, validation and held-out shortlists all come from the same search, so
the ranker trains on the kind of shortlist it is tested on.

Stage 2, the ranker, scores each shortlisted song by reading it *together with*
the 10 context songs, so attention can relate the candidate to each song in the
playlist ("same artist as the last song", ...).

The ranker is a copy of the retriever (same layers, starting from its weights) fed
10 context songs + K candidates in one pass, where
  - context songs see only earlier context songs, exactly as in the retriever
    (so they never see a candidate), and
  - each candidate sees the 10 context songs and itself, never another candidate,
so every candidate is scored independently and the context is computed once.
A candidate token is its song + feature vectors, a learned "candidate" vector and
a learned position vector for the next slot.

Attention computes only those allowed scores (ranker_block): per layer, 10 x 10
for the context and 11 per candidate (the 10 context keys, computed once and
shared by every candidate, plus its own key). With 500 candidates that's ~5,600
scores instead of 510 x 510 = 260,100, all but ~5,600 of which a mask would give
zero weight: the same result, without computing what is thrown away.

Score = the retriever's own score for the song (frozen, from building the
shortlist) + a learned correction from the transformer's output at the
candidate's position. The correction layer starts at zero, so before training
the ranker reproduces the retriever's ranking exactly; training learns changes
to it.

Training data: windows from the playlists the retriever never trained on
(data.ranker_split), so the shortlists look like those for new playlists. Each
example is the true next song + `negatives` songs sampled from its shortlist; the
loss picks the true one out of them.

Options, each a config setting, for making the ranker beat a strong retriever:
  train_windows = "in_shortlist": train only on windows whose true song is in the
      shortlist (the ranker can only ever rank songs the retriever passes it)
  shortlist / negatives / negatives_from: how many songs are reranked, how many of them
      each training example's true song is compared against (all: shortlist - 1), and
      from how many of the shortlist's first songs those are drawn
  freeze_tables: keep the copied per-ID tables at the retriever's values
  features: extra per-candidate inputs (recsys/rank_features.py) for the correction
      layer, standardized with statistics from training examples
  correction_hidden: the correction as a small network (this many hidden units) that can
      combine its inputs, instead of a weighted sum of them (0)
  exclude_input: songs in the retriever's input never enter a shortlist
  val_set = "separate": validate on validation windows outside the retriever's validation
      sample, so the windows that picked the retriever's checkpoint don't also judge the ranker

    python -m recsys.ranker --config configs/retriever_ranker_50k.toml            # train every seed, then evaluate
    python -m recsys.ranker --config configs/retriever_ranker_50k.toml --evaluate # evaluate only
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import shutil
import time
import tomllib
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from recsys.baselines import popularity_ranks, popularity_scores
from recsys.bundle import file_fingerprint
from recsys.config import load_config
from recsys.data import build_dataset, case_targets
from recsys.evaluate import (by_length, eval_file, evaluation_config, playlist_scores, print_by_length,
                             print_playlist_scores, score)
from recsys.lazy_adam import LazyAdamW, is_table, lr_groups, used_rows
from recsys.model import build_model, rank_and_loss
from recsys.pair_table import pair_counts
from recsys.rank_features import (GROUPS, CandidateFeatures, history_matrix, membership_keys, neighbour_lists,
                                  playlist_vectors)
from recsys.search import ExactSearch, SearchWorker, query_vectors, song_vectors
from recsys.metrics import target_weights
from recsys.train import EarlyStopping, EvalSchedule, ScoredCases, git_state, pick_device, run_dir_for

MISSED = 10**9  # rank given to a true song that isn't in the shortlist: never in any top k


@dataclass(frozen=True)
class RankerConfig:
    retriever: str         # retriever config; seed s uses run_dir_for(retriever, s)/best.pt
    train_seeds: list
    shortlist: int         # K: how many retriever songs the ranker reranks
    search: str            # how the shortlist is found: "exact" or "ivf" (FAISS IVF index)
    ivf_nlist: int         # ivf: clusters the songs are grouped into (0 for exact)
    ivf_nprobe: int        # ivf: clusters searched per query (0 for exact)
    negatives: int         # shortlist songs sampled per training example, besides the true one
    negatives_from: int    # ... drawn from the first this many shortlist songs (= shortlist: all of it)
    optimizer: str         # "adamw" or "lazy_adamw" (only the table rows a batch uses are updated)
    lr: float              # the weights copied from the retriever
    new_lr: float          # the ranker's own new weights (candidate marker and position, correction)
    weight_decay: float
    batch_size: int        # windows per step
    epochs: int            # maximum passes over the ranker's windows
    eval_every_examples: int  # validation check every this many training windows
    min_checks: int
    patience: int
    val_windows: int       # validate on the first this many validation windows
    train_windows: str     # "all", or "in_shortlist": only windows whose true song is in the shortlist
    freeze_tables: bool    # true: the copied per-ID tables keep the retriever's values
    features: list         # extra per-candidate inputs: groups from recsys/rank_features.py ([] = none)
    correction_hidden: int # 0: the correction is a weighted sum of its inputs; else a network with this
                           # many hidden units, which can combine them
    exclude_input: bool    # true: songs in the retriever's input are left out of every shortlist
    val_set: str           # "retriever": the retriever's validation sample; "separate": other validation
                           # windows (data.ranker_validation_keep)
    windows: str           # "full": windows of the retriever's context_length songs; "any_length": every
                           # song with a known song right before it, 1 up to input_length songs (decides
                           # the training, validation and held-out cases, whatever the retriever config says)
    target_songs: int      # right answers per window: the next this many songs that the shortlist holds (1 =
                           # the next song only), each scored against the window's sampled wrong songs
    target_decay: float    # weight of the song d steps ahead: target_decay ** (d - 1); early stopping uses
                           # NDCG@10 over the same weighted songs (with 1 song: plain NDCG@10)
    predict_steps: int     # multi-token prediction: correction heads that each score candidates as the song that
                           # many steps ahead (1 = the usual one only, which stays the one used); a training aid
    predict_decay: float   # loss weight of head h: predict_decay ** (h - 1)
    predict_songs: int     # what correction head h (h >= 2) scores candidates as: one of the predict_songs songs from h
                           # steps ahead on (1 = exactly the song h steps ahead)
    predict_songs_decay: float  # within a head's songs, the one d further on weighs predict_songs_decay ** (d - 1)

    def __post_init__(self):
        if self.optimizer not in ("adamw", "lazy_adamw"):
            raise ValueError(f"optimizer must be adamw or lazy_adamw, got {self.optimizer!r}")
        if self.search not in ("exact", "ivf"):
            raise ValueError(f"search must be exact or ivf, got {self.search!r}")
        if self.train_windows not in ("all", "in_shortlist"):
            raise ValueError(f"train_windows must be all or in_shortlist, got {self.train_windows!r}")
        if not 1 <= self.negatives < self.negatives_from <= self.shortlist:
            raise ValueError(f"need 1 <= negatives < negatives_from <= shortlist, got {self.negatives}, "
                             f"{self.negatives_from}, {self.shortlist}")
        if self.windows not in ("full", "any_length"):
            raise ValueError(f"windows must be full or any_length, got {self.windows!r}")
        if self.val_set not in ("retriever", "separate"):
            raise ValueError(f"val_set must be retriever or separate, got {self.val_set!r}")
        if self.correction_hidden < 0:
            raise ValueError(f"correction_hidden must be 0 or more, got {self.correction_hidden}")
        if not isinstance(self.target_songs, int) or self.target_songs < 1 or not 0 < self.target_decay <= 1:
            raise ValueError(f"need an integer target_songs >= 1 and 0 < target_decay <= 1, got {self.target_songs}, "
                             f"{self.target_decay}")
        if not isinstance(self.predict_steps, int) or self.predict_steps < 1 or not 0 < self.predict_decay <= 1:
            raise ValueError(f"need an integer predict_steps >= 1 and 0 < predict_decay <= 1, got "
                             f"{self.predict_steps}, {self.predict_decay}")
        if not isinstance(self.predict_songs, int) or self.predict_songs < 1 or not 0 < self.predict_songs_decay <= 1:
            raise ValueError(f"need an integer predict_songs >= 1 and 0 < predict_songs_decay <= 1, got "
                             f"{self.predict_songs}, {self.predict_songs_decay}")
        unknown = sorted(set(self.features) - set(GROUPS))
        if unknown:
            raise ValueError(f"unknown features {unknown}; known: {list(GROUPS)}")
        if self.negatives > self.negatives_from - self.songs_ahead:  # wrong songs are never right ones
            raise ValueError(f"negatives ({self.negatives}) must leave room for the {self.songs_ahead} right songs "
                             f"among the first negatives_from ({self.negatives_from}) shortlist songs")

    @property
    def songs_ahead(self):
        """Right-song slots per training example: the usual correction's target_songs and the multi-token heads'
        (the last one's predict_songs songs from predict_steps ahead)."""
        if self.predict_steps == 1:
            return self.target_songs
        return max(self.target_songs, self.predict_steps - 1 + self.predict_songs)

    def search_name(self):
        return "exact" if self.search == "exact" else f"ivf nlist={self.ivf_nlist} nprobe={self.ivf_nprobe}"


def load_ranker_config(path):
    with open(path, "rb") as f:
        return RankerConfig(**tomllib.load(f)["ranker"])


class CandidateRanker(nn.Module):
    def __init__(self, retriever, n_features=0, hidden=0, predict_steps=1):
        super().__init__()
        self.retriever = copy.deepcopy(retriever)  # fine-tuned; starts as the retriever
        dim = self.retriever.output.in_features
        # New parameters start at zero: no random draws, and no effect before training.
        self.candidate_marker = nn.Parameter(torch.zeros(dim))
        self.candidate_position = nn.Parameter(torch.zeros(dim))
        # The correction reads the transformer's output for the candidate and, if used, its
        # n_features extra inputs, standardized with statistics from training examples
        # (set_feature_scale): a weighted sum of them (hidden = 0), or a small network with
        # `hidden` units that can combine them. Its last layer starts at zero, so it still
        # changes nothing before training.
        self.correction = correction_layer(dim + n_features, hidden)
        if n_features:
            self.register_buffer("feature_mean", torch.zeros(n_features))
            self.register_buffer("feature_std", torch.ones(n_features))
        # Multi-token prediction: one more correction per step further ahead, scoring each candidate as the song
        # 2, 3, ... steps ahead (a training aid; forward(steps=True)). Made last, like the retriever's step heads.
        self.step_corrections = nn.ModuleList(correction_layer(dim + n_features, hidden)
                                              for _ in range(predict_steps - 1))

    def forward(self, ids, names, candidates, base_scores, features=None, lengths=None, steps=False):
        """ids (b, L) context songs; names (b, w) name word IDs; candidates (b, C) song
        IDs; base_scores (b, C) the retriever's scores for them; features (b, C, n_features)
        their extra inputs, if the ranker uses them; lengths (b,) the real context songs per
        row when ids is padded after them (any-length cases), so candidates never see the
        padding. Returns (b, C) scores; with steps, a list of them, from the usual correction
        and then each multi-token one (step_corrections)."""
        r = self.retriever
        L = ids.shape[1]
        context = r.embed_songs(ids) + r.position_embedding(torch.arange(L, device=ids.device))
        cand = r.embed_songs(candidates) + self.candidate_position + self.candidate_marker
        if r.name_words is not None:
            name = r.mean_vector(r.name_words, names)[:, None, :]  # name at every position, as in the retriever
            context, cand = context + name, cand + name
        context, cand = r.dropout(context), r.dropout(cand)
        later = torch.triu(torch.ones(L, L, dtype=torch.bool, device=ids.device), diagonal=1)
        blank = None if lengths is None else torch.arange(L, device=ids.device)[None, :] >= lengths[:, None]
        for block in r.blocks:
            context, cand = ranker_block(block, context, cand, later, blank)
        if features is not None:
            cand = torch.cat([cand, (features - self.feature_mean) / self.feature_std], dim=-1)
        if steps:
            return [base_scores + c(cand).squeeze(-1) for c in [self.correction, *self.step_corrections]]
        return base_scores + self.correction(cand).squeeze(-1)


def correction_layer(inputs, hidden):
    """A ranker correction: a weighted sum of its inputs (hidden = 0) or a small network with `hidden` units
    that can combine them, its last layer starting at zero (no effect before training)."""
    if hidden:
        layer = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        last = layer[-1]
    else:
        layer = last = nn.Linear(inputs, 1)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return layer


def ranker_block(block, context, cand, later, blank=None):
    """One TransformerBlock over context (b, L, d) and candidates (b, C, d), computing
    only the allowed attention scores: context position i attends to context <= i
    (`later` (L, L) marks the rest); each candidate to the L context songs and itself,
    except context positions marked in blank (b, L), padding after a short context.
    (A real context song never sees the padding: it comes after it.) Returns the new
    (context, cand)."""
    a = block.attention
    q, k, v = a.query(context), a.key(context), a.value(context)
    cq, ck, cv = a.query(cand), a.key(cand), a.value(cand)
    scale = math.sqrt(q.shape[-1]) if a.scale else 1.0
    weights = ((q @ k.transpose(-2, -1)) / scale).masked_fill(later, float("-inf")).softmax(dim=-1)
    context_out = weights @ v
    # Each candidate: scores against the context keys (b, C, L) and its own key (b, C, 1).
    scores = torch.cat([cq @ k.transpose(-2, -1), (cq * ck).sum(dim=-1, keepdim=True)], dim=-1) / scale
    if blank is not None:
        scores = scores.masked_fill(torch.cat([blank, torch.zeros_like(blank[:, :1])], dim=1)[:, None, :],
                                    float("-inf"))
    weights = scores.softmax(dim=-1)
    cand_out = weights[..., :-1] @ v + weights[..., -1:] * cv
    # The rest of the block works on each position alone: the same as the retriever's.
    x = torch.cat([context, cand], dim=1)
    x = block.norm1(x + block.dropout(torch.cat([context_out, cand_out], dim=1)))
    x = block.norm2(x + block.dropout(block.ffn(x)))
    return x[:, :context.shape[1]], x[:, context.shape[1]:]


@contextmanager
def song_search(rc, vectors, device):
    """A function (queries, k) -> (ids, scores), each query's top k songs best first,
    searching the song vectors (recsys.search.song_vectors) the way rc.search says:
    exact on the device, or IVF in a FAISS search process that closes afterwards."""
    if rc.search == "exact":
        yield ExactSearch(vectors, device).search
        return
    with SearchWorker() as worker:
        worker.build("songs", vectors, kind="ivf", nlist=rc.ivf_nlist, nprobe=rc.ivf_nprobe)
        yield lambda queries, k: worker.search("songs", queries, k)


def build_shortlists(model, X, N, Y, device, k, search, vectors, chunk=20000, lengths=None, exclude_input=False):
    """Each window's top-k songs found by `search` (song_search) over `vectors`: (ids
    (n, k) int32, scores (n, k) float32, best first), plus each true song's retriever
    score (n,). X: the retriever's inputs, with lengths if padded (data.window_inputs).
    exclude_input: leave the input's songs out (drop_input_songs). A chunk of windows at a
    time, so only one chunk's results are in flight, written into arrays made up front (joining
    per-chunk pieces at the end would briefly hold two copies: ~5 GB extra at 1M)."""
    ids, scores = np.empty((len(X), k), dtype=np.int32), np.empty((len(X), k), dtype=np.float32)
    true = np.empty(len(X), dtype=np.float32)
    extra = X.shape[1] if exclude_input else 0  # search deeper by up to that many songs dropped
    for i in range(0, len(X), chunk):
        n = None if lengths is None else lengths[i:i + chunk]
        queries = query_vectors(model, X[i:i + chunk], N[i:i + chunk], device, lengths=n)
        top_ids, top_scores = search(queries, k + extra)
        if (top_ids < 0).any():  # FAISS pads with -1 when the searched clusters hold fewer than k songs
            raise RuntimeError(f"search found fewer than {k + extra} songs for some windows; search more clusters")
        if exclude_input:
            top_ids, top_scores = drop_input_songs(top_ids, top_scores, X[i:i + chunk], n, k)
        ids[i:i + chunk], scores[i:i + chunk] = top_ids, top_scores
        true[i:i + chunk] = np.einsum("nd,nd->n", queries, vectors[Y[i:i + chunk]])
    return ids, scores, true


SHORTLIST_CACHE = Path("runs/shortlist_cache")


def shortlist_key(rc, retriever_print, X, N, Y, lengths):
    """What decides a set of shortlists: the retriever's weights (its checkpoint's fingerprint),
    how the search runs, how many songs are kept and whether input songs are dropped, and the
    windows themselves. Any change gives a different key."""
    digest = hashlib.sha256(f"shortlists-v1|{retriever_print}|{rc.search_name()}|{rc.shortlist}|"
                            f"{rc.exclude_input}".encode())
    for a in (X, N, Y, lengths):
        digest.update(b"|" if a is None else np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()[:32]


def cached_shortlists(rc, retriever_path, retriever, vectors, device, sets, cache_dir=SHORTLIST_CACHE):
    """build_shortlists for each window set (X, N, Y, lengths) in sets, as a list of (ids, scores,
    true), loaded from cache_dir when an identical set was built before (shortlist_key). The
    search (song_search, which builds the FAISS index) runs only if some set isn't cached. Each file is
    written under a temporary name and renamed into place, so a run stopped mid-write never leaves a
    broken file under a real key. Returns (shortlists, how many were loaded from the cache)."""
    retriever_print = file_fingerprint(retriever_path)
    paths = [cache_dir / f"{shortlist_key(rc, retriever_print, *s)}.npz" for s in sets]
    out = [None] * len(sets)
    for i, path in enumerate(paths):
        if path.exists():
            with np.load(path) as f:
                out[i] = (f["ids"], f["scores"], f["true"])
    missing = [i for i, o in enumerate(out) if o is None]
    if missing:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with song_search(rc, vectors, device) as search:
            for i in missing:
                X, N, Y, lengths = sets[i]
                out[i] = build_shortlists(retriever, X, N, Y, device, rc.shortlist, search, vectors, lengths=lengths,
                                          exclude_input=rc.exclude_input)
                partial = paths[i].with_suffix(".partial.npz")
                try:
                    np.savez(partial, ids=out[i][0], scores=out[i][1], true=out[i][2])
                    partial.replace(paths[i])  # a rename: the file appears whole or not at all
                finally:
                    partial.unlink(missing_ok=True)
    return out, len(sets) - len(missing)


def cache_note(from_cache, sets):
    """How many of a run's shortlist sets came from the cache (cached_shortlists), for its printout."""
    return f", {from_cache} of {sets} sets cached" if from_cache else ""


def drop_input_songs(ids, scores, inputs, lengths, k):
    """The best k of each row's songs ids (n, m) with scores, best first, leaving out songs in
    the row's input (inputs (n, I), its first lengths[r] real, or all of them without lengths)."""
    width = inputs.shape[1]
    real = np.arange(width) < (np.full(len(inputs), width) if lengths is None else lengths)[:, None]
    in_input = ((ids[:, :, None] == inputs[:, None, :]) & real[:, None, :]).any(-1)
    keep = np.argsort(in_input, axis=1, kind="stable")[:, :k]  # songs not in the input first, order kept
    return np.take_along_axis(ids, keep, 1), np.take_along_axis(scores, keep, 1)


def sample_negatives(short_ids, y, n, generator, top=None):
    """For each row, n distinct shortlist positions whose song isn't the true song y (rows,), or any of the
    right songs y (rows, k), chosen uniformly (CPU tensors), from the first `top` positions only if given.
    Returns (rows, n) positions."""
    keys = torch.rand(short_ids.shape, generator=generator)
    right = y[:, None] if y.dim() == 1 else y
    keys[(short_ids[:, :, None] == right[:, None, :]).any(dim=-1)] = 2.0  # a right song is never a negative
    if top is not None:
        keys[:, top:] = 2.0  # nor is a song past the first `top`
    return torch.topk(keys, n, dim=1, largest=False).indices


def with_negatives(short_ids, short_scores, true_scores, y, n, generator, top=None):
    """One training example per row: (candidates, base scores), each (rows, 1 + n) CPU
    tensors, the true song y first with its retriever score, then n songs sampled from
    its shortlist's first `top` (sample_negatives) with theirs. The loss picks column 0."""
    pos = sample_negatives(short_ids, y, n, generator, top)
    return (torch.cat([y[:, None], short_ids.gather(1, pos).long()], dim=1),
            torch.cat([true_scores[:, None], short_scores.gather(1, pos)], dim=1))


def with_targets(short_ids, short_scores, true_scores, T, n, generator, top=None):
    """with_negatives when each row has several right songs T (rows, k), the next song first (data.next_targets;
    -1 for none): (candidates, base scores), each (rows, k + n): the k right songs (the next one with its
    retriever score true_scores, each later one with its shortlist score, 0 if the shortlist doesn't hold it:
    such a slot is a placeholder the loss leaves out, see targets_valid), then n wrong songs sampled from the
    first `top` shortlist positions (none of the k). With k = 1 it is with_negatives."""
    pos = sample_negatives(short_ids, T, n, generator, top)
    match = short_ids[:, None, :] == T[:, :, None]                                   # (rows, k, K)
    later = (short_scores[:, None, :] * match).sum(dim=-1)                           # 0 where not shortlisted
    right_scores = torch.cat([true_scores[:, None], later[:, 1:]], dim=1)
    return (torch.cat([T.clamp(min=0).long(), short_ids.gather(1, pos).long()], dim=1),
            torch.cat([right_scores, short_scores.gather(1, pos)], dim=1))


def targets_valid(short_ids, T, chunk=100000):
    """(rows, k) bool numpy: which right songs T (rows, k; -1 for none) a row's shortlist holds. A chunk of rows
    at a time: rows x k x K comparisons at once would be gigabytes at 1M."""
    out = np.zeros(T.shape, dtype=bool)
    for i in range(0, len(T), chunk):
        out[i:i + chunk] = (short_ids[i:i + chunk, None, :] == T[i:i + chunk, :, None]).any(axis=-1)
    return out & (T >= 0)


def targets_loss(scores, valid, weights):
    """The ranker's loss with several right songs: scores (rows, k + n) for with_targets' candidates, valid
    (rows, k) the right songs that count, weights (k,). Each right song is scored against the row's n wrong
    songs only, -log(e^s / (e^s + sum over wrong)); a row's loss is the weighted mean over its right songs, the
    batch's the mean over rows. With k = 1 (every row valid) it is the cross-entropy of column 0, computed as such
    so the old single-song training is reproduced bit for bit. Pass valid and weights on the CPU: that shortcut is
    decided there (on the GPU, reading valid.all() would make the CPU wait for it every step), then they move to
    scores' device."""
    k = valid.shape[1]
    if k == 1 and bool(valid.all()):
        return nn.functional.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=scores.device))
    valid = valid.to(scores.device)
    s = scores[:, :k]
    losses = torch.logaddexp(s, torch.logsumexp(scores[:, k:], dim=1, keepdim=True)) - s
    w = weights.to(scores.device, scores.dtype)[None, :] * valid
    per_row = (losses * w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-12)
    used = valid.any(dim=1)
    return (per_row * used).sum() / used.sum().clamp(min=1)


def final_target_ranks(rerank_scores, short_ids, T):
    """final_ranks for each of several right songs T (rows, k): (rows, k), MISSED where the shortlist doesn't
    hold the song, 0 where there is no such song (-1)."""
    ranks = np.stack([final_ranks(rerank_scores, short_ids, T[:, d]) for d in range(T.shape[1])], axis=1)
    return np.where(T >= 0, ranks, 0)


def top_songs(rerank_scores, short_ids, k=10):
    """Each row's top k shortlist songs by rerank_scores (the order recommendations are served in)."""
    order = np.argsort(-rerank_scores, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(short_ids, order, axis=1)


def final_ranks(rerank_scores, short_ids, y):
    """Rank of each true song after reranking its shortlist: 1 + shortlist songs scored
    strictly higher (ties in the true song's favour, as everywhere else); MISSED if the
    retriever didn't shortlist it. numpy in, numpy out."""
    hit = short_ids == y[:, None]
    in_list = hit.any(axis=1)
    true_score = np.where(in_list, (rerank_scores * hit).sum(axis=1), np.inf)
    ranks = (rerank_scores > true_score[:, None]).sum(axis=1) + 1
    return np.where(in_list, ranks, MISSED)


@torch.no_grad()
def rerank(ranker, X, N, cands, base, device, batch=64, features=None, lengths=None):
    """The ranker's scores for each window's candidates cands (n, C), whose retriever scores
    are base (n, C), as (n, C) numpy. features: feature_fn(...) for the same windows, or None;
    lengths (n,): real songs per row of X when it is padded (any-length cases), or None."""
    ranker.eval()
    out = []
    for s in range(0, len(X), batch):
        i = np.arange(s, min(s + batch, len(X)))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a[i])).to(device)
        context, c, b = t(X), t(cands).long(), t(base)
        f = None if features is None else features(i, context, c, b)
        out.append(ranker(context, t(N), c, b, f, None if lengths is None else t(lengths)).cpu())
    return torch.cat(out).numpy()


def shortlist_ranks(short_ids, cands):
    """(b, C): each candidate's place in its window's shortlist short_ids (b, K), 1 = first,
    K + 1 if it isn't in it (tensors)."""
    match = (short_ids[:, None, :] == cands[:, :, None]).float()
    return torch.where(match.amax(-1) > 0, match.argmax(-1) + 1, short_ids.shape[1] + 1)


def make_featurizer(rc, ds, retriever, device):
    """The extra-input computer for rc.features (recsys/rank_features.py), or None. Popularity
    and pair counts come from the retriever's playlists only."""
    if not rc.features:
        return None
    popularity = np.bincount(ds.chunks.targets[ds.chunks.targets != -100], minlength=len(ds.vocab))
    no_pairs = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    pairs = (pair_counts(ds.fit_songs, ds.fit_offsets, len(ds.vocab))
             if {"cooccurrence", "history"} & set(rc.features) else no_pairs)
    members = (membership_keys(ds.fit_songs, ds.fit_offsets, len(ds.vocab))
               if "neighbours" in rc.features else None)
    return CandidateFeatures.from_retriever(rc.features, retriever, popularity, pairs, device, ds.song_duration_ms,
                                            members)


def window_neighbours(featurizer, ds, retriever, XI, N, LI, device):
    """(windows, NEIGHBOURS): the retriever's playlists most like each window (rank_features.neighbour_lists),
    from the retriever's inputs XI (lengths LI); None unless the featurizer uses "neighbours"."""
    if featurizer is None or "neighbours" not in featurizer.groups:
        return None
    if featurizer.playlists is None:  # the average song vector of each of the retriever's playlists, made once
        featurizer.playlists = playlist_vectors(ds.fit_songs, ds.fit_offsets, song_vectors(retriever))
    return neighbour_lists(query_vectors(retriever, XI, N, device, lengths=LI), featurizer.playlists, device)


def feature_fn(featurizer, short_ids, short_scores, histories, rows, device, neighbours=None, lengths=None):
    """None without a featurizer. Otherwise a function (i, context, cands, base) -> the extra
    inputs for windows i (numpy indices) of a set whose shortlists are short_ids / short_scores
    (numpy, best first), whose playlists so far are entries rows of histories, and for which the
    retriever's playlists most like them are neighbours (window_neighbours, aligned with i). lengths (aligned
    with i): real songs per context row when padded (any-length cases); the padding counts as
    no song."""
    if featurizer is None:
        return None
    songs, begin, end = histories

    def features(i, context, cands, base):
        if lengths is not None:
            n = torch.from_numpy(lengths[i]).to(device)
            context = torch.where(torch.arange(context.shape[1], device=device)[None, :] < n[:, None], context, -1)
        ranks = shortlist_ranks(torch.from_numpy(short_ids[i]).to(device), cands)
        top = torch.from_numpy(short_scores[i, 0]).to(device)
        history = (torch.from_numpy(history_matrix(histories, rows[i])).to(device)
                   if "history" in featurizer.groups else None)
        nbrs = torch.from_numpy(neighbours[i]).to(device) if neighbours is not None else None
        playlist_len = torch.from_numpy(end[rows[i]] - begin[rows[i]]).to(device)
        return featurizer(context, cands, base, ranks, top, history, nbrs, playlist_len)
    return features


def new_ranker(rc, ds, retriever, device):
    """(featurizer, ranker): the extra-input computer for rc.features (make_featurizer; None without features) and
    a CandidateRanker on the retriever, sized for it, on device."""
    featurizer = make_featurizer(rc, ds, retriever, device)
    ranker = CandidateRanker(retriever, len(featurizer.names) if featurizer else 0, rc.correction_hidden,
                             rc.predict_steps).to(device)
    return featurizer, ranker


def cases_features(featurizer, ds, retriever, cases, short_ids, short_scores, device, any_length):
    """feature_fn for every case of a data.Cases set whose shortlists are short_ids / short_scores (aligned with
    its rows), the neighbours they need found first (window_neighbours). any_length: the contexts are padded after
    their real songs (cases.lengths). None without a featurizer."""
    neighbours = window_neighbours(featurizer, ds, retriever, cases.inputs, cases.names, cases.lengths, device)
    return feature_fn(featurizer, short_ids, short_scores, cases.histories, np.arange(len(cases)), device,
                      neighbours, cases.lengths if any_length else None)


def shortlist_set(cases):
    """A data.Cases as one set of cached_shortlists: (inputs, names, targets, lengths)."""
    return cases.inputs, cases.names, cases.targets, cases.lengths


def ranker_validation(rc, ds):
    """The ranker's validation cases (a data.Cases): the first rc.val_windows of the retriever's validation sample
    (val_set "retriever", ds.val) or of the cases outside it (val_set "separate", ds.rval)."""
    if rc.val_set == "retriever":
        cases = ds.val
    elif len(ds.rval) == 0:
        raise ValueError("val_set = \"separate\" needs validation windows outside the retriever's sample "
                         "(val_max_windows below the number of validation windows)")
    else:
        cases = ds.rval
    return cases.take(slice(0, rc.val_windows))


@torch.no_grad()
def set_feature_scale(ranker, features, i, X, cands, base, device, batch=256, keep=None):
    """Store each extra input's mean and standard deviation over the candidates cands (with
    retriever scores base) of windows i of X in the ranker, which standardizes inputs with them;
    keep (len(i), C) bool: only those candidates (leaving out placeholder slots). A constant input
    keeps a standard deviation of 1."""
    cols = []
    for s in range(0, len(i), batch):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a[s:s + batch])).to(device)
        context = torch.from_numpy(X[i[s:s + batch]]).to(device)
        f = features(i[s:s + batch], context, t(cands).long(), t(base)).cpu()
        cols.append(f.flatten(0, 1) if keep is None else f[torch.from_numpy(keep[s:s + batch])])
    f = torch.cat(cols)
    std = f.std(0)
    ranker.feature_mean.copy_(f.mean(0))
    ranker.feature_std.copy_(torch.where(std < 1e-4, torch.ones_like(std), std))


def weight_lr(rc, name):
    """The learning rate for a ranker parameter: rc.lr for the weights copied from the
    retriever (named "retriever. ..."), rc.new_lr for the ranker's own new ones."""
    return rc.lr if name.startswith("retriever.") else rc.new_lr


def freeze_tables(ranker):
    """Stop training the ranker's copied per-ID tables (lazy_adam.TABLES: songs, artists,
    albums, genres, name words, ...): they keep the retriever's values."""
    for name, p in ranker.retriever.named_parameters():
        if is_table(name):
            p.requires_grad_(False)


def ranker_rows(context, candidates, names, song_features, song_genres, device, lengths=None):
    """The table rows a ranker batch uses (numpy in), for LazyAdamW. The ranker reads
    context and candidate songs alike through the input-side tables; it never uses
    the output-side ones (the retriever's score comes in frozen), so those get none.
    lengths: real context songs per row when padded; the padding (song 0) isn't used, so it
    is counted as the row's first song instead (otherwise song 0 would move with no gradient)."""
    if lengths is not None:
        context = np.where(np.arange(context.shape[1]) < lengths[:, None], context, context[:, :1])
    songs = np.concatenate([context, candidates], axis=1)
    return used_rows(songs, np.empty(0, dtype=np.int64), names, song_features, song_genres, device)


def check_vocab(checkpoint, vocab, path):
    """Song IDs come from the rebuilt dataset's vocab, the model's rows from the one it
    was trained on. If they differ, every score would be meaningless, so refuse.
    (Ranker checkpoints saved before this check have no vocab and are let through.)"""
    if "vocab" in checkpoint and checkpoint["vocab"] != vocab:
        raise ValueError(f"{path} was trained on a different vocab than its config builds now.")


def load_retriever(rc, seed, device, all_held_out=False, windows=None):
    """(retriever config, its dataset, the retriever in eval mode). The dataset's test cases are
    windows (or rc.windows): full windows or any-length cases; all_held_out keeps every held-out one."""
    cfg = evaluation_config(load_config(rc.retriever), all_held_out, windows or rc.windows)
    ds = build_dataset(cfg)
    path = run_dir_for(rc.retriever, seed) / "best.pt"
    checkpoint = torch.load(path, weights_only=True)
    check_vocab(checkpoint, ds.vocab, path)
    model = build_model(cfg, ds).to(device)
    model.load_state_dict(checkpoint["model"])
    return cfg, ds, model.eval()


def train_ranker(config_path, seed):
    rc = load_ranker_config(config_path)
    run_dir = run_dir_for(config_path, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, run_dir / "config.toml")
    commit, dirty = git_state()
    torch.manual_seed(seed)
    device = pick_device()
    cfg, ds, retriever = load_retriever(rc, seed, device)
    start = time.perf_counter()
    val = ranker_validation(rc, ds)
    vectors = song_vectors(retriever)
    ((train_ids, train_scores, train_true), (val_ids, val_scores, val_true)), from_cache = cached_shortlists(
        rc, run_dir_for(rc.retriever, seed) / "best.pt", retriever, vectors, device,
        [shortlist_set(ds.rank), shortlist_set(val)])
    # Right songs: each window's next one, or its next target_songs (case_targets); a window is trained on if
    # its shortlist holds at least one (train_windows "in_shortlist") or always ("all": its next song counts
    # whether shortlisted or not, with its own retriever score, as with_negatives does).
    # With multi-token heads, each example also holds the songs further ahead they score (slots: S).
    S = rc.songs_ahead
    T_rank = case_targets(ds.rank.targets, ds.rank.histories, ds.rank.offsets, S)
    shortlisted_targets = targets_valid(train_ids, T_rank)
    in_list = shortlisted_targets[:, 0]
    every = rc.train_windows == "all"
    rows = (np.arange(len(ds.rank)) if every
            else np.flatnonzero(shortlisted_targets[:, :rc.target_songs].any(axis=1)))
    train = ds.rank.take(rows)
    X_tr, N_tr, Y_tr = train.context, train.names, train.targets
    T_tr = T_rank[rows]
    V_tr = shortlisted_targets[rows] | (every & (np.arange(S) == 0))[None, :]
    any_length = rc.windows == "any_length"  # contexts are then padded after their real songs
    L_tr, L_val = (train.lengths, val.lengths) if any_length else (None, None)
    train_ids, train_scores, train_true = train_ids[rows], train_scores[rows], train_true[rows]
    weights = torch.from_numpy(target_weights(rc.target_songs, rc.target_decay)).float()
    # Each head's loss: (weights over the S slots, the head's own weight). The usual head: its target_songs goal;
    # head h + 1: the predict_songs songs from h steps after the next on, weighted predict_decay^h.
    def head_weights(start, n, w):
        out = torch.zeros(S)
        out[start:start + n] = w
        return out
    step_songs = torch.from_numpy(target_weights(rc.predict_songs, rc.predict_songs_decay)).float()
    head_losses = [(head_weights(0, rc.target_songs, weights), 1.0)] + [
        (head_weights(h, rc.predict_songs, step_songs), rc.predict_decay ** h) for h in range(1, rc.predict_steps)]
    val_cases = ScoredCases(ds, val, rc.target_songs, rc.target_decay, device, columns=10)
    T_val = val_cases.T[:, :rc.target_songs]  # the right songs of its training loss
    print(f"{run_dir} | {len(ds.rank):,} ranker windows ({len(rows):,} trained on), {len(val):,} val windows | "
          f"shortlists ({rc.search_name()}{cache_note(from_cache, 2)}) in "
          f"{time.perf_counter() - start:.0f}s | train recall@{rc.shortlist} {in_list.mean():.1%}", flush=True)

    featurizer, ranker = new_ranker(rc, ds, retriever, device)
    if rc.freeze_tables:
        freeze_tables(ranker)
    num_params = sum(p.numel() for p in ranker.parameters())
    new_params = num_params - sum(p.numel() for p in retriever.parameters())
    trained = sum(p.numel() for p in ranker.parameters() if p.requires_grad)
    print(f"{num_params:,} params: the retriever's + {new_params:,} new (candidate marker, position, correction); "
          f"{trained:,} trained", flush=True)
    lazy = rc.optimizer == "lazy_adamw"
    if lazy:  # AdamW on only the table rows each batch uses (recsys/lazy_adam.py); frozen tables get none
        optimizer = LazyAdamW(ranker, rc.lr, rc.weight_decay, prefix="retriever.",
                              dense_lr=lambda name: weight_lr(rc, name))
    else:
        trainable = [(n, p) for n, p in ranker.named_parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(lr_groups(trainable, rc.lr, lambda name: weight_lr(rc, name)), lr=rc.lr,
                                      weight_decay=rc.weight_decay)
    song_features = {name: ds.song_features[name][0] for name in retriever.feature_names}
    song_genres = ds.song_genres if retriever.input_genres is not None else None
    stopper = EarlyStopping(rc.min_checks, rc.patience)
    order_gen, negative_gen = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 3_000_000)
    X, N, Y = (torch.from_numpy(a) for a in (X_tr, N_tr, Y_tr))
    T, V = torch.from_numpy(T_tr), torch.from_numpy(V_tr)
    lengths = None if L_tr is None else torch.from_numpy(L_tr)
    short_ids, short_scores, true_scores = (torch.from_numpy(a) for a in (train_ids, train_scores, train_true))
    train_features = cases_features(featurizer, ds, retriever, train, train_ids, train_scores, device, any_length)
    val_features = cases_features(featurizer, ds, retriever, val, val_ids, val_scores, device, any_length)
    # Validation loss: the training loss on validation windows of the kind trained on (all, or
    # those with the true song shortlisted), their negatives drawn once (own generator, so
    # training's draws don't change) and reused at every check.
    val_shortlisted = targets_valid(val_ids, T_val)
    loss_rows = np.arange(len(val)) if every else np.flatnonzero(val_shortlisted.any(axis=1))
    next_only = every & (np.arange(rc.target_songs) == 0)  # training on every window: its next song always counts
    val_valid = torch.from_numpy(val_shortlisted[loss_rows] | next_only[None, :])
    val_cands, val_base = (t.numpy() for t in with_targets(
        *(torch.from_numpy(a[loss_rows]) for a in (val_ids, val_scores, val_true, T_val)), rc.negatives,
        torch.Generator().manual_seed(seed + 4_000_000), rc.negatives_from))
    loss_val = val.take(loss_rows)
    loss_lengths = loss_val.lengths if any_length else None
    loss_features = cases_features(featurizer, ds, retriever, loss_val, val_ids[loss_rows], val_scores[loss_rows],
                                   device, any_length)
    if featurizer is not None:  # standardize the extra inputs with a fixed sample of training examples
        sample = np.sort(np.random.RandomState(seed).choice(len(Y_tr), min(20000, len(Y_tr)), replace=False))
        cands, base = with_targets(
            *(torch.from_numpy(a[sample]) for a in (train_ids, train_scores, train_true, T_tr)), rc.negatives,
            torch.Generator().manual_seed(seed + 5_000_000), rc.negatives_from)
        keep = np.concatenate([V_tr[sample], np.ones((len(sample), rc.negatives), dtype=bool)], axis=1)
        set_feature_scale(ranker, train_features, sample, X_tr, cands.numpy(), base.numpy(), device,
                          keep=None if keep.all() else keep)
        print("extra inputs (mean / std): " + ", ".join(
            f"{n} {m:.3g}/{s:.3g}" for n, m, s in zip(featurizer.names, ranker.feature_mean.tolist(),
                                                    ranker.feature_std.tolist())), flush=True)
    log, best_check, schedule = [], None, EvalSchedule(rc.eval_every_examples)  # a check every that many windows
    loss_sum, steps, interval_start = torch.zeros((), device=device), 0, time.perf_counter()

    def validate():
        nonlocal loss_sum, steps, interval_start, best_check
        check = len(log)
        train_loss = loss_sum.item() / max(steps, 1)  # mean batch loss since the last check
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"Ranker training loss became {train_loss} by check {check}.")
        train_seconds, val_start = time.perf_counter() - interval_start, time.perf_counter()
        reranked = rerank(ranker, val.context, val.names, val_ids, val_scores, device, features=val_features,
                          lengths=L_val)
        ranks = final_target_ranks(reranked, val_ids, val_cases.T)
        result = score(ranks[:, 0])  # the next song
        playlist = val_cases.summary(ranks, top_songs(reranked, val_ids))
        ndcg = playlist["ndcg@10"]  # over the right songs it trains on: what early stopping uses
        sampled = torch.from_numpy(rerank(ranker, loss_val.context, loss_val.names, val_cands, val_base, device,
                                          features=loss_features, lengths=loss_lengths))
        val_loss = targets_loss(sampled, val_valid, weights).item()
        val_seconds = time.perf_counter() - val_start
        improved, stop = stopper.update(check, ndcg)
        if improved:
            best_check = check
            torch.save({"model": ranker.state_dict(), "vocab": ds.vocab, "config": asdict(rc), "check": check,
                        "val_ndcg": ndcg}, run_dir / "best.pt")
        log.append({"check": check, "examples": schedule.seen, "train_loss": train_loss, "val_loss": val_loss,
                    "val_ndcg": ndcg, "val_next_ndcg@10": result["ndcg@10"],
                    "val_hits10": result["hits@10"], "val_hits1": result["hits@1"],
                    **{f"val_{k}": v for k, v in playlist.items() if k not in ("ndcg@10", "next_ndcg@10")},
                    "train_seconds": round(train_seconds, 2), "val_seconds": round(val_seconds, 2)})
        note = "  *best" if improved else (
            f"  no improvement {stopper.bad_checks}/{stopper.patience}" if check >= stopper.min_checks else "")
        trained_for = f" (next {rc.target_songs}: {ndcg:.4f})" if rc.target_songs > 1 else ""
        print(f"check {check:3d} | {schedule.seen:,} windows | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
              f"val NDCG@10 {result['ndcg@10']:.4f}{trained_for} Hits@10 {result['hits@10']:.3f} "
              f"Hits@1 {result['hits@1']:.3f} | later {playlist['later@10']:.3f} | "
              f"train {train_seconds:.0f}s + val {val_seconds:.0f}s{note}", flush=True)
        loss_sum.zero_()
        steps = 0
        ranker.train()
        interval_start = time.perf_counter()
        return stop

    validate()  # check 0, before any training: the ranker equals the retriever here
    stop = False
    for epoch in range(rc.epochs):
        ranker.train()
        order = torch.randperm(len(Y), generator=order_gen)
        for i in range(0, len(Y), rc.batch_size):
            idx = order[i:i + rc.batch_size]
            candidates, base = with_targets(short_ids[idx], short_scores[idx], true_scores[idx], T[idx],
                                            rc.negatives, negative_gen, rc.negatives_from)
            context, cands, base = X[idx].to(device), candidates.to(device), base.to(device)
            f = None if train_features is None else train_features(idx.numpy(), context, cands, base)
            context_lengths = None if lengths is None else lengths[idx].to(device)
            if rc.predict_steps == 1:
                scores = ranker(context, N[idx].to(device), cands, base, f, context_lengths)
                loss = targets_loss(scores, V[idx], weights)
            else:
                heads = ranker(context, N[idx].to(device), cands, base, f, context_lengths, steps=True)
                loss = sum(factor * targets_loss(scores, V[idx] & (w > 0)[None, :], w)
                           for scores, (w, factor) in zip(heads, head_losses))
            optimizer.zero_grad()
            loss.backward()
            if lazy:  # placeholder slots (right songs not shortlisted) get no gradient: count a wrong song instead
                k = T.shape[1]
                used = torch.cat([torch.where(V[idx], candidates[:, :k], candidates[:, k:k + 1]), candidates[:, k:]],
                                 dim=1)
                optimizer.step(ranker_rows(X[idx].numpy(), used.numpy(), N[idx].numpy(), song_features,
                                           song_genres, device, None if L_tr is None else L_tr[idx.numpy()]))
            else:
                optimizer.step()
            loss_sum += loss.detach()
            steps += 1
            if schedule.add(len(idx)):
                stop = validate()
                if stop:
                    break
        if stop:
            print(f"early stop at check {len(log) - 1}")
            break
    if not stop and log[-1]["examples"] < schedule.seen:
        validate()  # training ended between checks: validate what it learned since the last one

    with open(run_dir / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log[0].keys())
        writer.writeheader()
        writer.writerows(log)
    summary = {"config": str(config_path), "train_seed": seed, "retriever": rc.retriever, "search": rc.search_name(),
               "num_params": num_params, "new_params": new_params, "trained_params": trained,
               "train_windows_used": len(rows), "features": featurizer.names if featurizer else [],
               "target_songs": rc.target_songs, "target_decay": rc.target_decay,
               "predict_steps": rc.predict_steps, "predict_decay": rc.predict_decay,
               "predict_songs": rc.predict_songs, "predict_songs_decay": rc.predict_songs_decay,
               "best_check": best_check, "best_val_ndcg": stopper.best, "retriever_val_ndcg": log[0]["val_ndcg"],
               "checks_run": len(log), "train_seconds": round(time.perf_counter() - start, 1), "git_commit": commit,
               "git_dirty": dirty}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"best val NDCG@10 {stopper.best:.4f} at check {best_check} (retriever alone {log[0]['val_ndcg']:.4f}) | "
          f"{summary['train_seconds'] / 60:.1f} min")


def retriever_exact_score(rc, seed, ds, retriever, device, scored, all_held_out=False, windows="full"):
    """The retriever alone ranking every song for the held-out windows: read from its own held-out
    evaluation (recsys.evaluate's eval file for the same cases: eval_file) when that is newer than its
    checkpoint, scored the same number of windows and has recall at this shortlist size; otherwise
    computed here."""
    run_dir = run_dir_for(rc.retriever, seed)
    path = run_dir / eval_file(all_held_out, windows)
    if path.exists() and path.stat().st_mtime >= (run_dir / "best.pt").stat().st_mtime:
        saved = json.loads(path.read_text()).get("full held-out")
        if saved and saved["n"] == len(ds.test) and f"recall@{rc.shortlist}" in saved:
            return {**saved, "from": str(path)}
    test = ds.test
    return scored(rank_and_loss(retriever, test.inputs, test.names, test.targets, device, lengths=test.lengths)[0])


def evaluate_ranker(config_path, seed, all_held_out=False, windows=None):
    """Held-out: the retriever's top-k reranked by the best ranker, vs the retriever alone, plus the
    ranker's validation windows. all_held_out: every held-out window instead of the retriever config's
    sample; windows: other test cases than rc.windows (to re-score a ranker on any-length cases).
    Saved to eval_file(all_held_out, windows)."""
    rc = load_ranker_config(config_path)
    windows = windows or rc.windows
    any_length = windows == "any_length"
    run_dir = run_dir_for(config_path, seed)
    device = pick_device()
    cfg, ds, retriever = load_retriever(rc, seed, device, all_held_out, windows)
    longest = cfg.data.input_length
    start = time.perf_counter()
    vectors = song_vectors(retriever)
    val = ranker_validation(rc, ds)
    sets = [shortlist_set(ds.test), shortlist_set(val)]
    ((ids, scores, _), (val_ids, val_scores, _)), from_cache = cached_shortlists(
        rc, run_dir_for(rc.retriever, seed) / "best.pt", retriever, vectors, device, sets)
    search_seconds = time.perf_counter() - start
    featurizer, ranker = new_ranker(rc, ds, retriever, device)
    checkpoint = torch.load(run_dir / "best.pt", weights_only=True)
    check_vocab(checkpoint, ds.vocab, run_dir / "best.pt")
    ranker.load_state_dict(checkpoint["model"])
    rerank_start = time.perf_counter()
    lengths, val_lengths = (ds.test.lengths, val.lengths) if any_length else (None, None)
    features = cases_features(featurizer, ds, retriever, ds.test, ids, scores, device, any_length)
    reranked = rerank(ranker, ds.test.context, ds.test.names, ids, scores, device, features=features, lengths=lengths)
    rerank_seconds = time.perf_counter() - rerank_start
    cases = ScoredCases(ds, ds.test, rc.target_songs, rc.target_decay, device, columns=10)
    all_ranks = final_target_ranks(reranked, ids, cases.T)
    ranks = all_ranks[:, 0]
    val_features = cases_features(featurizer, ds, retriever, val, val_ids, val_scores, device, any_length)
    val_reranked = rerank(ranker, val.context, val.names, val_ids, val_scores, device, features=val_features,
                          lengths=val_lengths)
    val_cases = ScoredCases(ds, val, rc.target_songs, rc.target_decay, device, columns=10)
    val_all_ranks = final_target_ranks(val_reranked, val_ids, val_cases.T)
    val_ranks = val_all_ranks[:, 0]
    # The retriever's own order within the same shortlist, so "alone" and "+ ranker" are measured alike. Its full
    # ranks only without exclude_input: with it, input songs above the true song are gone, and a true song that is
    # an input song is MISSED.
    retriever_all_ranks = final_target_ranks(scores, ids, cases.T)
    retriever_ranks = retriever_all_ranks[:, 0]
    pop, _ = popularity_scores(ds.windows.targets, len(ds.vocab))
    scored = lambda r: score(r, (rc.shortlist,))  # with recall at the shortlist size, whatever it is
    pair = f"retriever + ranker (top {rc.shortlist})"
    results = {"best_check": checkpoint["check"], "search": rc.search_name(), "windows": windows,
               pair: {**scored(ranks), **playlist_scores(cases, all_ranks, top_songs(reranked, ids))},
               "retriever alone": {**scored(retriever_ranks),
                                   **playlist_scores(cases, retriever_all_ranks, ids[:, :10])}}
    if rc.search != "exact":  # what approximate search costs: the retriever's own ranking of every song
        results["retriever alone, exact search"] = retriever_exact_score(rc, seed, ds, retriever, device, scored,
                                                                         all_held_out, windows)
    if any_length:  # the cases with every song an input can hold: the old full windows
        full = ds.test.lengths == longest
        results[f"{pair}, {longest} songs"] = scored(ranks[full])
        results[f"retriever alone, {longest} songs"] = scored(retriever_ranks[full])
    results["validation: retriever + ranker"] = {**scored(val_ranks), **playlist_scores(
        val_cases, val_all_ranks, top_songs(val_reranked, val_ids))}
    val_alone = final_target_ranks(val_scores, val_ids, val_cases.T)
    results["validation: retriever alone"] = {**scored(val_alone[:, 0]), **playlist_scores(
        val_cases, val_alone, val_ids[:, :10])}
    results.update({"most-popular": scored(popularity_ranks(pop, ds.test.targets)),
                    "search_seconds": round(search_seconds, 1), "rerank_seconds": round(rerank_seconds, 1),
                    "total_seconds": round(time.perf_counter() - start, 1)})
    print(f"\n{run_dir}/best.pt (check {checkpoint['check']}) | held-out {len(ds.test):,} windows | "
          f"shortlists ({rc.search_name()}{cache_note(from_cache, 2)}) {search_seconds:.0f}s | "
          f"reranking {rerank_seconds:.0f}s")
    print(f"{'':34}{'NDCG@10':>10}{'hits@1':>9}{'hits@5':>9}{'hits@10':>9}{f'top {rc.shortlist}':>10}")
    for name, r in results.items():
        if isinstance(r, dict):
            print(f"{name:34}{r['ndcg@10']:>10.4f}{r['hits@1']:>9.3f}{r['hits@5']:>9.3f}{r['hits@10']:>9.3f}"
                  f"{r[f'recall@{rc.shortlist}']:>10.3f}")
    print_playlist_scores(results)
    if any_length:
        results["by length: retriever + ranker"] = by_length(ranks, lengths, longest, scored)
        results["by length: retriever alone"] = by_length(retriever_ranks, lengths, longest, scored)
        print(f"\nheld-out by input length{'':4}{'n':>10}{'alone':>10}{'+ ranker':>10}{'gain':>9}")
        for label, r in results["by length: retriever + ranker"].items():
            a = results["by length: retriever alone"][label]
            print(f"  {label + (' song' if label == '1' else ' songs'):<26}{r['n']:>10,}{a['ndcg@10']:>10.4f}"
                  f"{r['ndcg@10']:>10.4f}{r['ndcg@10'] - a['ndcg@10']:>+9.4f}")
    (run_dir / eval_file(all_held_out, windows)).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train and evaluate the second-stage ranker.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, help="only this seed (default: every seed in train_seeds)")
    ap.add_argument("--evaluate", action="store_true", help="evaluate only, no training")
    ap.add_argument("--all-held-out", action="store_true", help="evaluate only, on every held-out window instead "
                    "of the retriever config's sample; saves eval_all.json (run the retriever's first)")
    ap.add_argument("--windows", choices=["full", "any_length"], help="evaluate only, on these test cases instead "
                    "of the config's windows; saves eval_any_length*.json for any_length")
    args = ap.parse_args()
    for seed in [args.seed] if args.seed is not None else load_ranker_config(args.config).train_seeds:
        if not (args.evaluate or args.all_held_out or args.windows):
            train_ranker(args.config, seed)
        evaluate_ranker(args.config, seed, args.all_held_out, args.windows)
