"""build_dataset: playlists (MPD) or listening sessions (ListenBrainz) -> the arrays every run trains and is scored on.

  1. load the playlists: from a compact store of integer arrays (recsys/mpd_store.py, recsys/lb_store.py; every
     run since the 1M scale-up) or from the raw MPD JSON slices (v1 and early runs; same result)
  2. split them: training (the retriever's playlists, and ranker_split of them for the ranker), validation and
     held-out; a ListenBrainz store brings its own split, by user
  3. the vocab: songs seen at least min_freq times in training, numbered in order of first appearance
  4. the examples (examples_from_splits): training chunks (chunks_from_arrays: a next song predicted at every
     position), windows of context_length songs and the song after them (windows_from_arrays), or test cases of
     any length (any_length_cases),
     with each case's playlist so far (histories) and the songs after its target (next_targets)
  5. song features: artist, album, duration bucket, genres; and the playlist name's words
  6. fixed random samples of the validation and held-out cases (val_max_windows, test_max_windows)

With v1's settings (configs/v1_*.toml) this reproduces v1's data.py exactly:
same vocab, windows and split. v1's quirks are config choices so those runs
keep reproducing; configs/v1_fixed.toml switches them off:
  - song_key "track_name": songs are identified by title, so different songs
    sharing a title merge ("track_uri" keeps them apart)
  - vocab_from "all": song counts include held-out playlists ("train": training only)
  - validation "held_out_prefix": the validation set is the first val_size
    held-out windows, so it is also part of the reported held-out set
    ("separate_playlists": its own playlists, never held out)
"""
import json
import os
import re
from pathlib import Path
from collections import Counter
from dataclasses import dataclass

import numpy as np

from recsys.mpd_store import is_store, load_store, playlists_from_store

DURATION_BUCKETS = 10  # song lengths are grouped into this many equal-sized buckets
NAME_WORD_MIN_COUNT = 2  # playlist-name words used in fewer training names are dropped
GENRE_MIN_ARTISTS = 5    # genres listed for fewer vocab artists are dropped
GENRES_PER_ARTIST = 5    # an artist keeps at most this many genres (most votes first)


def load_playlists(folder, max_playlists, min_playlist_len, song_key):
    """Songs of the first max_playlists playlists, identified by song_key.

    Returns (playlists, tracks, playlist_names): each playlist is a list of
    song keys; tracks maps every key to its MPD track record (track_name,
    artist_uri, album_uri, duration_ms, ...), and with song_key "track_name"
    same-titled songs share one record (the last one read); playlist_names[i]
    is playlist i's name.

    Files are read in alphabetical order, not numeric: mpd.slice.10000-10999.json
    comes before mpd.slice.2000-2999.json. That is the order v1 read them in.
    """
    playlists, tracks, playlist_names = [], {}, []
    for file_name in sorted(f for f in os.listdir(folder) if f.endswith(".json")):
        with open(os.path.join(folder, file_name), encoding="utf-8") as f:
            for playlist in json.load(f)["playlists"]:
                if len(playlist["tracks"]) >= min_playlist_len:
                    playlists.append([t[song_key] for t in playlist["tracks"]])
                    tracks.update((t[song_key], t) for t in playlist["tracks"])
                    playlist_names.append(playlist["name"])
        if len(playlists) >= max_playlists:
            break
    return playlists[:max_playlists], tracks, playlist_names[:max_playlists]


def build_vocab(playlists, min_freq):
    """List of kept song keys; a song's ID is its index in the list.

    A song is kept if it appears at least min_freq times. IDs follow the order
    songs first appear in, so the same playlists always give the same IDs.
    """
    counts = Counter(t for p in playlists for t in p)
    first_seen = dict.fromkeys(t for p in playlists for t in p)  # keeps insertion order
    return [t for t in first_seen if counts[t] >= min_freq]


def split_playlists(playlists, test_split, val_split, seed):
    """Shuffle playlists, then cut them into (train, validation, held_out).

    v1 did np.random.seed(seed) then np.random.shuffle(playlists) as its first
    random call. RandomState(seed) is that same generator without the global
    state, so it gives the identical shuffle. The input list is not modified.

    The held-out cut is v1's, so the held-out playlists are the same whatever
    val_split is; validation playlists come out of the training side.
    """
    shuffled = list(playlists)
    np.random.RandomState(seed).shuffle(shuffled)
    test_cut = int(len(shuffled) * (1 - test_split))
    val_cut = test_cut - int(len(shuffled) * val_split)
    return shuffled[:val_cut], shuffled[val_cut:test_cut], shuffled[test_cut:]


def song_feature_ids(vocab, tracks, field):
    """For each song in the vocab, the ID of its value of `field` (e.g. its artist).

    IDs are numbered in order of first appearance along the vocab. Returns
    (ids, count): ids[i] is song i's ID, count is how many distinct values.
    """
    values = [tracks[key][field] for key in vocab]
    value_to_id = {v: i for i, v in enumerate(dict.fromkeys(values))}
    return np.array([value_to_id[v] for v in values], dtype=np.int64), len(value_to_id)


def duration_buckets(vocab, tracks, n_buckets):
    """Each vocab song's length bucket, 0 (shortest) to n_buckets - 1 (longest).

    Cut points are quantiles of the vocab songs' durations, so each bucket holds
    about 1/n_buckets of the songs (here ~2:50, 3:10, ... 5:04 for 10 buckets).
    Returns (ids, count) like song_feature_ids.
    """
    return buckets_from_durations([tracks[key]["duration_ms"] for key in vocab], n_buckets)


def buckets_from_durations(durations_ms, n_buckets):
    """duration_buckets for an array of durations (one per vocab song)."""
    ms = np.asarray(durations_ms, dtype=np.float64)
    cuts = np.quantile(ms, np.linspace(0, 1, n_buckets + 1)[1:-1])
    return np.searchsorted(cuts, ms, side="right").astype(np.int64), n_buckets


def buckets_with_unknown(durations_ms, n_buckets):
    """buckets_from_durations over the known lengths only, plus one more bucket (n_buckets) for unknown
    lengths (0): unknowns would otherwise crowd the shortest bucket and move every cut."""
    ms = np.asarray(durations_ms, dtype=np.float64)
    known = ms > 0
    out = np.full(len(ms), n_buckets, dtype=np.int64)
    if known.any():
        cuts = np.quantile(ms[known], np.linspace(0, 1, n_buckets + 1)[1:-1])
        out[known] = np.searchsorted(cuts, ms[known], side="right")
    return out, n_buckets + 1


def name_words(name):
    """Lowercased words of a playlist name: "Old Country " -> ["old", "country"]."""
    return re.findall(r"\w+", name.lower())


def build_word_vocab(names, min_count):
    """Words used in at least min_count of the names, in order of first appearance.
    Word i gets ID i + 1: ID 0 is padding."""
    counts = Counter(w for n in names for w in set(name_words(n)))
    first_seen = dict.fromkeys(w for n in names for w in name_words(n))
    return [w for w in first_seen if counts[w] >= min_count]


def encode_names(names, word_to_id):
    """(len(names), width) array of word IDs, one row per name, padded with 0.

    Unknown words are dropped, so a name with no known words is all padding.
    width is the longest name's known-word count (at least 1).
    """
    ids = [[word_to_id[w] for w in name_words(n) if w in word_to_id] for n in names]
    out = np.zeros((len(ids), max(1, max(map(len, ids), default=0))), dtype=np.int64)
    for row, word_ids in enumerate(ids):
        out[row, :len(word_ids)] = word_ids
    return out


def load_artist_genres(path):
    """{artist_uri: [genre names, most votes first]} from a genres JSONL file
    (written by scripts/fetch_genres.py or scripts/genres_from_dump.py).
    Ties in votes are in alphabetical order, as the scripts write them."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["artist_uri"]: [g["name"] for g in r["genres"]] for r in rows}


def build_genre_vocab(artist_genres, artist_uris, min_artists):
    """Genres listed for at least min_artists of the given artists, most widely
    used first (ties alphabetical). Genre i gets ID i + 1: ID 0 is padding."""
    counts = Counter(g for uri in artist_uris for g in artist_genres.get(uri, []))
    return sorted((g for g, n in counts.items() if n >= min_artists), key=lambda g: (-counts[g], g))


def artist_genre_ids(artist_genres, artist_uris, genre_to_id, per_artist):
    """(len(artist_uris), per_artist) array of genre IDs per artist, padded with 0.

    Rare genres (not in genre_to_id) are dropped first, then each artist keeps
    its per_artist most-voted remaining genres, so a common genre is never
    crowded out by rare ones. Artists with no genres left are all padding.
    """
    out = np.zeros((len(artist_uris), per_artist), dtype=np.int64)
    for row, uri in enumerate(artist_uris):
        kept = [genre_to_id[g] for g in artist_genres.get(uri, []) if g in genre_to_id][:per_artist]
        out[row, :len(kept)] = kept
    return out


@dataclass
class Cases:
    """One split's cases (validation, held-out, the ranker's training or validation): each case is a playlist so
    far and the song that comes next. Row i of every array is case i."""
    context: np.ndarray    # (n, context_length) the songs right before each target, which the ranker reads
                           # (any-length cases: padded with 0 after the real songs; the same array as inputs)
    targets: np.ndarray    # (n,) the song after them
    names: np.ndarray      # (n, width) word IDs of the case's playlist name (0 = padding)
    inputs: np.ndarray     # (n, input_length) what the retriever reads: the context and the songs before it, up to
                           # input_length, padded with 0 after the real songs (window_inputs); with input_length =
                           # context_length, the same array as context
    lengths: np.ndarray    # (n,) how many songs of each row of inputs are real
    histories: tuple       # (songs, begin, end): case i's playlist so far is songs[begin[i]:end[i]], so its target
                           # is songs[end[i]] (window_histories); the ranker's whole-playlist features read these
    offsets: np.ndarray    # where each playlist starts in histories' songs, plus the end: where a case's playlist
                           # stops, for the songs after its target (next_targets, last_positions)

    def __len__(self):
        return len(self.targets)

    def take(self, rows):
        """These cases at rows only (an index array or a slice), in that order."""
        songs, begin, end = self.histories
        context = self.context[rows]
        inputs = context if self.inputs is self.context else self.inputs[rows]
        return Cases(context, self.targets[rows], self.names[rows], inputs, self.lengths[rows],
                     (songs, begin[rows], end[rows]), self.offsets)


@dataclass
class Examples:
    """The retriever's training examples of one kind (Dataset.windows or Dataset.chunks). Row i of every array is
    example i."""
    inputs: np.ndarray     # (n, length) song IDs (chunks: padded with 0 after the real songs)
    targets: np.ndarray    # windows: (n,) the song after each; chunks: (n, length) the song after each input
                           # position, -100 = padding
    names: np.ndarray      # (n, width) word IDs of the example's playlist name (0 = padding)
    starts: np.ndarray = None  # chunks: (n,) where each chunk's first song is in Dataset.fit_songs: its songs and
                               # the ones after it, for training on the next several songs (chunk_targets)

    def __len__(self):
        return len(self.targets)


@dataclass
class Dataset:
    vocab: list           # vocab[i] is the key (title or URI) of song i
    names: list           # names[i] is the track name of song i, for display
    song_features: dict   # {"artist": (ids, count), ...}: per-song feature IDs, see song_feature_ids
    artist_uris: list     # artist_uris[a] is the Spotify URI of artist ID a
    artist_names: list    # artist_names[a] is its name, for display
    name_words: list      # name_words[i] is the word with ID i + 1 (0 is padding)
    # The retriever's playlists (the training playlists it trains on; the ranker's playlists are kept out,
    # data.split_off_ranker), which the code calls "fit" (fit_songs, fit_idx):
    windows: Examples     # windows of context_length songs and the song after each (the last-position
                          # objective); inputs and names None with the every-position objective, which trains on
                          # chunks instead (see last_position_inputs_needed); targets kept for the most-popular
                          # baseline
    chunks: Examples      # every-position training chunks (chunks_from_arrays), with their starts
    fit_songs: np.ndarray    # those playlists concatenated: vocab IDs, -1 = outside the vocab;
    fit_offsets: np.ndarray  # where each playlist starts in fit_songs, plus the end
    val: Cases            # validation: picks the retriever's best check (a fixed sample of val_max_windows)
    test: Cases           # held-out: the final numbers (a fixed sample of test_max_windows)
    rank: Cases           # the ranker's training cases, from the ranker's playlists (data.ranker_split), which
                          # the retriever never trains on
    rval: Cases           # the ranker's validation cases: validation cases outside val's sample
                          # (ranker_validation_keep), so the cases that picked the retriever's checkpoint don't
                          # also judge the ranker
    genre_names: list = None        # genre_names[i] is the genre with ID i + 1 (0 is padding)
    song_genres: np.ndarray = None  # (vocab_size, GENRES_PER_ARTIST) genre IDs of each song's artist
    song_duration_ms: np.ndarray = None  # (vocab_size,) each song's length in milliseconds


def last_position_inputs_needed(cfg):
    """False when the config trains with the every-position objective: then the last-position
    training windows' inputs and names (2.6 GB at 1M) are never read, so they aren't kept.
    Their targets are kept: the most-popular baseline counts them."""
    return cfg.train is None or cfg.train.objective != "every_position"


def build_dataset(cfg):
    d = cfg.data
    # Checked here, before the slow part, not when the config loads: configs are also loaded where the data
    # isn't (CI, a ranker reading its retriever's settings).
    if "genre" in cfg.model.features and not Path(d.genres_file).is_file():
        raise FileNotFoundError(f"the genre feature needs genres_file {d.genres_file!r}, which doesn't exist")
    if is_store(d.folder) and d.song_key == "track_uri":
        return build_dataset_from_store(cfg)  # integer arrays all the way; same result
    if is_store(d.folder):  # compact store from recsys.mpd_store, else raw MPD JSON slices
        playlists, tracks, playlist_names = playlists_from_store(load_store(d.folder), d.max_playlists,
                                                                 d.min_playlist_len, d.song_key)
    else:
        playlists, tracks, playlist_names = load_playlists(d.folder, d.max_playlists,
                                                           d.min_playlist_len, d.song_key)
    # Split playlist indices, so playlists and their names stay paired. Same shuffle
    # as splitting the playlists themselves: it only depends on the seed and length.
    train_idx, val_idx, held_out_idx = split_playlists(list(range(len(playlists))),
                                                       d.test_split, d.val_split, cfg.data_seed)
    train = [playlists[i] for i in train_idx]
    vocab = build_vocab(playlists if d.vocab_from == "all" else train, d.min_freq)
    track_to_id = {t: i for i, t in enumerate(vocab)}

    # Playlist names: word vocab from training names only; each window gets its playlist's words.
    words = build_word_vocab([playlist_names[i] for i in train_idx], NAME_WORD_MIN_COUNT)
    encoded = encode_names(playlist_names, {w: i + 1 for i, w in enumerate(words)})

    fit_idx, rank_idx = split_off_ranker(train_idx, d.ranker_split)
    split = lambda idx: (*playlist_arrays([playlists[i] for i in idx], track_to_id), idx)
    examples = examples_from_splits(cfg, encoded, split(fit_idx), split(rank_idx), split(val_idx),
                                    split(held_out_idx))

    song_features = {"artist": song_feature_ids(vocab, tracks, "artist_uri"),
                     "album": song_feature_ids(vocab, tracks, "album_uri"),
                     "duration": duration_buckets(vocab, tracks, DURATION_BUCKETS)}
    artist_uris = list(dict.fromkeys(tracks[k]["artist_uri"] for k in vocab))  # same order as artist IDs
    artist_name = {tracks[k]["artist_uri"]: tracks[k]["artist_name"] for k in vocab}

    # Genres (only when used: needs the fetched genres file). Each song gets its artist's genres.
    genre_names = song_genres = None
    if "genre" in cfg.model.features:
        genre_names, song_genres = song_genre_ids(d.genres_file, artist_uris, song_features["artist"][0])

    return Dataset(vocab=vocab, names=[tracks[k]["track_name"] for k in vocab],
                   song_features=song_features, artist_uris=artist_uris,
                   artist_names=[artist_name[u] for u in artist_uris], name_words=words,
                   genre_names=genre_names, song_genres=song_genres,
                   song_duration_ms=np.array([tracks[k]["duration_ms"] for k in vocab], dtype=np.int64),
                   **examples)


def examples_from_splits(cfg, encoded, fit, rank, val, held_out):
    """The Dataset fields both builders share: the retriever's training chunks (and windows), the ranker's,
    validation and held-out cases with their inputs and histories, and the fixed samples of validation and
    held-out. Each split is (songs, offsets, idx): its playlists as vocab IDs, -1 = outside the vocab, with where
    each starts (playlist_arrays), and their rows in encoded (every kept playlist's name word IDs)."""
    d = cfg.data
    (fit_songs, fit_offsets, fit_idx), (rank_songs, rank_offsets, rank_idx) = fit, rank
    (val_songs, val_offsets, val_idx), (test_songs, test_offsets, held_out_idx) = val, held_out

    def cases(songs, offsets):  # (X, Y, playlist, histories): full windows or any-length cases
        if d.windows == "any_length":
            return any_length_cases(songs, offsets, d.input_length)
        X, Y, P = windows_from_arrays(songs, offsets, d.context_length)
        return X, Y, P, window_histories(songs, offsets, d.context_length)

    if last_position_inputs_needed(cfg):
        X_train, Y_train, P_train = windows_from_arrays(fit_songs, fit_offsets, d.context_length)
        N_train = encoded[fit_idx][P_train]
    else:  # only the windows' targets, which the most-popular baseline counts
        X_train = N_train = None
        Y_train = fit_songs[window_starts(fit_songs, fit_offsets, d.context_length)[0] + d.context_length]
    Xc_train, Yc_train, Pc_train, Gc_train = chunks_from_arrays(fit_songs, fit_offsets, d.input_length,
                                                                with_starts=True)
    X_rank, Y_rank, P_rank, H_rank = cases(rank_songs, rank_offsets)
    X_test, Y_test, P_test, H_test = cases(test_songs, test_offsets)
    N_test = encoded[held_out_idx][P_test]
    if d.validation == "held_out_prefix":
        X_val, Y_val, N_val = X_test[:d.val_size], Y_test[:d.val_size], N_test[:d.val_size]
        H_val = keep_histories(H_test, np.arange(len(X_val)))
        val_offsets = test_offsets
    else:
        X_val, Y_val, P_val, H_val = cases(val_songs, val_offsets)
        N_val = encoded[val_idx][P_val]

    # The ranker's validation cases are the ones outside the retriever's validation sample.
    keep = validation_keep(len(X_val), d.val_max_windows, cfg.data_seed)
    rkeep = ranker_validation_keep(len(X_val), d.val_max_windows, cfg.data_seed)
    X_rval, Y_rval, N_rval, H_rval = X_val[rkeep], Y_val[rkeep], N_val[rkeep], keep_histories(H_val, rkeep)
    if keep is not None:  # early stopping checks only a fixed sample, so each check costs less
        X_val, Y_val, N_val, H_val = X_val[keep], Y_val[keep], N_val[keep], keep_histories(H_val, keep)
    X_test, Y_test, N_test, H_test = sample_held_out(X_test, Y_test, N_test, H_test, d.test_max_windows,
                                                     cfg.data_seed)

    def cases_with_inputs(X, Y, N, H, offsets):
        """Cases, with the retriever's inputs: any-length cases' inputs are X itself (one array, not a copy:
        ~1.4 GB at 1M) with lengths from their histories; otherwise window_inputs."""
        if d.windows == "any_length":
            inputs, lengths = X, inputs_from_histories(H, d.input_length)[1]
        else:
            inputs, lengths = window_inputs(X, H, d.input_length)
        return Cases(X, Y, N, inputs, lengths, H, offsets)

    return dict(windows=Examples(X_train, Y_train, N_train),
                chunks=Examples(Xc_train, Yc_train, encoded[fit_idx][Pc_train], Gc_train),
                fit_songs=fit_songs, fit_offsets=fit_offsets,
                val=cases_with_inputs(X_val, Y_val, N_val, H_val, val_offsets),
                test=cases_with_inputs(X_test, Y_test, N_test, H_test, test_offsets),
                rank=cases_with_inputs(X_rank, Y_rank, encoded[rank_idx][P_rank], H_rank, rank_offsets),
                rval=cases_with_inputs(X_rval, Y_rval, N_rval, H_rval, val_offsets))


def validation_keep(n, max_windows, seed):
    """Indices of a fixed random sample of max_windows out of n validation (or held-out) cases, in the
    original order, or None to keep all (max_windows 0, or n <= max_windows)."""
    if not max_windows or n <= max_windows:
        return None
    return np.sort(np.random.RandomState(seed).choice(n, max_windows, replace=False))


def ranker_validation_keep(n, max_windows, seed):
    """Indices of validation windows outside the retriever's sample (validation_keep): a fixed
    random sample of at most max_windows of them, in the original order (none if the retriever
    uses every validation window). The ranker validates on these, so the windows that picked the
    retriever's checkpoint don't also judge the ranker."""
    keep = validation_keep(n, max_windows, seed)
    if keep is None:
        return np.zeros(0, dtype=np.int64)
    other = np.setdiff1d(np.arange(n), keep)
    if len(other) <= max_windows:
        return other
    return np.sort(np.random.RandomState(seed + 1).choice(other, max_windows, replace=False))


def sample_held_out(X, Y, N, histories, max_windows, seed):
    """At most max_windows held-out windows (0 = all): a fixed random sample in the original order
    (the same rule as validation_keep). Each window is still ranked against every song, so the
    scores stay unbiased; a 200,000-window sample is within ~0.001 NDCG@10 of all windows at 200k."""
    keep = validation_keep(len(X), max_windows, seed)
    if keep is None:
        return X, Y, N, histories
    return X[keep], Y[keep], N[keep], keep_histories(histories, keep)


def playlist_arrays(playlists, track_to_id):
    """(songs, offsets) for playlists given as lists of song keys: their vocab IDs concatenated
    (-1 = outside the vocab), and where each playlist starts, plus the end."""
    songs = np.array([track_to_id.get(t, -1) for p in playlists for t in p], dtype=np.int64)
    return songs, np.concatenate([[0], np.cumsum([len(p) for p in playlists])]).astype(np.int64)


def window_histories(songs, offsets, context_length):
    """(songs, begin, end) for the windows windows_from_arrays cuts from these playlists, in the
    same order: window w's playlist up to and including its context songs is songs[begin[w]:end[w]],
    so songs[end[w] - context_length:end[w]] is its context."""
    _, _, playlist, start = windows_from_arrays(songs, offsets, context_length, with_starts=True)
    return songs, offsets[playlist], start + context_length


def window_inputs(X, histories, input_length):
    """(inputs, lengths): the retriever's input for each window X (n, context_length) with
    window_histories histories (inputs_from_histories). With input_length equal to the window's
    length, the inputs are X itself."""
    if input_length == X.shape[1]:
        return X, np.full(len(X), input_length, dtype=np.int64)
    return inputs_from_histories(histories, input_length)


def inputs_from_histories(histories, input_length):
    """(inputs, lengths) for windows or cases whose playlist so far is songs[begin:end]: the songs
    before each one's target, up to input_length of them, never reaching past the playlist's start
    or back over a song outside the vocab (as training chunks don't); left-aligned, padded with 0
    after the real songs (with causal attention no real song sees the padding). lengths (n,)
    counts the real songs."""
    songs, begin, end = histories
    last_unknown = np.maximum.accumulate(np.where(songs < 0, np.arange(len(songs)), -1))
    start = np.maximum(np.maximum(begin, last_unknown[end - 1] + 1), end - input_length)
    idx = start[:, None] + np.arange(input_length)
    inputs = np.where(idx < end[:, None], songs[np.minimum(idx, len(songs) - 1)], 0)
    return inputs.astype(np.int64), (end - start).astype(np.int64)


def any_length_cases(songs, offsets, input_length):
    """Test cases of any length (windows = "any_length"): every vocab song that has a vocab song
    right before it in the same playlist, read from up to input_length songs before it
    (inputs_from_histories). Returns (inputs (n, input_length) padded with 0, targets (n,),
    playlist (n,), histories), in playlist order; the cases with input_length songs are exactly
    windows_from_arrays' windows of that length, in the same order."""
    playlist = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    t = np.arange(1, len(songs))
    t = t[(songs[t] >= 0) & (songs[t - 1] >= 0) & (playlist[t] == playlist[t - 1])]  # target positions
    histories = (songs, offsets[playlist[t]], t)
    inputs, _ = inputs_from_histories(histories, input_length)
    return inputs, songs[t], playlist[t], histories


def keep_histories(histories, keep):
    """window_histories for the windows at indices keep only."""
    songs, begin, end = histories
    return songs, begin[keep], end[keep]


def split_off_ranker(train_idx, fraction):
    """(retriever playlists, ranker playlists): the last `fraction` of the (already
    shuffled) training playlists are kept for the second-stage ranker. The vocab and
    everything else are still built from all training playlists, so the held-out
    windows are the same with or without the split."""
    cut = len(train_idx) - int(len(train_idx) * fraction)
    return train_idx[:cut], train_idx[cut:]


def song_genre_ids(genres_file, artist_uris, song_artist):
    """(genre_names, song_genres): the genre vocabulary and each song's artist's genre IDs."""
    artist_genres = load_artist_genres(genres_file)
    missing = [u for u in artist_uris if u not in artist_genres]
    if missing:
        raise ValueError(f"{len(missing):,} vocab artists are missing from {genres_file}; fetch them first")
    genre_names = build_genre_vocab(artist_genres, artist_uris, GENRE_MIN_ARTISTS)
    per_artist = artist_genre_ids(artist_genres, artist_uris,
                                  {g: i + 1 for i, g in enumerate(genre_names)}, GENRES_PER_ARTIST)
    return genre_names, per_artist[song_artist]


# --- the same dataset, built from a store's integer arrays (scales to the full MPD) ---

def first_appearance_ids(values):
    """(unique values in order of first appearance, each value's index in that order):
    the array version of dict.fromkeys, as used for vocab, artist and album IDs."""
    unique, first, inverse = np.unique(values, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    position = np.empty(len(order), dtype=np.int64)
    position[order] = np.arange(len(order))
    return unique[order], position[inverse.reshape(-1)]


def concat_playlists(store, playlist_ids):
    """(track IDs of the given store playlists, concatenated; start offset of each, plus the end)."""
    starts, ends = store.playlist_offsets[playlist_ids], store.playlist_offsets[np.asarray(playlist_ids) + 1]
    lengths = ends - starts
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    positions = np.repeat(starts - offsets[:-1], lengths) + np.arange(offsets[-1])
    return np.asarray(store.playlist_tracks[positions], dtype=np.int64), offsets


def window_starts(songs, offsets, context_length):
    """(start, playlist) of every window windows_from_arrays cuts: the index in songs of its first song, and
    its playlist."""
    L, n = context_length, len(songs)
    playlist = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    end = offsets[1:][playlist]
    unknown_before = np.concatenate([[0], np.cumsum(songs < 0)])  # unknown songs before each position
    start = np.arange(n)
    start = start[start + L < end]  # room for L inputs and a target in the same playlist
    start = start[unknown_before[start + L + 1] - unknown_before[start] == 0]
    return start, playlist[start]


def windows_from_arrays(songs, offsets, context_length, with_starts=False):
    """Slide a window along each playlist: X = context_length songs, Y = the next one. Playlists are
    concatenated vocab IDs (-1 = outside the vocab) with offsets (playlist_arrays). Windows touching a song
    outside the vocab (in the input or as the target) are skipped, so every window is a true run of
    consecutive songs. Returns (X, Y, P), P[w] = window w's playlist; with_starts also each window's first
    song's index in songs."""
    L = context_length
    start, playlist = window_starts(songs, offsets, L)
    X = songs[start[:, None] + np.arange(L)].reshape(-1, L)
    if with_starts:
        return X, songs[start + L], playlist, start
    return X, songs[start + L], playlist


def chunks_from_arrays(songs, offsets, context_length, with_starts=False):
    """Training examples for the every-position objective, from playlists as concatenated vocab IDs (-1 =
    outside the vocab) with offsets. Each playlist is split at songs outside the vocab; each run of vocab songs
    is cut into chunks of up to context_length + 1 songs, consecutive chunks sharing one song, so every
    transition (song -> next song) appears exactly once. A chunk of k songs gives k - 1 predictions: inputs are
    its first k - 1 songs, targets its last k - 1 (target t is the song after input t).

    Returns (inputs, targets, P), each row one chunk: inputs (n, context_length) padded with 0, targets padded
    with -100 (which the loss ignores), P[c] = chunk c's playlist. Padding sits after the real songs, so with
    causal attention no real position can see it. with_starts: also each chunk's first song's index in songs
    (its songs follow it one by one)."""
    L, n = context_length, len(songs)
    playlist = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    pos = np.arange(n - 1)
    # A transition (song at g -> song at g + 1) is usable if both are vocab songs of one playlist.
    usable = (songs[:-1] >= 0) & (songs[1:] >= 0) & (playlist[:-1] == playlist[1:])
    g = pos[usable]
    run_start = np.ones(len(g), dtype=bool)
    run_start[1:] = g[1:] != g[:-1] + 1  # a run of consecutive transitions breaks at a gap
    run = np.cumsum(run_start) - 1
    k = np.arange(len(g)) - np.flatnonzero(run_start)[run]  # transition's index within its run
    run_length = np.bincount(run)
    chunk_offset = np.concatenate([[0], np.cumsum((run_length + L - 1) // L)])
    chunk = chunk_offset[run] + k // L
    n_chunks = int(chunk_offset[-1])
    inputs = np.zeros((n_chunks, L), dtype=np.int64)
    targets = np.full((n_chunks, L), -100, dtype=np.int64)
    inputs[chunk, k % L] = songs[g]
    targets[chunk, k % L] = songs[g + 1]
    chunk_playlist = np.zeros(n_chunks, dtype=np.int64)
    chunk_playlist[chunk] = playlist[g]
    if with_starts:
        starts = np.zeros(n_chunks, dtype=np.int64)
        first = k % L == 0
        starts[chunk[first]] = g[first]
        return inputs, targets, chunk_playlist, starts
    return inputs, targets, chunk_playlist


def playlist_stops(histories, offsets):
    """(cases,) where each case's playlist ends in its songs array (histories: (songs, begin, end); offsets:
    where each playlist starts in songs, plus the end)."""
    _, begin, _ = histories
    return offsets[np.searchsorted(offsets, begin, side="right")]


def drop_repeats(T, missing=-1):
    """Set every song in T (rows, n) that already appeared earlier in its row to missing, in place, and return T:
    a song a playlist repeats counts once, at its nearest place."""
    for d in range(1, T.shape[1]):
        T[(T[:, d:d + 1] == T[:, :d]).any(axis=1) & (T[:, d] != missing), d] = missing
    return T


def next_targets(histories, offsets, n):
    """(cases, n) int32: each case's target and the songs after it in its playlist (column d: d songs after the
    target), -1 past the playlist's end, outside the vocab, or for a song already in an earlier column
    (drop_repeats). Column 0 is the target itself. Built a column at a time (~10M cases at 1M)."""
    songs, _, end = histories
    stop = playlist_stops(histories, offsets)
    out = np.empty((len(end), n), dtype=np.int32)
    for d in range(n):
        idx = end + d
        found = songs[np.minimum(idx, len(songs) - 1)]
        out[:, d] = np.where((idx < stop) & (found >= 0), found, -1)
    return drop_repeats(out)


def case_targets(Y, histories, offsets, n):
    """The cases' n target songs (next_targets); with n = 1 just Y (cases, 1), needing no offsets."""
    if n == 1:
        return np.asarray(Y)[:, None]
    T = next_targets(histories, offsets, n)
    assert np.array_equal(T[:, 0], Y), "the histories don't match the cases' targets"
    return T


def drop_input_targets(T, X, lengths, chunk=100000):
    """T with every target after the first that is one of its case's input songs (X (cases, L), the first
    lengths real) set to -1, in place: such a song is never recommended (input songs are left out), so it
    can't count as found. The first target (the next song) keeps the old evaluation's rule."""
    real = np.arange(X.shape[1])[None, :] < lengths[:, None]
    for i in range(0, len(T), chunk):
        hit = ((T[i:i + chunk, 1:, None] == X[i:i + chunk, None, :]) & real[i:i + chunk, None, :]).any(axis=-1)
        T[i:i + chunk, 1:][hit] = -1
    return T


def chunk_targets(songs, offsets, starts, width):
    """(chunks, width) the songs after each training chunk's first song (starts: its index in songs; column j:
    j + 1 songs after it), -100 past the playlist's end or outside the vocab. Columns 0..L-1 hold the chunk's
    own next-song targets wherever it has real positions; the rest are the songs after its last position."""
    stop = offsets[np.searchsorted(offsets, starts, side="right")]
    idx = starts[:, None] + 1 + np.arange(width)
    found = songs[np.minimum(idx, len(songs) - 1)]
    return np.where((idx < stop[:, None]) & (found >= 0), found, -100)


def last_positions(songs, offsets, n_songs):
    """(keys, last) for every (playlist, vocab song) pair of a split: keys playlist * n_songs + song, sorted, and
    the index in songs of that song's last appearance in that playlist. A song is "later in the playlist" for a
    case if its last appearance is at or after the case's target (metrics.later_precision): one entry per pair,
    where listing each case's later songs would grow with the square of playlist length (~340M at 1M)."""
    playlist = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    pos = np.flatnonzero(songs >= 0)
    keys = playlist[pos].astype(np.int64) * n_songs + songs[pos]
    order = np.lexsort((pos, keys))  # by key, then position
    keys, pos = keys[order], pos[order]
    last = np.ones(len(keys), dtype=bool)  # a pair's last entry: where the next key differs (and the very last)
    last[:-1] = keys[1:] != keys[:-1]
    return keys[last], pos[last]


def case_playlists(histories, offsets):
    """(cases,) each case's playlist: its index among the split's playlists (offsets)."""
    _, begin, _ = histories
    return np.searchsorted(offsets, begin, side="right") - 1


def build_dataset_from_store(cfg):
    """build_dataset for a store with track-URI song keys, without per-track Python objects.
    Gives the same Dataset as reading the same playlists from the JSON slices.

    A ListenBrainz store (recsys.lb_store: it has playlist_split.npy) brings its own split: its sessions are
    split by user (retriever / ranker / validation / held-out), since the store's catalog was chosen from its
    training users, so test_split, val_split and ranker_split don't apply. Its unknown song lengths (0) get a
    duration bucket of their own (MPD stores keep the plain buckets, so MPD models are unchanged)."""
    d = cfg.data
    store = load_store(d.folder)
    lengths = np.diff(store.playlist_offsets)
    kept = np.flatnonzero(lengths >= d.min_playlist_len)[:d.max_playlists]
    split_file = Path(d.folder) / "playlist_split.npy"
    by_user = split_file.exists()
    if by_user:  # 0 retriever, 1 ranker, 2 validation, 3 held-out (recsys.lb_store)
        side = np.load(split_file)[kept]
        fit_idx, rank_idx, val_idx, held_out_idx = (np.flatnonzero(side == s).astype(np.int64) for s in range(4))
        train_idx = np.sort(np.concatenate([fit_idx, rank_idx]))
    else:
        train_idx, val_idx, held_out_idx = (np.array(i, dtype=np.int64) for i in split_playlists(
            list(range(len(kept))), d.test_split, d.val_split, cfg.data_seed))
        fit_idx, rank_idx = split_off_ranker(train_idx, d.ranker_split)

    counted, _ = concat_playlists(store, kept if d.vocab_from == "all" else kept[train_idx])
    counts = np.bincount(counted, minlength=len(store.track_uris))
    in_order, _ = first_appearance_ids(counted)
    vocab_tracks = in_order[counts[in_order] >= d.min_freq]  # store track ID of each vocab song
    to_vocab = np.full(len(store.track_uris), -1, dtype=np.int64)
    to_vocab[vocab_tracks] = np.arange(len(vocab_tracks))

    names_kept = [store.playlist_names[i] for i in kept]
    words = build_word_vocab([names_kept[i] for i in train_idx], NAME_WORD_MIN_COUNT)
    encoded = encode_names(names_kept, {w: i + 1 for i, w in enumerate(words)})

    def split_arrays(idx):
        tracks, offsets = concat_playlists(store, kept[idx])
        return to_vocab[tracks], offsets, idx
    examples = examples_from_splits(cfg, encoded, split_arrays(fit_idx), split_arrays(rank_idx),
                                    split_arrays(val_idx), split_arrays(held_out_idx))

    artists, song_artist = first_appearance_ids(store.track_artist[vocab_tracks])
    albums, song_album = first_appearance_ids(store.track_album[vocab_tracks])
    song_features = {"artist": (song_artist, len(artists)), "album": (song_album, len(albums)),
                     "duration": (buckets_with_unknown if by_user else buckets_from_durations)(
                         store.track_duration_ms[vocab_tracks], DURATION_BUCKETS)}
    artist_uris = [store.artist_uris[a] for a in artists]
    genre_names = song_genres = None
    if "genre" in cfg.model.features:
        genre_names, song_genres = song_genre_ids(d.genres_file, artist_uris, song_artist)
    return Dataset(vocab=[store.track_uris[j] for j in vocab_tracks],
                   names=[store.track_names[j] for j in vocab_tracks],
                   song_features=song_features, artist_uris=artist_uris,
                   artist_names=[store.artist_names[a] for a in artists], name_words=words,
                   genre_names=genre_names, song_genres=song_genres,
                   song_duration_ms=np.asarray(store.track_duration_ms[vocab_tracks], dtype=np.int64),
                   **examples)


if __name__ == "__main__":
    import argparse
    from recsys.config import load_config

    ap = argparse.ArgumentParser(description="Build the dataset and print its sizes.")
    ap.add_argument("--config", required=True)
    ds = build_dataset(load_config(ap.parse_args().config))
    print(f"songs {len(ds.vocab):,} | train {len(ds.windows):,} | "
          f"validation {len(ds.val):,} | held-out {len(ds.test):,}")
