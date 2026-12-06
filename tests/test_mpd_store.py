import dataclasses
import json

import numpy as np

from recsys.config import Config, DataConfig, ModelConfig
from recsys.data import (any_length_cases, build_dataset, chunks_from_arrays, first_appearance_ids, load_playlists,
                         windows_from_arrays)
from recsys.mpd_store import build_store, is_store, load_store, playlists_from_store
from reference_examples import make_chunks, make_windows


def track(title, uri=None, artist="X", album="Y", ms=200_000):
    return {"pos": 0, "track_name": title, "track_uri": uri or f"spotify:track:{title}",
            "artist_name": artist, "artist_uri": f"artist:{artist}", "album_name": album,
            "album_uri": f"album:{album}", "duration_ms": ms}


def write_slice(folder, name, playlists, first_pid):
    body = {"playlists": [{"name": n, "pid": first_pid + i, "tracks": ts} for i, (n, ts) in enumerate(playlists)]}
    (folder / name).write_text(json.dumps(body))


def make_raw(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    # Alphabetical order puts "10-11" before "2-3": that's the order playlists are stored in.
    write_slice(raw, "mpd.slice.2-3.json",
                [("third", [track("c"), track("a"), track("d", artist="Z", album="W")])], 2)
    write_slice(raw, "mpd.slice.10-11.json",
                [("first", [track("a"), track("b"), track("a"), track("b")]),
                 ("second", [track("Home", uri="uri:h1"), track("Home", uri="uri:h2", artist="Q"),
                             track("b"), track("c")])], 10)
    return raw


def test_store_layout(tmp_path):
    meta = build_store(make_raw(tmp_path), tmp_path / "store")
    s = load_store(tmp_path / "store")
    assert is_store(tmp_path / "store") and not (tmp_path / "store.tmp").exists()
    assert s.playlist_names == ["first", "second", "third"]
    np.testing.assert_array_equal(s.playlist_pids, [10, 11, 2])
    # tracks numbered by first appearance: a=0, b=1, h1=2, h2=3, c=4, d=5
    assert s.track_uris == ["spotify:track:a", "spotify:track:b", "uri:h1", "uri:h2", "spotify:track:c", "spotify:track:d"]
    np.testing.assert_array_equal(s.playlist_offsets, [0, 4, 8, 11])
    np.testing.assert_array_equal(s.playlist(0), [0, 1, 0, 1])
    np.testing.assert_array_equal(s.playlist(2), [4, 0, 5])
    assert [s.artist_uris[a] for a in s.track_artist] == ["artist:X", "artist:X", "artist:X", "artist:Q", "artist:X", "artist:Z"]
    assert s.album_names[s.track_album[5]] == "W"
    assert meta["playlists"] == 3 and meta["track_entries"] == 11 and meta["tracks"] == 6
    assert meta["tracks_with_conflicting_metadata"] == 0


def test_conflicting_metadata_is_counted(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_slice(raw, "mpd.slice.0-1.json", [("p", [track("a", ms=1000), track("a", ms=2000), track("b")])], 0)
    assert build_store(raw, tmp_path / "store")["tracks_with_conflicting_metadata"] == 1


def test_store_gives_exactly_what_the_json_loader_gives(tmp_path):
    raw = make_raw(tmp_path)
    build_store(raw, tmp_path / "store")
    s = load_store(tmp_path / "store")
    fields = ["track_uri", "track_name", "artist_uri", "artist_name", "album_uri", "duration_ms"]
    for song_key in ("track_uri", "track_name"):
        for max_playlists, min_len in [(10, 4), (10, 3), (2, 3)]:  # 2 = a whole slice, as with 5,000
            from_json = load_playlists(raw, max_playlists, min_len, song_key)
            from_store = playlists_from_store(s, max_playlists, min_len, song_key)
            assert from_store[0] == from_json[0] and from_store[2] == from_json[2]
            assert {k: {f: v[f] for f in fields} for k, v in from_store[1].items()} == \
                   {k: {f: v[f] for f in fields} for k, v in from_json[1].items()}


# --- datasets built from the store's arrays equal those built from the JSON ---

def random_mpd(tmp_path, n_playlists=120, seed=0):
    rng = np.random.RandomState(seed)
    raw = tmp_path / "raw"
    raw.mkdir()
    songs = [(f"s{i}", f"a{i % 9}", f"al{i % 13}", int(rng.randint(60, 400)) * 1000) for i in range(60)]
    for f in range(3):
        playlists = []
        for _ in range(n_playlists // 3):
            n = rng.randint(2, 25)
            ids = rng.zipf(1.6, n) % 60  # some songs common, many rare
            playlists.append((f"{rng.choice(['chill', 'gym', 'rap', 'Party mix', 'x'])} {rng.randint(3)}",
                              [track(songs[i][0], artist=songs[i][1], album=songs[i][2], ms=songs[i][3]) for i in ids]))
        write_slice(raw, f"mpd.slice.{f}.json", playlists, f * 1000)
    with open(tmp_path / "genres.jsonl", "w") as g:
        for a in range(9):
            names = ["rock"] * (a % 2) + ["pop"] * (a % 3 > 0) + [f"rare{a}"]
            g.write(json.dumps({"artist_uri": f"artist:a{a}", "artist_name": f"a{a}", "mbids": ["m"],
                                "genres": [{"name": n, "count": 1} for n in names]}) + "\n")
    return raw


def config(folder, genres, max_playlists=1000, validation="separate_playlists", val_split=0.1, val_size=0,
           val_max_windows=0, ranker_split=0.0, input_length=3, test_max_windows=0, windows="full"):
    data = DataConfig(folder=str(folder), max_playlists=max_playlists, min_playlist_len=4, min_freq=2,
                      song_key="track_uri", vocab_from="train", context_length=3, input_length=input_length,
                      test_split=0.1,
                      validation=validation, val_size=val_size, val_split=val_split, genres_file=str(genres),
                      val_max_windows=val_max_windows, ranker_split=ranker_split,
                      test_max_windows=test_max_windows, windows=windows)
    model = ModelConfig(embed_dim=4, num_layers=1, dropout=0.0, scale_attention=True, init="pytorch",
                        features=["artist", "album", "duration", "playlist_name", "genre"])
    return Config(data_seed=42, train_seeds=[1], data=data, model=model, train=None)


def assert_same_dataset(a, b, prefix=""):
    """Every field of two Datasets (or Cases) equal, arrays with the same dtype."""
    for field in dataclasses.fields(a):
        x, y, name = getattr(a, field.name), getattr(b, field.name), prefix + field.name
        if dataclasses.is_dataclass(x):  # one split's Cases
            assert_same_dataset(x, y, prefix=name + ".")
        elif isinstance(x, dict):
            assert x.keys() == y.keys()
            for k in x:
                np.testing.assert_array_equal(x[k][0], y[k][0], err_msg=f"{name}[{k}]")
                assert x[k][1] == y[k][1], f"{name}[{k}] count"
        elif isinstance(x, np.ndarray):
            assert x.dtype == y.dtype, name
            np.testing.assert_array_equal(x, y, err_msg=name)
        elif isinstance(x, tuple):  # histories: (songs, begin, end)
            assert len(x) == len(y), name
            for i, (u, v) in enumerate(zip(x, y)):
                assert u.dtype == v.dtype, f"{name}[{i}]"
                np.testing.assert_array_equal(u, v, err_msg=f"{name}[{i}]")
        else:
            assert x == y, name


def test_store_dataset_equals_json_dataset(tmp_path):
    raw = random_mpd(tmp_path)
    build_store(raw, tmp_path / "store")
    genres = tmp_path / "genres.jsonl"
    for kwargs in [{}, {"max_playlists": 40}, {"validation": "held_out_prefix", "val_split": 0.0, "val_size": 7},
                   {"val_max_windows": 15}, {"ranker_split": 0.2},
                   {"input_length": 6, "ranker_split": 0.2, "val_max_windows": 15},
                   {"test_max_windows": 25, "input_length": 6}]:
        from_json = build_dataset(config(raw, genres, **kwargs))
        from_store = build_dataset(config(tmp_path / "store", genres, **kwargs))
        assert len(from_json.windows) > 50 and len(from_json.chunks) > 20  # a real test, not empty data
        assert_same_dataset(from_json, from_store)


def test_window_and_chunk_arrays_equal_the_python_versions():
    rng = np.random.RandomState(1)
    playlists = [list(rng.randint(-1, 6, rng.randint(1, 30))) for _ in range(40)]  # -1 = unknown song
    songs = np.concatenate([np.array(p, dtype=np.int64) for p in playlists])
    offsets = np.concatenate([[0], np.cumsum([len(p) for p in playlists])])
    ids = {i: i for i in range(6)}  # make_windows/make_chunks look songs up; -1 isn't in the vocab
    for got, expected in [(windows_from_arrays(songs, offsets, 4), make_windows(playlists, ids, 4)),
                          (chunks_from_arrays(songs, offsets, 4), make_chunks(playlists, ids, 4))]:
        for g, e in zip(got, expected):
            np.testing.assert_array_equal(g, e)


def test_first_appearance_ids_match_dict_fromkeys():
    values = np.array([5, 2, 5, 9, 2, 7, 9])
    unique, ids = first_appearance_ids(values)
    assert unique.tolist() == list(dict.fromkeys(values.tolist())) == [5, 2, 9, 7]
    assert ids.tolist() == [0, 1, 0, 2, 1, 3, 2]


def test_ranker_split_keeps_vocab_and_held_out_and_splits_training_playlists(tmp_path):
    raw = random_mpd(tmp_path)
    build_store(raw, tmp_path / "store")
    whole = build_dataset(config(tmp_path / "store", tmp_path / "genres.jsonl"))
    split = build_dataset(config(tmp_path / "store", tmp_path / "genres.jsonl", ranker_split=0.2))
    assert split.vocab == whole.vocab and split.genre_names == whole.genre_names
    for name, field in [("val", "context"), ("val", "targets"), ("test", "context"), ("test", "targets"),
                        ("test", "names")]:
        np.testing.assert_array_equal(getattr(getattr(split, name), field), getattr(getattr(whole, name), field))
    assert len(whole.rank) == 0 and len(split.rank) > 0
    # the retriever's windows plus the ranker's windows are exactly the unsplit training windows
    rows = lambda X, Y: sorted(map(tuple, np.column_stack([X, Y]).tolist()))
    assert rows(np.concatenate([split.windows.inputs, split.rank.context]),
                np.concatenate([split.windows.targets, split.rank.targets])) == rows(whole.windows.inputs, whole.windows.targets)


def test_window_histories_point_at_each_windows_own_context(tmp_path):
    raw = random_mpd(tmp_path)
    build_store(raw, tmp_path / "store")
    for kwargs in [{"ranker_split": 0.2, "val_max_windows": 15},
                   {"validation": "held_out_prefix", "val_split": 0.0, "val_size": 7}]:
        ds = build_dataset(config(tmp_path / "store", tmp_path / "genres.jsonl", **kwargs))
        for X, (songs, begin, end) in [(c.context, c.histories) for c in (ds.rank, ds.val, ds.test)]:
            assert len(X) == len(begin) == len(end)
            L = X.shape[1]
            assert (begin <= end - L).all()
            np.testing.assert_array_equal(songs[end[:, None] - L + np.arange(L)].reshape(X.shape), X)


def test_window_inputs_end_with_the_window_and_stop_at_the_playlist_start_or_an_unknown_song(tmp_path):
    raw = random_mpd(tmp_path)
    build_store(raw, tmp_path / "store")
    ds = build_dataset(config(tmp_path / "store", tmp_path / "genres.jsonl", ranker_split=0.2, input_length=6))
    for X, XI, LI, (songs, begin, end) in [(c.context, c.inputs, c.lengths, c.histories)
                                          for c in (ds.rank, ds.val, ds.test)]:
        L = X.shape[1]
        assert XI.shape == (len(X), 6) and ((LI >= L) & (LI <= 6)).all() and (LI > L).any()
        for r in range(len(X)):
            n = LI[r]
            np.testing.assert_array_equal(XI[r, n - L:n], X[r])               # ends with the window's songs
            np.testing.assert_array_equal(XI[r, :n], songs[end[r] - n:end[r]])  # the songs right before them
            assert (XI[r, n:] == 0).all()                                      # padded after
            first = end[r] - n
            # it stops early only at the playlist's start or right after an unknown song
            assert n == 6 or first == begin[r] or songs[first - 1] < 0


def test_window_inputs_are_the_windows_themselves_at_the_window_length(tmp_path):
    raw = random_mpd(tmp_path)
    build_store(raw, tmp_path / "store")
    ds = build_dataset(config(tmp_path / "store", tmp_path / "genres.jsonl", ranker_split=0.2))
    assert ds.test.inputs is ds.test.context and ds.rank.inputs is ds.rank.context and (ds.test.lengths == 3).all()


def test_held_out_sample_is_a_fixed_subset_in_order(tmp_path):
    raw = random_mpd(tmp_path)
    build_store(raw, tmp_path / "store")
    genres = tmp_path / "genres.jsonl"
    full = build_dataset(config(tmp_path / "store", genres, input_length=6))
    a, b = (build_dataset(config(tmp_path / "store", genres, input_length=6, test_max_windows=25)) for _ in range(2))
    assert len(a.test) == 25 < len(full.test)
    np.testing.assert_array_equal(a.test.targets, b.test.targets)  # the same sample every time
    t = full.test
    keep = [next(j for j in range(len(t)) if (t.context[j] == x).all() and t.targets[j] == y and (t.names[j] == n).all())
            for x, y, n in zip(a.test.context, a.test.targets, a.test.names)]
    assert keep == sorted(keep)  # original order
    np.testing.assert_array_equal(a.test.inputs, full.test.inputs[keep])  # each window keeps its retriever input
    np.testing.assert_array_equal(a.test.histories[2], full.test.histories[2][keep])
    np.testing.assert_array_equal(a.val.context, full.val.context)  # validation is untouched


def test_any_length_cases_by_hand():
    songs = np.array([0, 1, 2, -1, 3, 4, 5, 6, 7, 8])  # playlist A: 8 songs, one unknown; B: 2 songs
    offsets = np.array([0, 8, 10])
    X, Y, P, (_, begin, end) = any_length_cases(songs, offsets, input_length=3)
    np.testing.assert_array_equal(X, [[0, 0, 0], [0, 1, 0], [3, 0, 0], [3, 4, 0], [3, 4, 5], [7, 0, 0]])
    np.testing.assert_array_equal(Y, [1, 2, 4, 5, 6, 8])  # never an unknown target or a song after one
    np.testing.assert_array_equal(P, [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(begin, [0, 0, 0, 0, 0, 8])
    np.testing.assert_array_equal(end, [1, 2, 5, 6, 7, 9])  # each target's position: songs[begin:end] came before


def test_any_length_cases_hold_every_length_and_the_full_windows_are_the_longest(tmp_path):
    raw = random_mpd(tmp_path)
    build_store(raw, tmp_path / "store")
    genres = tmp_path / "genres.jsonl"
    full = build_dataset(config(tmp_path / "store", genres, ranker_split=0.2))
    anyl = build_dataset(config(tmp_path / "store", genres, ranker_split=0.2, windows="any_length"))
    for name in ("test", "rank", "val"):
        cases, full_cases = getattr(anyl, name), getattr(full, name)
        X, XI, LI, Y = cases.context, cases.inputs, cases.lengths, cases.targets
        assert XI is X  # the retriever reads the case's inputs as they are (one array)
        assert ((LI >= 1) & (LI <= 3)).all() and set(LI.tolist()) == {1, 2, 3}
        assert all((X[r, LI[r]:] == 0).all() for r in range(len(X)))  # padded after the real songs
        longest = LI == 3  # the cases with 3 songs are exactly the full windows, in order
        np.testing.assert_array_equal(X[longest], full_cases.context)
        np.testing.assert_array_equal(Y[longest], full_cases.targets)
        np.testing.assert_array_equal(cases.names[longest], full_cases.names)
    songs, begin, end = anyl.test.histories
    for r in range(len(anyl.test)):  # inputs are the songs right before the target
        n = anyl.test.lengths[r]
        np.testing.assert_array_equal(anyl.test.context[r, :n], songs[end[r] - n:end[r]])
        assert songs[end[r]] == anyl.test.targets[r]


def test_any_length_validation_samples_draw_from_cases_of_every_length(tmp_path):
    raw = random_mpd(tmp_path)
    build_store(raw, tmp_path / "store")
    ds = build_dataset(config(tmp_path / "store", tmp_path / "genres.jsonl", windows="any_length",
                              val_max_windows=40, test_max_windows=60))
    assert len(ds.val) == 40 and len(ds.test) == 60 and len(ds.rval) == 40
    assert set(ds.val.lengths.tolist()) == {1, 2, 3} and set(ds.test.lengths.tolist()) == {1, 2, 3}
