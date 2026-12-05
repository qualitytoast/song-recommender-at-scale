"""Plain-loop versions of recsys.data's window and chunk cutting, the reference the array versions
(windows_from_arrays, chunks_from_arrays) are checked against. Built data.py's datasets until 2026-12-05."""
import numpy as np


def make_windows(playlists, track_to_id, context_length):
    """Slide a window along each playlist: X = context_length songs, Y = the next one.

    Windows touching a song outside the vocab (in the input or as the target)
    are skipped, so every kept example is a true run of consecutive songs.
    Returns (X, Y, P): P[w] is the index (in `playlists`) of window w's playlist.
    """
    X, Y, P = [], [], []
    for p, playlist in enumerate(playlists):
        ids = [track_to_id.get(t) for t in playlist]
        for i in range(len(ids) - context_length):
            window, target = ids[i:i + context_length], ids[i + context_length]
            if target is None or None in window:
                continue
            X.append(window)
            Y.append(target)
            P.append(p)
    X = np.array(X, dtype=np.int64).reshape(-1, context_length)  # keeps 2D shape when empty
    return X, np.array(Y, dtype=np.int64), np.array(P, dtype=np.int64)


def make_chunks(playlists, track_to_id, context_length):
    """Training examples for the every-position objective.

    Each playlist is split at songs outside the vocab; each run of vocab songs is
    cut into chunks of up to context_length + 1 songs, consecutive chunks sharing
    one song, so every transition (song -> next song) appears exactly once. A
    chunk of k songs gives k - 1 predictions: inputs are its first k - 1 songs,
    targets its last k - 1 (target t is the song after input t).

    Returns (inputs, targets, P), each row one chunk: inputs (n, context_length)
    padded with 0, targets (n, context_length) padded with -100 (which the loss
    ignores), P[c] = index of chunk c's playlist. Padding sits after the real
    songs, so with causal attention no real position can see it.
    """
    L = context_length
    inputs, targets, P = [], [], []
    for p, playlist in enumerate(playlists):
        run = []
        for key in playlist + [None]:  # None ends the last run
            song = track_to_id.get(key) if key is not None else None
            if song is not None:
                run.append(song)
                continue
            for start in range(0, len(run) - 1, L):
                chunk = run[start:start + L + 1]
                pad = L + 1 - len(chunk)
                inputs.append(chunk[:-1] + [0] * pad)
                targets.append(chunk[1:] + [-100] * pad)
                P.append(p)
            run = []
    as_array = lambda rows: np.array(rows, dtype=np.int64).reshape(-1, L)
    return as_array(inputs), as_array(targets), np.array(P, dtype=np.int64)
