import threading

import numpy as np
import pytest

from recsys.admission import Overloaded
from recsys.batching import Batcher
from recsys.frontdesk import ShardedRecommender
from recsys.recommender import Query, Recommender, ShardsUnavailable
from serving_helpers import public, shard_servers, slices, write_tiny_bundle

REQUESTS = [([7], "road trip"), ([7, 21], "gym"), ([3, 17, 9], ""), ([1, 2, 3, 4, 5], "chill mix"), ([5, 5, 8], "trip"),
            ([30], "")]


@pytest.fixture(scope="module")
def sharded(tmp_path_factory):
    path, *_ = write_tiny_bundle(tmp_path_factory.mktemp("bundles"))
    single = Recommender(path, "cpu")
    with shard_servers(slices(path, 3), with_processes=True) as (addresses, procs):
        rec = ShardedRecommender(path, addresses, "cpu", deadline=1.0, startup_wait=60)
        yield rec, single, procs
        rec.close()
    single.close()


def test_a_batch_gives_each_request_its_own_answer(sharded):
    rec, single, _ = sharded
    requests = [Query(songs, single.encode_name(name), mix) for (songs, name), mix in zip(REQUESTS, [0.0, 0.5, 1.0] * 2)]
    batched = rec.recommend_batch(requests)  # each request with its own mix
    for request, (ids, scores, times, notes) in zip(requests, batched):
        expected_ids, expected_scores, _, _ = single.recommend_ids(*request)
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_allclose(scores, expected_scores, rtol=1e-4, atol=1e-4)
        assert public(notes) == {"partial": False} and times["batch size"] == len(requests)
    # one record per shard call, shared by the batch's requests: each shard searched once for all of them
    calls = batched[0][3]["shard_calls"]
    assert all(notes["shard_calls"] is calls for *_, notes in batched)
    assert sorted(c["shard"] for c in calls if c["call"] == "Search") == [0, 1, 2]


def test_in_a_batch_each_request_gets_its_own_taste(sharded):
    rec, single, _ = sharded
    rng = np.random.default_rng(0)
    tastes = [None, np.append(rng.normal(size=8), 1.0).astype(np.float32), None,
              np.append(rng.normal(size=8), 1.0).astype(np.float32)]
    requests = [Query(songs, single.encode_name(name), 0.5, taste, 0.0 if taste is None else 0.7)
                for (songs, name), taste in zip(REQUESTS, tastes)]
    for request, (ids, scores, _, _) in zip(requests, rec.recommend_batch(requests)):
        expected_ids, expected_scores, _, _ = single.recommend_ids(*request)
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_allclose(scores, expected_scores, rtol=1e-4, atol=1e-4)


def test_requests_arriving_together_are_answered_together(sharded):
    rec, single, _ = sharded
    batcher = Batcher(rec.recommend_batch, max_batch=8, wait_ms=50)
    requests = [Query(songs, single.encode_name(name)) for songs, name in REQUESTS]
    answers = [None] * len(requests)

    def ask(i):
        answers[i] = batcher.submit(requests[i])
    threads = [threading.Thread(target=ask, args=(i,)) for i in range(len(requests))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max(batcher.sizes) > 1 and sum(batcher.sizes) == len(requests)
    for request, (ids, *_) in zip(requests, answers):
        np.testing.assert_array_equal(ids, single.recommend_ids(*request)[0])


def failing_round_3(rec, monkeypatch, shards):
    """Make the given shards fail every call of round 3 (the candidates' rows and counts) on rec, as if they
    timed out there after answering rounds 1 and 2."""
    call_all = rec.call_all

    def call(calls, trace=None, stage=None):
        replies, failed = call_all(calls, trace, stage)
        if stage == "shards: candidates":
            replies = [None if shard in shards else r for (shard, *_), r in zip(calls, replies)]
            failed |= {shard for shard, *_ in calls if shard in shards}
        return replies, failed
    monkeypatch.setattr(rec, "call_all", call)


def test_a_shard_failing_only_the_candidates_round_leaves_the_full_answer_without_its_songs(sharded, monkeypatch):
    rec, single, _ = sharded
    query = Query([3, 17, 9], single.encode_name("road trip"), 0.5)
    full_ids, full_scores, _, _ = rec.recommend_ids(*query)
    failing_round_3(rec, monkeypatch, {1})  # shard 1: songs 1, 4, 7, ...
    ids, scores, _, notes = rec.recommend_ids(*query)
    assert public(notes) == {"partial": True, "missing_shards": [1]}
    keep = full_ids % 3 != 1  # the rest keep their full-answer scores: same shortlist places, same best score
    np.testing.assert_array_equal(ids, full_ids[keep])
    np.testing.assert_array_equal(scores, full_scores[keep])


def test_every_shard_failing_the_candidates_round_is_shards_unavailable(sharded, monkeypatch):
    rec, single, _ = sharded
    failing_round_3(rec, monkeypatch, {0, 1, 2})
    queries = [Query([3, 17, 9], single.encode_name("")), Query([7], single.encode_name("gym"))]
    assert all(isinstance(r, ShardsUnavailable) for r in rec.recommend_batch(queries))  # was a KeyError: HTTP 500
    with pytest.raises(ShardsUnavailable):
        rec.recommend_ids(*queries[0])


def test_in_a_batch_a_dead_shard_only_fails_the_requests_it_holds_every_song_of(sharded):
    rec, single, procs = sharded
    procs[1].terminate()  # shard 1: songs 1, 4, 7, ...
    procs[1].wait(timeout=30)
    results = rec.recommend_batch([Query([4, 7], single.encode_name("")), Query([3, 4], single.encode_name(""))])
    assert isinstance(results[0], ShardsUnavailable)  # both its songs live on shard 1
    ids, _, _, notes = results[1]
    assert public(notes) == {"partial": True, "missing_shards": [1]} and len(ids) >= 10 and not (ids % 3 == 1).any()



def test_a_closed_batcher_answers_whats_queued_then_ends_its_thread():
    seen = []
    batcher = Batcher(lambda batch: seen.extend(batch) or [r * 2 for r in batch], max_batch=4, wait_ms=50)
    answers = []
    threads = [threading.Thread(target=lambda r=r: answers.append(batcher.submit(r))) for r in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    batcher.close()
    assert sorted(answers) == [0, 2, 4] and not batcher.thread.is_alive()
    with pytest.raises(Overloaded, match="replaced"):
        batcher.submit(5)  # a request after the switch is turned away, not left waiting forever


def test_each_request_of_a_failed_batch_gets_its_own_error():
    def broken(batch):
        raise KeyError("boom")
    batcher = Batcher(broken, max_batch=4, wait_ms=50)
    errors = []

    def ask(r):
        try:
            batcher.submit(r)
        except RuntimeError as e:
            errors.append(e)
    threads = [threading.Thread(target=ask, args=(r,)) for r in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    batcher.close()
    assert len(errors) == 3 and len({id(e) for e in errors}) == 3  # one object each: tracebacks don't mix
    assert all(isinstance(e.__cause__, KeyError) and "KeyError" in str(e) for e in errors)
