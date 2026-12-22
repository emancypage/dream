import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

import recall_hybrid
from recall_chunk_index import build_index
from recall_chunks import Chunk
from recall_hybrid import search, select_chunks
from recall_types import HybridSettings, RecallQuery


@pytest.fixture
def store(monkeypatch):
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(Path(__file__).with_name("schema.sql").read_text())
        for name in ("alpha", "beta", "gamma", "delta", "excluded", "raw"):
            kind = "raw_transcript" if name == "raw" else "approved_memory"
            conn.execute(
                "INSERT INTO recall_documents(id, content_sha256, source_kind, trust_level, project_slug, "
                "source_path, source_updated_at, indexed_at, source_version, text) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (name, f"{name}-revision", kind, "user_approved", name, f"{name}.md",
                 "2026-01-01", "2026-01-01", "1", "Canonical parent text"),
            )
        bm25 = Mock(return_value=[])
        dense = Mock(return_value=[])
        monkeypatch.setattr(recall_hybrid, "active_index", lambda _: ("active", "model-id", 2))
        monkeypatch.setattr(recall_hybrid, "lexical_hits", bm25)
        monkeypatch.setattr(recall_hybrid, "dense_hits", dense)
        yield conn, bm25, dense


def fragment(document, position=0, text=None, revision=None):
    text = text or f"Evidence from {document} {position}"
    return Chunk(f"{document}-{position}", document, revision or f"{document}-revision", position,
                 "Section", text, f"Project {document}\nSection\n{text}")


def encoder(result=None):
    return Mock(remote_data_egress=False, fingerprint="model-id", dimension=2,
                embed=Mock(return_value=[[3, 4]] if result is None else result))


def cross_encoder(result):
    return Mock(remote_data_egress=False, score=Mock(return_value=result))


def run(store, mode, *, thresholds=None, embedder=None, reranker=None, allowed=lambda _: True,
        excluded=(), timeout=2.8, top_k=10, query_text="Gdzie jest uzgodnienie?"):
    conn, _, _ = store
    trace = {}
    query = RecallQuery(query_text, None, "agent-query", None, (), 4000, frozenset(excluded), True)
    settings = HybridSettings(mode=mode, timeout_seconds=timeout, rerank_top_k=top_k)
    result = search(conn, query, settings, allowed=allowed, embedder=embedder,
                    reranker=reranker, thresholds=thresholds, trace=trace)
    return result, trace


def ids(candidates):
    return [candidate.chunk_id for candidate in candidates]


def test_fusion_uses_rrf_order_and_absolute_evidence_for_selection(store):
    _, bm25, dense = store
    shared = fragment("alpha")
    lexical = fragment("beta")
    semantic = fragment("gamma")
    bm25.return_value = [(lexical, 90), (shared, 2), (shared, 2)]
    dense.return_value = [(semantic, 0.7), (shared, 0.1)]
    model = encoder()

    result, trace = run(store, "hybrid", embedder=model, thresholds={"hybrid": 0.65})

    assert result.mode == "hybrid"
    assert ids(result.candidates) == [semantic.id, shared.id, lexical.id]
    assert result.candidates[1].component_ranks == {"bm25": 2, "dense": 2}
    assert [candidate.score for candidate in result.candidates] == pytest.approx([0.7, 0.1, 0.0])
    assert ids(result.selected) == [semantic.id]
    assert trace["bm25_hits"] == trace["dense_hits"] == 2
    assert trace["pool_hits"] == 3
    assert dense.call_args.args[2] == pytest.approx([0.6, 0.8])


def test_result_excludes_raw_stale_and_denied_sources_and_limits_distinct_fragments(store):
    _, bm25, _ = store
    first = fragment("alpha", text="Same fact.")
    duplicate = fragment("alpha", 1, text="SAME  FACT.")
    second = fragment("alpha", 2)
    third = fragment("alpha", 3)
    stale = fragment("delta", revision="obsolete")
    matches = [
        fragment("raw"), fragment("gamma"), stale, fragment("excluded"), fragment("beta"),
        first, duplicate, second, third,
    ]
    bm25.return_value = [(chunk, 10 - rank) for rank, chunk in enumerate(matches)]

    result, _ = run(store, "bm25", thresholds={"bm25": 0.0},
                    excluded=("beta", "gamma-0"), allowed=lambda doc: doc.id != "excluded")

    assert ids(result.candidates) == [first.id, duplicate.id, second.id, third.id]
    assert ids(result.selected) == [first.id, second.id]
    assert result.selected[0].scrubbed_excerpt == "Section\nSame fact."
    assert result.selected[0].document.text == "Canonical parent text"


@pytest.mark.parametrize("mode", ["bm25", "dense"])
def test_pool_fills_after_fifty_stronger_hits_are_denied(store, mode):
    _, bm25, dense = store
    backend = bm25 if mode == "bm25" else dense
    denied = [fragment("excluded", position) for position in range(50)]
    allowed = [fragment("alpha", position) for position in range(55)]
    ranked = [(chunk, (105 - rank) / 105) for rank, chunk in enumerate(denied + allowed)]
    backend.side_effect = lambda *args, limit, **kwargs: ranked[:limit]
    model = encoder()

    unfiltered, _ = run(store, mode, embedder=model)

    assert ids(unfiltered.candidates) == [chunk.id for chunk in denied]
    assert [call.kwargs["limit"] for call in backend.call_args_list] == [50]
    backend.reset_mock()

    filtered, trace = run(store, mode, embedder=model, allowed=lambda doc: doc.id != "excluded")

    assert ids(filtered.candidates) == [chunk.id for chunk in allowed[:50]]
    assert [candidate.component_ranks[mode] for candidate in filtered.candidates] == list(range(1, 51))
    assert trace[f"{mode}_hits"] == 50
    assert [call.kwargs["limit"] for call in backend.call_args_list] == [50, 100]


def test_lexical_pool_retains_verified_hits_when_expansion_times_out(store):
    _, bm25, _ = store
    top = [(fragment("alpha"), 2)] + [(fragment("excluded", i), 1) for i in range(49)]
    bm25.side_effect = [top, TimeoutError()]

    result, trace = run(store, "bm25", allowed=lambda doc: doc.id != "excluded")

    assert (result.mode, result.fallback_reason) == ("bm25", "deadline")
    assert ids(result.selected) == ["alpha-0"]
    assert trace["bm25_hits"] == 1


def test_rerank_rechecks_policy_before_scoring_and_keeps_unscored_pool_ids(store):
    _, bm25, dense = store
    alpha, beta, gamma, delta = [fragment(name) for name in ("alpha", "beta", "gamma", "delta")]
    bm25.return_value = [(alpha, 10), (beta, 9), (gamma, 8), (delta, 7)]
    dense.return_value = [(alpha, 0.9), (beta, 0.8), (gamma, 0.7), (delta, 0.6)]
    model = encoder()
    reranker = cross_encoder([-5.0, 0.2])
    denied = set()

    def embed(texts):
        denied.add("alpha")
        return [[3, 4]]

    model.embed.side_effect = embed
    result, trace = run(store, "rerank", embedder=model, reranker=reranker, top_k=2,
                        allowed=lambda doc: doc.id not in denied, query_text="Gdzie jest hasło? password=abc123",
                        thresholds={"rerank": 0.4, "bm25": 0.0})

    assert ids(result.candidates) == [gamma.id, beta.id, delta.id]
    assert ids(result.selected) == [gamma.id]
    assert ids(select_chunks(result.candidates, None)) == [gamma.id, beta.id]
    assert reranker.score.call_args.args == (
        "Gdzie jest hasło? password=<redacted>", [beta.search_text, gamma.search_text])
    assert model.embed.call_args.args[0] == ["Gdzie jest hasło? password=<redacted>"]
    assert trace["rerank_hits"] == 2


def test_dense_leader_survives_shared_hits_and_reranker_requires_a_strong_match(store):
    _, bm25, dense = store
    lead, other, weak, lexical = [fragment(name) for name in ("alpha", "beta", "gamma", "delta")]
    dense.return_value = [(lead, 0.9), (other, 0.8), (weak, 0.4)]
    bm25.return_value = [(other, 10), (weak, 9), (lexical, 8)]
    model = cross_encoder([1.0, 2.0])
    result, _ = run(store, "rerank", embedder=encoder(), reranker=model, top_k=2,
                    thresholds={"rerank": 0.55})
    assert model.score.call_args.args[1] == [other.search_text, lead.search_text]
    assert ids(result.selected) == [lead.id, other.id]
    assert result.selected[0].score >= 0.55 > result.selected[1].score
    assert not recall_hybrid.select_evidence(result.candidates, "rerank", 0.60)


def test_hybrid_needs_semantic_evidence_and_cannot_use_an_excluded_leader(store):
    _, bm25, dense = store
    strong, near, weak = [fragment(name) for name in ("alpha", "beta", "gamma")]
    bm25.return_value = [(weak, 1000), (near, 20)]
    dense.return_value = [(strong, 0.8), (near, 0.75), (weak, 0.2)]
    options = dict(embedder=encoder(), thresholds={"hybrid": 0.78})
    result, _ = run(store, "hybrid", **options)
    denied, _ = run(store, "hybrid", excluded=(strong.id,), **options)
    assert ids(result.selected) == [strong.id, near.id]
    assert not denied.selected


def test_cross_encoder_can_recover_a_lexical_only_match_without_overflow(store):
    _, bm25, dense = store
    lexical, semantic = fragment("alpha"), fragment("beta")
    bm25.return_value = [(lexical, 14)]
    dense.return_value = [(semantic, 0.8)]
    result, _ = run(store, "rerank", embedder=encoder(), reranker=cross_encoder([-10000, 10000]),
                    thresholds={"rerank": 0.4})
    assert ids(result.selected) == [lexical.id]


def test_uncalibrated_model_modes_are_skipped(store):
    _, bm25, dense = store
    bm25.return_value = [(fragment("beta"), 3)]
    embedder, reranker = encoder(), cross_encoder([1.0])

    result, trace = run(store, "rerank", embedder=embedder, reranker=reranker, thresholds={"bm25": 1.0})
    empty, empty_trace = run(store, "hybrid", embedder=embedder, reranker=reranker, thresholds={})

    assert (result.mode, result.fallback_reason) == ("bm25", "missing_calibration")
    assert ids(result.selected) == ["beta-0"]
    assert not empty.selected
    assert empty.fallback_reason == "missing_calibration"
    assert {key for key in trace if key.endswith("_ms")} == {"bm25_ms", "select_ms", "search_ms"}
    assert {key for key in empty_trace if key.endswith("_ms")} == {"select_ms", "search_ms"}
    assert trace["dense_hits"] == trace["rerank_hits"] == 0
    assert bm25.call_count == 1
    dense.assert_not_called()
    embedder.embed.assert_not_called()
    reranker.score.assert_not_called()


@pytest.mark.parametrize("rerank_scores", [[], [float("nan")]])
def test_invalid_rerank_output_falls_back_to_calibrated_mode(store, rerank_scores):
    _, bm25, dense = store
    bm25.return_value = [(fragment("alpha"), 10)]
    dense.return_value = [(fragment("alpha"), 0.8)]
    model, reranker = encoder(), cross_encoder(rerank_scores)

    result, _ = run(store, "rerank", embedder=model, reranker=reranker,
                    thresholds={"rerank": 0.0, "hybrid": 0.5, "bm25": 0.0})
    lexical, _ = run(store, "rerank", embedder=model, reranker=reranker,
                     thresholds={"rerank": 0.0, "bm25": 0.0})

    assert (result.mode, result.fallback_reason) == ("hybrid", "rerank_failed")
    assert (lexical.mode, lexical.fallback_reason) == ("bm25", "rerank_failed")
    assert ids(result.selected) == ids(lexical.selected) == ["alpha-0"]


def test_dense_error_uses_only_a_calibrated_lexical_fallback(store):
    _, bm25, dense = store
    bm25.return_value = [(fragment("beta"), 3)]
    invalid_encoder = encoder([[1]])

    result, _ = run(store, "dense", embedder=invalid_encoder, thresholds={"dense": 0.0, "bm25": 0.0})
    gated, _ = run(store, "dense", embedder=invalid_encoder, thresholds={"dense": 0.0})

    assert (result.mode, result.fallback_reason) == ("bm25", "embed_failed")
    assert ids(result.selected) == ["beta-0"]
    assert (gated.mode, gated.fallback_reason, gated.selected) == ("bm25", "embed_failed", ())
    dense.assert_not_called()


def test_dense_search_works_when_word_search_fails(store):
    _, bm25, dense = store
    bm25.side_effect = sqlite3.OperationalError("fts")
    dense.return_value = [(fragment("alpha"), 0.9)]
    result, _ = run(store, "dense", embedder=encoder(), thresholds={"dense": 0.0, "bm25": 0.0})
    assert (result.mode, result.fallback_reason, ids(result.selected)) == ("dense", None, ["alpha-0"])


@pytest.fixture
def indexed_database(tmp_path):
    database = tmp_path / "recall.db"
    model = encoder()
    model.embed_documents.side_effect = lambda texts: [[3, 4] for _ in texts]
    with closing(sqlite3.connect(database)) as conn:
        conn.executescript(Path(__file__).with_name("schema.sql").read_text())
        conn.execute(
            "INSERT INTO recall_documents(id, content_sha256, source_kind, trust_level, source_path, "
            "source_updated_at, indexed_at, source_version, text) VALUES (?,?,?,?,?,?,?,?,?)",
            ("orchard", "rev", "approved_memory", "user_approved", "orchard.md",
             "2026-01-01", "2026-01-01", "1", "# Orchard\n\nPears are harvested in September."),
        )
        conn.commit()
        build_index(conn, embedder=model, allowed=lambda _: True)
    return database, model


def test_search_uses_actual_chunk_index_on_read_only_connection(indexed_database):
    database, _ = indexed_database
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as conn:
        result, _ = run((conn, None, None), "bm25", thresholds={"bm25": 0.0}, query_text="pear September")
        (candidate,) = result.selected
        assert candidate.document.id == "orchard"
        assert "Pears are harvested in September." in candidate.scrubbed_excerpt
        assert candidate.chunk_id
        assert conn.total_changes == 0


@pytest.mark.parametrize("bad_vector", [None, b"\0\0\0\0"])
def test_absent_or_wrong_dimension_dense_vectors_use_calibrated_bm25(indexed_database, bad_vector):
    database, model = indexed_database
    thresholds = {"hybrid": 0.0, "bm25": 0.0}
    with closing(sqlite3.connect(database)) as conn:
        store = (conn, None, None)
        denied, _ = run(store, "hybrid", embedder=model, thresholds=thresholds,
                        query_text="pear September", allowed=lambda _: False)
        assert (denied.mode, denied.fallback_reason, denied.candidates) == ("hybrid", None, ())

        conn.execute("UPDATE recall_chunks SET vector=?", (bad_vector,))
        result, _ = run(store, "hybrid", embedder=model, thresholds=thresholds, query_text="pear September")
        gated, _ = run(store, "hybrid", embedder=model, thresholds={"hybrid": 0.0}, query_text="pear September")

    assert (result.mode, result.fallback_reason) == ("bm25", "dense_failed")
    assert [candidate.document.id for candidate in result.selected] == ["orchard"]
    assert (gated.mode, gated.fallback_reason, gated.selected) == ("bm25", "dense_failed", ())


def test_timeout_budget_is_shared_by_both_models(store):
    _, bm25, dense = store
    bm25.return_value = [(fragment("alpha"), 10)]
    dense.return_value = [(fragment("alpha"), 0.7)]
    model, reranker = encoder(), cross_encoder([2.0])
    released = threading.Event()

    def slow_embed(texts):
        time.sleep(0.20)
        return [[3, 4]]

    def slow_rerank(query, texts):
        released.wait(1)
        return [2.0]

    model.embed.side_effect = slow_embed
    reranker.score.side_effect = slow_rerank

    try:
        result, trace = run(store, "rerank", embedder=model, reranker=reranker, timeout=0.36,
                            thresholds={"bm25": 0.0, "hybrid": 0.1, "rerank": 0.0})
        model.embed.side_effect = None
        while_busy, _ = run(store, "rerank", embedder=model, reranker=reranker, timeout=0.36)
    finally:
        released.set()

    assert (result.mode, result.fallback_reason) == ("hybrid", "deadline")
    assert (while_busy.mode, while_busy.fallback_reason) == ("hybrid", "rerank_failed")
    assert ids(result.selected) == ["alpha-0"]
    reranker.score.assert_called_once()
    assert trace["search_ms"] < 480
