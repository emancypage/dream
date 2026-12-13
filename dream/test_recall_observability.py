from dataclasses import replace
import fcntl
import json
import sqlite3

from config import load_config
from metrics import collect_metrics
from recall_observability import record
from recall_types import RecallCandidate, RecallDiagnostics, RecallDocument, RecallResult


def _config(tmp_path):
    return load_config(tmp_path / "missing.toml", overrides={
        "storage": {"db_path": str(tmp_path / "recall.db"), "memory_root": str(tmp_path)},
        "recall": {
            "diagnostic_path": str(tmp_path / "diagnostics.jsonl"),
            "hybrid": {"mode": "bm25"},
        },
    })


def _result(elapsed, *, mode="bm25", fallback=None, delivered=1, **stage_overrides):
    document = RecallDocument(
        "private-hybrid-id", "private-revision", "approved_memory", "approved",
        "private-project", "/private-path", "", "", "", "private-document",
    )
    candidate = RecallCandidate(document, "private-excerpt", {}, 1, 1)
    stages = {"selected_hits": 2, "delivered_count": delivered, "bm25_ms": 12.5, **stage_overrides}
    diagnostics = RecallDiagnostics(5, delivered, fallback, 24, elapsed, "private-calibration", stages)
    return RecallResult((candidate,), "private-context" if delivered else "", mode,
                        "private-calibration", diagnostics)


def test_hybrid_metrics_report_aggregates_without_source_data(tmp_path):
    config = _config(tmp_path)
    settings = config.recall_settings()
    for elapsed in range(1, 20):
        record(settings, _result(elapsed))
    record(settings, _result(
        20, mode="private-mode", fallback="private-error", delivered=0,
        rerank_ms=float("nan"), pool_hits="private-hits", invalid_private_key=100,
    ))
    record(settings, _result(10, fallback="rerank_failed"))

    text = collect_metrics(tmp_path / "run.json", config=config)
    assert "dream_recall_hybrid_runs_total 21\n" in text
    assert "dream_recall_hybrid_empty_total 1\n" in text
    assert 'dream_recall_hybrid_modes_total{mode="bm25"} 20\n' in text
    assert 'dream_recall_hybrid_fallbacks_total{reason="rerank_failed"} 1\n' in text
    assert 'dream_recall_hybrid_fallbacks_total{reason="other"} 1\n' in text
    assert 'dream_recall_hybrid_stage_fragments_total{stage="selected_hits"} 42\n' in text
    assert 'dream_recall_hybrid_stage_fragments_total{stage="delivered_count"} 20\n' in text
    assert 'dream_recall_hybrid_stage_executions_total{stage="rerank"} 0\n' in text
    assert 'dream_recall_hybrid_stage_duration_seconds_total{stage="bm25"} 0.2625\n' in text
    assert "dream_recall_hybrid_duration_seconds_p95 0.019\n" in text
    assert "dream_recall_hybrid_duration_seconds_samples 21\n" in text
    assert "private" not in text
    payload = (tmp_path / "diagnostics.jsonl.hybrid.json").read_text()
    assert "private" not in payload
    assert json.loads(payload)["last"]["run"] == 21
    assert not config.db_path.exists()


def test_observation_bounds_and_state_failures(tmp_path):
    config = _config(tmp_path)
    settings = config.recall_settings()
    path = tmp_path / "diagnostics.jsonl.hybrid.json"
    original = _result(1)
    record(replace(settings, hybrid=replace(settings.hybrid, mode="off")), original)
    assert not path.exists()
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("test")
    record(replace(settings, diagnostic_path=str(blocked / "diagnostics.jsonl")), original)
    assert not path.exists()

    path.write_text("x" * (16 * 1024 + 1))
    for elapsed in range(270):
        record(settings, _result(elapsed))
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        record(settings, _result(5000))
    assert path.stat().st_size <= 16 * 1024
    text = collect_metrics(tmp_path / "run.json", config=config)
    assert "dream_recall_hybrid_runs_total 270\n" in text
    assert "dream_recall_hybrid_duration_seconds_p95 0.257\n" in text
    assert "dream_recall_hybrid_duration_seconds_samples 256\n" in text


def test_chunk_index_metrics_include_only_counts(tmp_path):
    from dream import open_db

    config = _config(tmp_path)
    conn = open_db(config.db_path)
    try:
        conn.executemany(
            "INSERT INTO recall_chunk_generations VALUES (?, ?, ?, ?, ?, ?)",
            [("private-active", "v1", "hash", "private-fingerprint", 2, 1),
             ("private-staged", "v1", "hash", "private-fingerprint", 2, 0)],
        )
        conn.executemany(
            "INSERT INTO recall_chunks(generation, id, document_id, revision, position, section, text, search_text, vector)"
            " VALUES (?, ?, 'private-doc', 'hash', 0, 'private-section', 'private-text', 'private-text', ?)",
            [("private-active", "private-chunk-a", sqlite3.Binary(b"12345678")),
             ("private-staged", "private-chunk-a", sqlite3.Binary(b"12345678")),
             ("private-staged", "private-chunk-b", None)],
        )
        conn.commit()
    finally:
        conn.close()
    text = collect_metrics(tmp_path / "run.json", config=config)
    assert 'dream_recall_chunk_index_fragments{state="active"} 1\n' in text
    assert 'dream_recall_chunk_index_fragments{state="staged"} 2\n' in text
    assert 'dream_recall_chunk_index_fragments{state="pending_embedding"} 1\n' in text
    assert "private" not in text
