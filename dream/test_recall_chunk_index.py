from __future__ import annotations

import hashlib
import json
import sqlite3
import sys

import pytest

from dream import open_db
from recall_adapters import AdapterError
from recall_chunk_index import active_index, build_index, dense_hits, lexical_hits
from recall_documents import synchronize_recall_documents
from retention_policy import POLICY_FILE
from storage import ActiveWalError, open_db_readonly


class Embedder:
    fingerprint = "synthetic-2"
    dimension = 2

    def __init__(self, respond=None):
        self.respond = respond or self._vectors
        self.calls = []

    @staticmethod
    def _vectors(texts):
        return [(3, 0) if "quokka" in text.casefold() else (0, 4) for text in texts]

    def embed_documents(self, texts):
        self.calls.extend(texts)
        return self.respond(texts)


def _allow(_doc):
    return True


def _insert(conn, key, text, kind="approved_memory"):
    with conn:
        conn.execute(
            "INSERT INTO recall_documents(id, content_sha256, source_kind, trust_level, source_path, "
            "source_updated_at, indexed_at, source_version, text) "
            "VALUES (?, ?, ?, 'user_approved', ?, '2020', '2020', '1', ?)",
            (key, hashlib.sha256(text.encode()).hexdigest(), kind, key, text),
        )


def _active(conn):
    index = active_index(conn)
    assert index is not None
    return index[0]


def test_interrupted_build_resumes_durably_and_staging_does_not_change_bm25(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.db"
    conn = open_db(path)
    _insert(conn, "animal", "quokka in the garden")
    _insert(conn, "pond", "frog in the pond")
    _insert(conn, "transcript", "quokka in the transcript", kind="raw_transcript")
    build_index(conn, allowed=_allow)
    lexical = _active(conn)
    original = lexical_hits(conn, lexical, 'quokka" OR *')
    assert [chunk.document_id for chunk, _ in original] == ["animal"]

    calls = 0

    def interrupted(texts):
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise TimeoutError("synthetic model timeout")
        return Embedder._vectors(texts)

    failing = Embedder(interrupted)
    with pytest.raises(TimeoutError):
        build_index(conn, embedder=failing, allowed=_allow, batch_size=1)
    assert active_index(conn) == (lexical, "", 0)
    assert lexical_hits(conn, lexical, "quokka") == original
    conn.close()

    conn = open_db(path)
    resumed = Embedder()
    report = build_index(conn, embedder=resumed, allowed=_allow, batch_size=1)
    assert report["chunks"] == 2 and report["embedded"] == 1
    assert resumed.calls == [failing.calls[1]]
    assert failing.calls[1] == failing.calls[2]
    generation = _active(conn)
    assert active_index(conn) == (generation, resumed.fingerprint, 2)
    assert conn.execute("SELECT COUNT(*) FROM recall_chunk_generations").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM recall_chunks").fetchone()[0] == 2
    assert generation != lexical
    conn.close()

    read_only = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    results = dense_hits(read_only, generation, (7, 0))
    assert [(chunk.document_id, score) for chunk, score in results] == [("animal", 1.0), ("pond", 0.0)]
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert dense_hits(read_only, generation, (7, 0)) == results
    assert lexical_hits(read_only, generation, "quokka") == original
    with pytest.raises(TimeoutError):
        dense_hits(read_only, generation, (7, 0), deadline=0)
    read_only.close()


def test_previous_generation_is_readable_between_checkpointed_vector_batches(tmp_path):
    path = tmp_path / "checkpoint.db"
    conn = open_db(path)
    _insert(conn, "animal", "quokka in the garden")
    _insert(conn, "pond", "frog in the pond")
    build_index(conn, allowed=_allow)
    previous = _active(conn)

    _insert(conn, "forest", "fox on a hill")
    with pytest.raises(ActiveWalError):
        open_db_readonly(path)

    def verify_previous_index(texts):
        reader = open_db_readonly(path)
        try:
            assert active_index(reader) == (previous, "", 0)
            assert lexical_hits(reader, previous, "quokka")
            assert not lexical_hits(reader, previous, "fox")
        finally:
            reader.close()
        return Embedder._vectors(texts)

    embedder = Embedder(verify_previous_index)
    report = build_index(conn, embedder=embedder, allowed=_allow, batch_size=1)
    assert report["embedded"] == 3
    reader = open_db_readonly(path)
    try:
        assert _active(reader) != previous
        assert lexical_hits(reader, _active(reader), "fox")
    finally:
        reader.close()


def test_pinned_wal_does_not_prevent_build_or_change_writer_busy_timeout(tmp_path):
    path = tmp_path / "pinned.db"
    conn = open_db(path)
    conn.execute("PRAGMA busy_timeout=73")
    _insert(conn, "animal", "quokka in the garden")
    reader = sqlite3.connect(path)
    reader.execute("BEGIN")
    reader.execute("SELECT id FROM recall_documents").fetchall()

    embedder = Embedder()
    report = build_index(conn, embedder=embedder, allowed=_allow)
    assert report["embedded"] == 1
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 73
    with pytest.raises(ActiveWalError):
        open_db_readonly(path)

    reader.close()
    build_index(conn, embedder=embedder, allowed=_allow)
    reader = open_db_readonly(path)
    try:
        assert lexical_hits(reader, _active(reader), "quokka")
    finally:
        reader.close()


@pytest.mark.parametrize("bad_response", [None, [], [[0, 2, 1]], [[float("nan"), 1]], [[0, 0]]])
def test_bad_model_response_leaves_active_index_intact(tmp_path, bad_response):
    conn = open_db(tmp_path / "invalid.db")
    _insert(conn, "animal", "quokka in the garden")
    build_index(conn, allowed=_allow)
    lexical = _active(conn)
    embedder = Embedder(lambda _texts: bad_response)
    with pytest.raises(ValueError, match=r"rowid [0-9]+"):
        build_index(conn, embedder=embedder, allowed=_allow)
    assert len(embedder.calls) == 1
    assert _active(conn) == lexical
    assert conn.execute("SELECT COUNT(*) FROM recall_chunks WHERE vector IS NOT NULL").fetchone()[0] == 0
    assert lexical_hits(conn, lexical, "quokka")


def test_transient_adapter_failure_retries_a_batch_once(tmp_path):
    conn = open_db(tmp_path / "transient.db")
    _insert(conn, "animal", "quokka in the garden")
    attempts = 0

    def transient(texts):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise AdapterError("synthetic adapter failure")
        return Embedder._vectors(texts)

    embedder = Embedder(transient)
    report = build_index(conn, embedder=embedder, allowed=_allow)
    assert report["embedded"] == 1
    assert attempts == 2 and embedder.calls[0] == embedder.calls[1]


def test_retry_rechecks_current_policy_before_sending_text_again(tmp_path):
    conn = open_db(tmp_path / "retry-policy.db")
    _insert(conn, "animal", "quokka in the garden")
    permitted = {"animal"}

    def transient(_texts):
        permitted.clear()
        raise AdapterError("synthetic adapter failure")

    embedder = Embedder(transient)
    with pytest.raises(RuntimeError, match="sources changed"):
        build_index(conn, embedder=embedder, allowed=lambda doc: doc.id in permitted)
    assert active_index(conn) is None
    assert len(embedder.calls) == 1
    assert conn.execute("SELECT COUNT(*) FROM recall_chunks").fetchone()[0] == 0


def test_sync_purges_edited_and_excluded_chunks_from_all_generations(tmp_path):
    conn = open_db(tmp_path / "sync.db")
    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "animal.md").write_text("The quokka reflects sunlight.", encoding="utf-8")
    (memory / "pond.md").write_text("A frog whistles at night.", encoding="utf-8")

    def sync():
        return synchronize_recall_documents(conn, memory, include_raw_transcripts=False, constitution_path=None)

    sync()
    embedder = Embedder()
    build_index(conn, embedder=embedder, allowed=_allow)
    generation = _active(conn)
    assert lexical_hits(conn, generation, "quokka")
    assert len(dense_hits(conn, generation, (1, 0))) == 2
    failing = Embedder(lambda _texts: [])
    failing.fingerprint = "other-model"
    with pytest.raises(ValueError):
        build_index(conn, embedder=failing, allowed=_allow)

    (memory / "animal.md").write_text("An eagle looks for sources of light.", encoding="utf-8")
    (memory / POLICY_FILE).write_text(json.dumps({"memory_paths": ["pond.md"]}), encoding="utf-8")
    report = sync()
    assert report.updated == 1 and report.deleted == 1
    assert lexical_hits(conn, generation, "quokka frog") == []
    assert dense_hits(conn, generation, (1, 0)) == []
    assert conn.execute("SELECT COUNT(*) FROM recall_chunks").fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM recall_chunks_fts WHERE recall_chunks_fts MATCH 'quokka OR frog'"
    ).fetchone()[0] == 0
    assert len(embedder.calls) == 2
    build_index(conn, embedder=embedder, allowed=_allow)
    assert lexical_hits(conn, _active(conn), "eagle")


def test_sync_preserves_only_chunks_with_unchanged_evidence_and_context(tmp_path):
    conn = open_db(tmp_path / "sync-reuse.db")
    memory = tmp_path / "memory"
    memory.mkdir()
    source = memory / "habitats.md"
    source.write_text("# Gardens\nQuokka in the garden.\n\n# Ponds\nFrog in the pond.", encoding="utf-8")
    synchronize_recall_documents(conn, memory, include_raw_transcripts=False, constitution_path=None)

    build_index(conn, embedder=Embedder(), allowed=_allow)
    previous = _active(conn)
    original, _ = lexical_hits(conn, previous, "quokka")[0]
    assert len(dense_hits(conn, previous, (1, 0))) == 2

    source.write_text("# Gardens\nQuokka in the garden.\n\n# Ponds\nNewt in the pond.", encoding="utf-8")
    synchronize_recall_documents(conn, memory, include_raw_transcripts=False, constitution_path=None)
    retained, score = dense_hits(conn, previous, (1, 0))[0]
    assert retained.id == original.id and retained.revision != original.revision and score == 1
    assert lexical_hits(conn, previous, "quokka")[0][0] == retained
    assert not lexical_hits(conn, previous, "frog")
    assert not lexical_hits(conn, previous, "newt")

    embedder = Embedder()
    report = build_index(conn, embedder=embedder, allowed=_allow)
    assert report["embedded"] == report["reused"] == 1
    assert len(embedder.calls) == 1 and "Newt" in embedder.calls[0]
    assert [chunk.text for chunk, _ in lexical_hits(conn, _active(conn), "newt")] == ["Newt in the pond."]


def test_rebuild_unchanged_generation_repairs_fts_without_reembedding(tmp_path):
    conn = open_db(tmp_path / "repair.db")
    _insert(conn, "animal", "quokka in the garden")
    build_index(conn, embedder=Embedder(), allowed=_allow)
    generation = _active(conn)
    assert lexical_hits(conn, generation, "quokka")

    with conn:
        conn.execute("INSERT INTO recall_chunks_fts(recall_chunks_fts) VALUES ('delete-all')")
    assert lexical_hits(conn, generation, "quokka") == []

    embedder = Embedder()
    build_index(conn, embedder=embedder, allowed=_allow)
    assert not embedder.calls
    assert _active(conn) == generation
    assert lexical_hits(conn, generation, "quokka")


def test_live_policy_change_during_inference_purges_previous_and_staged_chunks(tmp_path):
    conn = open_db(tmp_path / "policy.db")
    _insert(conn, "animal", "quokka in the garden")
    _insert(conn, "pond", "frog in the pond")
    permitted = {"animal", "pond"}

    def allowed(doc):
        return doc.id in permitted

    build_index(conn, allowed=allowed)
    generation = _active(conn)

    def revise_policy(texts):
        permitted.remove("animal")
        return Embedder._vectors(texts)

    with pytest.raises(RuntimeError, match="sources changed"):
        build_index(conn, embedder=Embedder(revise_policy), allowed=allowed, batch_size=1)
    assert lexical_hits(conn, generation, "quokka") == []
    assert lexical_hits(conn, generation, "frog")
    assert conn.execute(
        "SELECT COUNT(*) FROM recall_chunks WHERE document_id='animal'"
    ).fetchone()[0] == 0

    permitted.add("animal")
    build_index(conn, allowed=allowed)
    assert _active(conn) != generation
    assert lexical_hits(conn, _active(conn), "quokka")


def test_source_changed_in_another_connection_during_inference_is_not_published(tmp_path):
    path = tmp_path / "source-change.db"
    conn = open_db(path)
    other = open_db(path)
    _insert(conn, "animal", "quokka in the garden")
    _insert(conn, "pond", "frog in the pond")
    embedder = Embedder()
    build_index(conn, embedder=embedder, allowed=_allow)
    generation = _active(conn)

    def revise_source(texts):
        with other:
            other.execute(
                "UPDATE recall_documents SET text='fox on a hill', content_sha256='revision-2' WHERE id='animal'"
            )
        return Embedder._vectors(texts)

    rebuilding = Embedder(revise_source)
    rebuilding.fingerprint = "second-model"
    with pytest.raises(RuntimeError, match="sources changed"):
        build_index(conn, embedder=rebuilding, allowed=_allow, batch_size=1)
    assert _active(conn) == generation
    assert lexical_hits(conn, generation, "quokka") == []
    assert conn.execute("SELECT COUNT(*) FROM recall_chunks WHERE document_id='animal'").fetchone()[0] == 0

    incremental = Embedder()
    report = build_index(conn, embedder=incremental, allowed=_allow, batch_size=1)
    assert report["embedded"] == report["reused"] == 1
    assert len(incremental.calls) == 1 and "fox" in incremental.calls[0]
    assert [chunk.revision for chunk, _ in lexical_hits(conn, _active(conn), "fox")] == ["revision-2"]
