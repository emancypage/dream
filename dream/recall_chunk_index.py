"""Resumable chunk index with atomic publication and read-only search."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import operator
import sqlite3
import time
import uuid
from contextlib import contextmanager

from recall_adapters import AdapterError
from recall_chunks import CHUNK_VERSION, Chunk, chunk_document
from recall_embeddings import MAX_DIMENSION, blob_to_vector, vector_to_blob
from recall_query import _DOCUMENT_COLUMNS, _load_documents, _row_document, build_safe_fts_match

_CHUNK_FIELDS = ("id", "document_id", "revision", "position", "section", "text", "search_text")
_CHUNK_COLUMNS = ", ".join(f"c.{field}" for field in _CHUNK_FIELDS)
_JOIN_CURRENT = (
    "JOIN recall_documents d ON d.id=c.document_id AND d.content_sha256=c.revision "
    "JOIN recall_chunk_generations g ON g.generation=c.generation "
)
_CURRENT = "g.active=1 AND c.generation=? AND d.source_kind IN ('approved_memory', 'distilled_summary')"
_DENSE_BATCH = 512


def active_index(conn: sqlite3.Connection) -> tuple[str, str, int] | None:
    try:
        row = conn.execute(
            "SELECT generation, fingerprint, dimension FROM recall_chunk_generations "
            "WHERE active=1 AND chunk_version=?",
            (CHUNK_VERSION,),
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if str(exc) != "no such table: recall_chunk_generations":
            raise
        return None
    return tuple(row) if row is not None else None


def _checkpoint_for_readers(conn):
    # Sandboxed readers use immutable mode and defer while the WAL has frames.
    busy_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    conn.execute("PRAGMA busy_timeout=0")
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    finally:
        conn.execute(f"PRAGMA busy_timeout={busy_timeout}")


@contextmanager
def _write(conn):
    if conn.in_transaction:
        raise ValueError("chunk indexing requires a connection without an open transaction")
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        yield
    _checkpoint_for_readers(conn)


def _allowed_documents(conn, allowed):
    allowed_docs, denied_ids = {}, []
    rows = conn.execute(
        f"SELECT {_DOCUMENT_COLUMNS} FROM recall_documents "
        "WHERE source_kind IN ('approved_memory', 'distilled_summary')"
    )
    for row in rows:
        doc = _row_document(row)
        if allowed(doc):
            allowed_docs[doc.id] = doc
        else:
            denied_ids.append(doc.id)
    return allowed_docs, denied_ids


def _purge_documents(conn, ids):
    conn.executemany("DELETE FROM recall_chunks WHERE document_id=?", ((doc_id,) for doc_id in ids))


def _snapshot_id(docs, fingerprint, dimension):
    digest = hashlib.sha256()
    digest.update(json.dumps((CHUNK_VERSION, fingerprint, dimension)).encode())
    for doc in sorted(docs.values(), key=lambda doc: doc.id):
        source = (doc.id, doc.content_sha256, doc.source_kind, doc.trust_level,
                  doc.project_slug, doc.source_path, doc.source_version, doc.source_updated_at)
        digest.update(json.dumps(source, ensure_ascii=False).encode())
    return digest.hexdigest()


def _pack_vector(values, dimension):
    blob = vector_to_blob(values)
    if len(blob) != dimension * 4:
        raise ValueError("embedding has the wrong dimension")
    return blob


def _stage_chunks(conn, generation, fingerprint, dimension, chunks):
    conn.executemany(
        "INSERT INTO recall_chunks(generation, id, document_id, revision, position, section, text, search_text) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(generation, id) DO NOTHING",
        ((generation, *(getattr(chunk, field) for field in _CHUNK_FIELDS)) for chunk in chunks),
    )
    if not dimension:
        return 0
    return conn.execute(
        """
        UPDATE recall_chunks AS target SET vector=(
            SELECT prior.vector FROM recall_chunk_generations g
            JOIN recall_chunks prior ON prior.generation=g.generation AND prior.id=target.id
            WHERE g.generation<>? AND g.fingerprint=? AND g.dimension=?
              AND prior.search_text=target.search_text AND length(prior.vector)=4*g.dimension
            LIMIT 1
        )
        WHERE target.generation=? AND target.vector IS NULL
          AND target.id IN (
            SELECT c.id FROM recall_chunks c JOIN recall_chunk_generations g USING(generation)
            WHERE g.generation<>? AND g.fingerprint=? AND g.dimension=? AND c.vector IS NOT NULL
          )
        """,
        (generation, fingerprint, dimension, generation, generation, fingerprint, dimension),
    ).rowcount


@contextmanager
def preserve_unchanged_chunks(conn, doc):
    previous = conn.execute(
        "SELECT c.generation, c.id, c.text, c.search_text, c.vector "
        "FROM recall_chunks c JOIN recall_chunk_generations g USING(generation) "
        "WHERE c.document_id=? AND g.chunk_version=?",
        (doc.id, CHUNK_VERSION),
    ).fetchall()
    if not previous:
        yield
        return
    current = {chunk.id: chunk for chunk in chunk_document(doc)}

    yield  # Updating the parent deletes all copies of its old chunks.

    for generation, chunk_id, text, search_text, vector in previous:
        chunk = current.get(chunk_id)
        if chunk is None or chunk.text != text or chunk.search_text != search_text:
            continue
        state = conn.execute(
            "SELECT active FROM recall_chunk_generations WHERE generation=?", (generation,)
        ).fetchone()
        if state is None:
            continue
        inserted = conn.execute(
            "INSERT INTO recall_chunks(generation, id, document_id, revision, position, section, "
            "text, search_text, vector) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (generation, *(getattr(chunk, field) for field in _CHUNK_FIELDS), vector),
        )
        if state[0]:
            conn.execute(
                "INSERT INTO recall_chunks_fts(rowid, search_text) VALUES (?, ?)",
                (inserted.lastrowid, chunk.search_text),
            )


def _rebuild_fts(conn):
    conn.execute("INSERT INTO recall_chunks_fts(recall_chunks_fts) VALUES ('rebuild')")


def _repair_active_fts(conn):
    # The external content table includes staging rows that are absent from FTS.
    if conn.execute("SELECT 1 FROM recall_chunk_generations WHERE active=0 LIMIT 1").fetchone():
        return
    try:
        conn.execute("INSERT INTO recall_chunks_fts(recall_chunks_fts, rank) VALUES ('integrity-check', 1)")
    except sqlite3.DatabaseError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_CORRUPT_VTAB:
            raise
        _rebuild_fts(conn)


def _drop_other_generations(conn, generation):
    conn.execute("DELETE FROM recall_chunks WHERE generation<>?", (generation,))
    conn.execute("DELETE FROM recall_chunk_generations WHERE generation<>?", (generation,))


def _complete(conn, generation, dimension, expected_chunks):
    row = conn.execute(
        "SELECT count(d.id), count(d.id) FILTER (WHERE length(c.vector)=4*?) "
        "FROM recall_chunk_generations g LEFT JOIN recall_chunks c USING(generation) "
        "LEFT JOIN recall_documents d ON d.id=c.document_id AND d.content_sha256=c.revision "
        "AND d.source_kind IN ('approved_memory', 'distilled_summary') "
        "WHERE g.generation=? GROUP BY g.generation",
        (dimension, generation),
    ).fetchone()
    return row is not None and row[0] == expected_chunks and (not dimension or row[1] == row[0])


def _check_batch(conn, snapshot, batch, allowed):
    ids = {doc_id for _, _, doc_id, _ in batch}
    current = {doc.id: doc for doc in _load_documents(conn, list(ids))}
    denied = [doc.id for doc in current.values()
              if doc.source_kind == "raw_transcript" or not allowed(doc)]
    if denied:
        with _write(conn):
            _purge_documents(conn, denied)
    if denied or ids != current.keys() or any(current[doc_id] != snapshot[doc_id] for doc_id in ids):
        raise RuntimeError("chunk index sources changed during build")


def _embed_missing(conn, generation, docs, embedder, dimension, batch_size, allowed):
    count = 0
    cursor = 0
    while True:
        batch = conn.execute(
            "SELECT rowid, id, document_id, search_text FROM recall_chunks "
            "WHERE generation=? AND rowid>? AND vector IS NULL ORDER BY rowid LIMIT ?",
            (generation, cursor, batch_size),
        ).fetchall()
        if not batch:
            return count
        texts = [search_text for _, _, _, search_text in batch]
        _check_batch(conn, docs, batch, allowed)
        try:
            vectors = embedder.embed_documents(texts)
        except (AdapterError, TimeoutError):
            _check_batch(conn, docs, batch, allowed)
            vectors = embedder.embed_documents(texts)
        try:
            count_matches = len(vectors) == len(batch)
        except TypeError:
            count_matches = False
        if not count_matches:
            raise ValueError(f"wrong vector count for chunk batch starting at rowid {batch[0][0]}")
        packed = []
        for (rowid, _, _, _), vector in zip(batch, vectors, strict=True):
            try:
                packed.append(_pack_vector(vector, dimension))
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"invalid vector for chunk job rowid {rowid}") from None
        _check_batch(conn, docs, batch, allowed)
        with _write(conn):
            for (rowid, chunk_id, _, _), blob in zip(batch, packed):
                count += conn.execute(
                    "UPDATE recall_chunks SET vector=? "
                    "WHERE rowid=? AND generation=? AND id=? AND vector IS NULL",
                    (blob, rowid, generation, chunk_id),
                ).rowcount
        cursor = batch[-1][0]


def build_index(conn: sqlite3.Connection, *, embedder=None, allowed, batch_size: int = 16,
                allow_remote: bool = False) -> dict:
    """Stage allowed chunks, durably fill each vector batch, and publish atomically."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    fingerprint, dimension = "", 0
    if embedder is not None:
        fingerprint, dimension = embedder.fingerprint, embedder.dimension
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise ValueError("embedding fingerprint is empty")
        if type(dimension) is not int or not 1 <= dimension <= MAX_DIMENSION:
            raise ValueError("invalid embedding dimension")
        if getattr(embedder, "remote_data_egress", False) and not allow_remote:
            raise ValueError("chunk indexing requires a local embedding model")

    with _write(conn):
        docs, denied = _allowed_documents(conn, allowed)
        _purge_documents(conn, denied)
        snapshot = _snapshot_id(docs, fingerprint, dimension)
        chunks = [chunk for doc in docs.values() for chunk in chunk_document(doc)]
        report = {"documents": len(docs), "chunks": len(chunks), "embedded": 0, "reused": 0}
        matching = conn.execute(
            "SELECT generation, active FROM recall_chunk_generations WHERE snapshot=? ORDER BY active DESC",
            (snapshot,),
        ).fetchall()
        generation = None
        for index_id, active in matching:
            if active and _complete(conn, index_id, dimension, len(chunks)):
                _repair_active_fts(conn)
                return report
            if not active:
                generation = index_id
                break
        if generation is None:
            generation = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO recall_chunk_generations(generation, chunk_version, snapshot, fingerprint, dimension) "
                "VALUES (?, ?, ?, ?, ?)",
                (generation, CHUNK_VERSION, snapshot, fingerprint, dimension),
            )
        report["reused"] = _stage_chunks(conn, generation, fingerprint, dimension, chunks)
        conn.execute(
            "DELETE FROM recall_chunks WHERE generation IN "
            "(SELECT generation FROM recall_chunk_generations WHERE active=0 AND generation<>?)",
            (generation,),
        )
        conn.execute("DELETE FROM recall_chunk_generations WHERE active=0 AND generation<>?", (generation,))

    if embedder is not None:
        report["embedded"] = _embed_missing(conn, generation, docs, embedder, dimension, batch_size, allowed)

    with _write(conn):
        ready, denied = _allowed_documents(conn, allowed)
        _purge_documents(conn, denied)
        complete = ready == docs and _complete(conn, generation, dimension, len(chunks))
        if complete:
            active = active_index(conn)
            if active is None or active[0] != generation:
                conn.execute("UPDATE recall_chunk_generations SET active=0 WHERE active=1")
                _drop_other_generations(conn, generation)
                conn.execute("UPDATE recall_chunk_generations SET active=1 WHERE generation=?", (generation,))
                # Keep staging chunks out of the active FTS corpus and its BM25 statistics.
                _rebuild_fts(conn)
    if not complete:
        raise RuntimeError("chunk index incomplete or sources changed during build")
    return report


def lexical_hits(conn, generation, text, limit=50) -> list[tuple[Chunk, float]]:
    match = build_safe_fts_match(text)
    if not match or limit <= 0:
        return []
    rows = conn.execute(
        f"SELECT {_CHUNK_COLUMNS}, -bm25(recall_chunks_fts) AS score "
        "FROM recall_chunks_fts JOIN recall_chunks c ON c.rowid=recall_chunks_fts.rowid "
        f"{_JOIN_CURRENT} WHERE recall_chunks_fts MATCH ? AND {_CURRENT} "
        "ORDER BY score DESC, c.id LIMIT ?",
        (match, generation, limit),
    )
    return [(Chunk(**dict(zip(_CHUNK_FIELDS, row[:-1]))), row[-1]) for row in rows]


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("chunk vector search exceeded its deadline")


def _cosines(rows, packed, deadline):
    try:
        import numpy as np
    except ImportError:
        np = None
    _check_deadline(deadline)
    query = np.frombuffer(packed, dtype="<f4") if np is not None else blob_to_vector(packed)
    while batch := rows.fetchmany(_DENSE_BATCH):
        _check_deadline(deadline)
        if np is not None:
            matrix = np.frombuffer(b"".join(blob for _, _, blob in batch), dtype="<f4").reshape(-1, len(query))
            scores = np.einsum("ij,j->i", matrix, query)
        else:
            scores = (sum(map(operator.mul, query, blob_to_vector(blob))) for _, _, blob in batch)
        for (rowid, chunk_id, _), score in zip(batch, scores):
            if math.isfinite(score):
                yield rowid, chunk_id, max(-1.0, min(1.0, float(score)))
        _check_deadline(deadline)


def dense_hits(conn, generation, vector, limit=50, *, deadline=None) -> list[tuple[Chunk, float]]:
    if limit <= 0:
        return []
    _check_deadline(deadline)
    metadata = active_index(conn)
    if metadata is None or metadata[0] != generation or not metadata[2]:
        return []
    packed = _pack_vector(vector, metadata[2])
    rows = conn.execute(
        f"SELECT c.rowid, c.id, c.vector FROM recall_chunks c {_JOIN_CURRENT} "
        f"WHERE {_CURRENT} AND length(c.vector)=?",
        (generation, len(packed)),
    )
    try:
        best = heapq.nsmallest(
            limit, _cosines(rows, packed, deadline), key=lambda hit: (-hit[2], hit[1])
        )
    finally:
        rows.close()

    chunks = {}
    for start in range(0, len(best), _DENSE_BATCH):
        _check_deadline(deadline)
        ids = [rowid for rowid, _, _ in best[start:start + _DENSE_BATCH]]
        for row in conn.execute(
            f"SELECT c.rowid, {_CHUNK_COLUMNS} FROM recall_chunks c {_JOIN_CURRENT} "
            f"WHERE {_CURRENT} AND c.rowid IN ({','.join('?' for _ in ids)})",
            (generation, *ids),
        ):
            chunks[row[0]] = Chunk(**dict(zip(_CHUNK_FIELDS, row[1:])))
    _check_deadline(deadline)
    return [(chunks[rowid], score) for rowid, _, score in best if rowid in chunks]
