"""Read-only retrieval over the active chunk index."""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, replace
from numbers import Real
from pathlib import Path
from sys import float_info

from recall_chunk_index import active_index, dense_hits, lexical_hits
from recall_chunks import Chunk
from recall_query import _load_documents, _parse_time, normalize_path_text
from recall_scrub import scrub_text
from recall_types import HybridSettings, RecallCandidate, RecallDocument, RecallQuery


_POOL_LIMIT = 50
_RRF_K = 1
_RRF_WEIGHTS = {"dense": 2, "bm25": 1}
_RERANK_TEMPERATURE = 4.0
_SUPPORT_RATIO = {"hybrid": 0.90, "rerank": 0.75}
_TRUST_ORDER = {"user_approved": 0, "model_distilled": 1}
# Embedding servers reject input longer than their context instead of truncating it.
_SERVER_QUERY_CHARS = 2000
_EMBED_SLOT = threading.BoundedSemaphore()
_RERANK_SLOT = threading.BoundedSemaphore()
_HIT_KEYS = (
    "bm25_hits", "dense_hits", "fusion_hits", "rerank_hits", "pool_hits", "selected_hits",
)

Hit = tuple[Chunk, float, RecallDocument]
Allowed = Callable[[RecallDocument], bool]


@dataclass(frozen=True)
class SearchResult:
    candidates: tuple[RecallCandidate, ...]
    selected: tuple[RecallCandidate, ...]
    mode: str
    fallback_reason: str | None


@dataclass(frozen=True)
class _Pool:
    hits: dict[str, Hit]
    had_index_hits: bool
    timed_out: bool = False


def select_chunks(candidates: Iterable[RecallCandidate], threshold: float | None) -> tuple[RecallCandidate, ...]:
    """Apply the absolute threshold and source limits while preserving rank order."""
    selected = []
    seen_ids: set[str] = set()
    seen_evidence: set[tuple[str, str]] = set()
    source_counts: Counter[str] = Counter()
    for candidate in candidates:
        if candidate.component_ranks.get("rerank") == 0:
            continue
        if not math.isfinite(candidate.score) or (threshold is not None and candidate.score < threshold):
            continue
        source = candidate.document.id
        evidence = (source, " ".join(candidate.scrubbed_excerpt.casefold().split()))
        if candidate.chunk_id in seen_ids or evidence in seen_evidence or source_counts[source] >= 2:
            continue
        seen_ids.add(candidate.chunk_id)
        seen_evidence.add(evidence)
        source_counts[source] += 1
        selected.append(candidate)
    return tuple(selected)


def select_evidence(pool: tuple[RecallCandidate, ...], mode: str, threshold: float | None) -> tuple[RecallCandidate, ...]:
    """Require one strong match before admitting nearby evidence in the first three slots."""
    if threshold is None or mode not in _SUPPORT_RATIO:
        return select_chunks(pool, threshold)
    scored = (c for c in pool if c.component_ranks.get("rerank") != 0 and math.isfinite(c.score))
    best = max(scored, key=lambda c: c.score, default=None)
    if best is None or best.score <= 0 or best.score < threshold:
        return ()
    ranked = select_chunks((best, *pool), best.score * _SUPPORT_RATIO[mode])
    return tuple(c for index, c in enumerate(ranked) if index < 3 or c.score >= threshold)


@contextmanager
def _timed(trace, stage: str):
    started = time.monotonic()
    try:
        yield
    finally:
        trace[f"{stage}_ms"] = (time.monotonic() - started) * 1000


def _check_deadline(deadline: float):
    if time.monotonic() >= deadline:
        raise TimeoutError


def _infer(call, deadline: float, slot: threading.BoundedSemaphore):
    result = Future()

    def run():
        try:
            try:
                _check_deadline(deadline)
                value = call()
            finally:
                slot.release()
        except Exception as error:
            result.set_exception(error)
        else:
            result.set_result(value)

    # A timed-out ONNX call can still be running. Hold its slot until it exits.
    _check_deadline(deadline)
    if not slot.acquire(blocking=False):
        raise RuntimeError("local model is busy")
    try:
        threading.Thread(target=run, name="dream-chunk-inference", daemon=True).start()
    except Exception:
        slot.release()
        raise
    value = result.result(timeout=max(0.0, deadline - time.monotonic()))
    _check_deadline(deadline)
    return value


def _numbers(values, count: int) -> list[float]:
    if len(values) != count:
        raise ValueError("unexpected number of model outputs")
    if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) for value in values):
        raise ValueError("invalid numeric model output")
    return [float(value) for value in values]


def _query_vector(embedder, query_text: str, fingerprint: str, dimension: int, deadline: float) -> list[float] | None:
    if not fingerprint or embedder.fingerprint != fingerprint or embedder.dimension != dimension:
        return None
    _check_deadline(deadline)
    (result,) = embedder.embed([query_text])
    vector = _numbers(result, dimension)
    length = math.hypot(*vector)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("invalid query embedding norm")
    return [value / length for value in vector]


def _documents(conn, ids, allowed: Allowed) -> dict[str, RecallDocument]:
    return {
        doc.id: doc for doc in _load_documents(conn, list(dict.fromkeys(ids)))
        if doc.source_kind != "raw_transcript" and allowed(doc)
    }


def _verified_hits(conn, hits, query: RecallQuery, allowed: Allowed) -> dict[str, Hit]:
    excluded = query.excluded_source_ids
    documents = _documents(conn, (
        chunk.document_id for chunk, _ in hits if chunk.id not in excluded and chunk.document_id not in excluded
    ), allowed)
    verified = {}
    for chunk, score in hits:
        document = documents.get(chunk.document_id)
        if (document is not None and document.content_sha256 == chunk.revision
                and chunk.id not in excluded and math.isfinite(score)):
            verified.setdefault(chunk.id, (chunk, float(score), document))
    return verified


def _fill_pool(conn, fetch, query: RecallQuery, allowed: Allowed, deadline: float) -> _Pool:
    limit = _POOL_LIMIT
    verified = {}
    had_index_hits = False
    while True:
        try:
            _check_deadline(deadline)
            hits = fetch(limit)
            had_index_hits = bool(hits)
            current = {}
            for start in range(0, len(hits), _POOL_LIMIT):
                _check_deadline(deadline)
                batch = hits[start:start + _POOL_LIMIT]
                for chunk_id, hit in _verified_hits(conn, batch, query, allowed).items():
                    current.setdefault(chunk_id, hit)
                    if len(current) == _POOL_LIMIT:
                        break
                if len(current) == _POOL_LIMIT:
                    break
            verified = current
            _check_deadline(deadline)
        except TimeoutError:
            return _Pool(verified, had_index_hits, timed_out=True)
        except sqlite3.OperationalError:
            if time.monotonic() >= deadline:
                return _Pool(verified, had_index_hits, timed_out=True)
            raise
        if len(verified) == _POOL_LIMIT or len(hits) < limit:
            return _Pool(verified, had_index_hits)
        limit *= 2


def _candidates(lists: Mapping[str, dict[str, Hit]]) -> tuple[RecallCandidate, ...]:
    by_id = {}
    for component, hits in lists.items():
        for rank, (chunk, score, document) in enumerate(hits.values(), 1):
            ranks, scores, _, _ = by_id.setdefault(chunk.id, ({}, {}, chunk, document))
            ranks[component] = rank
            scores[component] = score
    candidates = []
    for ranks, scores, chunk, doc in by_id.values():
        score = scores.get("dense", 0.0) if len(lists) > 1 else next(iter(scores.values()))
        evidence = chunk.text
        if doc.source_kind == "approved_memory" and chunk.section:
            evidence = f"{chunk.section[:240]}\n{evidence}"
        candidates.append(RecallCandidate(doc, evidence, ranks, score, min(ranks.values()), chunk.id))
    return tuple(candidates)


def _hybrid_candidates(bm25, dense, query: RecallQuery) -> tuple[RecallCandidate, ...]:
    paths = {normalize_path_text(path) for path in (query.cwd or "", *query.repository_roots)}
    paths.discard("")

    def rank(candidate):
        doc = candidate.document
        rrf = sum(_RRF_WEIGHTS[name] / (_RRF_K + position) for name, position in candidate.component_ranks.items())
        return (-rrf, normalize_path_text(doc.project_slug or "") not in paths,
                _TRUST_ORDER.get(doc.trust_level, 2), candidate.best_component_rank,
                -_parse_time(doc.source_updated_at), candidate.chunk_id)

    return tuple(sorted(_candidates({"bm25": bm25, "dense": dense}), key=rank))


def _rerank(conn, pool, search_texts, query_text, top_k, reranker, allowed, deadline):
    _check_deadline(deadline)
    documents = _documents(conn, (candidate.document.id for candidate in pool), allowed)
    pool = tuple(
        candidate for candidate in pool
        if (current := documents.get(candidate.document.id)) is not None
        and current.content_sha256 == candidate.document.content_sha256
    )
    top = select_chunks(pool, None)[:top_k]
    if not top:
        return (), 0

    texts = [search_texts[candidate.chunk_id] for candidate in top]
    logits = _infer(lambda: _numbers(reranker.score(query_text, texts), len(texts)), deadline, _RERANK_SLOT)

    def joint_score(candidate, logit):
        similarity = (1 + candidate.score) / 2
        relevance = (1 + math.tanh(logit / (2 * _RERANK_TEMPERATURE))) / 2
        return similarity * relevance

    pairs = sorted(((c, joint_score(c, logit)) for c, logit in zip(top, logits, strict=True)),
                   key=lambda pair: -pair[1])
    ranked = tuple(
        replace(candidate, score=score, component_ranks={**candidate.component_ranks, "rerank": rank},
                best_component_rank=min(candidate.best_component_rank, rank))
        for rank, (candidate, score) in enumerate(pairs, 1)
    )
    reranked = {candidate.chunk_id for candidate in ranked}

    # Keep unscored pool hits visible to diagnostics without offering them for selection.
    tail = tuple(
        replace(candidate, score=-float_info.max, component_ranks={**candidate.component_ranks, "rerank": 0})
        for candidate in pool if candidate.chunk_id not in reranked
    )
    return ranked + tail, len(ranked)


def _local(adapter) -> bool:
    return adapter is not None and not getattr(adapter, "remote_data_egress", False)


def _search(conn, query, settings, allowed, embedder, reranker, thresholds, trace, deadline):
    def calibrated(mode):
        return thresholds is None or (
            (limit := thresholds.get(mode)) is not None and math.isfinite(limit)
        )

    def finish(mode, pool=(), reason=None):
        with _timed(trace, "select"):
            pool = tuple(candidate for candidate in pool if allowed(candidate.document))
            selected = select_evidence(pool, mode, None if thresholds is None else thresholds.get(mode))
        trace["pool_hits"] = len(pool)
        trace["selected_hits"] = len(selected)
        return SearchResult(pool, selected, mode, reason)

    mode = settings.mode
    if mode not in {"bm25", "dense", "hybrid", "rerank"}:
        return finish("bm25")
    reason = None
    if mode == "rerank":
        if not calibrated(mode):
            mode, reason = "hybrid", "missing_calibration"
        elif not _local(reranker):
            mode, reason = "hybrid", "reranker_unavailable"
    if mode in ("dense", "hybrid") and not calibrated(mode):
        mode, reason = "bm25", "missing_calibration"
    if not calibrated(mode):
        return finish(mode, reason="missing_calibration")

    empty_mode = "dense" if mode == "dense" else "bm25"
    try:
        _check_deadline(deadline)
        active = active_index(conn)
    except TimeoutError:
        return finish(empty_mode, reason="deadline")
    except sqlite3.Error:
        return finish(empty_mode, reason="deadline" if time.monotonic() >= deadline else "index_failed")
    if active is None:
        return finish(empty_mode, reason="no_active_index")
    generation, fingerprint, dimension = active

    text = scrub_text(query.query_text, Path.home())
    try:
        with _timed(trace, "bm25"):
            pool = _fill_pool(
                conn, lambda limit: lexical_hits(conn, generation, text, limit=limit), query, allowed, deadline,
            )
    except sqlite3.Error:
        if mode != "dense":
            return finish("bm25", reason="bm25_failed")
        pool = _Pool({}, False)
    bm25 = pool.hits
    trace["bm25_hits"] = len(bm25)
    if pool.timed_out:
        return finish("bm25", _candidates({"bm25": bm25}) if calibrated("bm25") else (), "deadline")
    lexical = _candidates({"bm25": bm25})

    def fallback(why):
        return finish("bm25", lexical if calibrated("bm25") else (), why)

    if mode == "bm25":
        return finish("bm25", lexical, reason)
    if embedder is None or (settings.encoder != "server" and not _local(embedder)):
        return fallback("embedder_unavailable")

    question = text[:_SERVER_QUERY_CHARS] if settings.encoder == "server" else text
    try:
        with _timed(trace, "embed"):
            vector = _infer(lambda: _query_vector(embedder, question, fingerprint, dimension, deadline), deadline,
                            _EMBED_SLOT)
    except TimeoutError:
        return fallback("deadline")
    except Exception:
        return fallback("embed_failed")
    if vector is None:
        return fallback("embedding_mismatch")

    try:
        with _timed(trace, "dense"):
            pool = _fill_pool(
                conn, lambda limit: dense_hits(conn, generation, vector, limit=limit, deadline=deadline),
                query, allowed, deadline,
            )
    except (sqlite3.Error, ValueError):
        return fallback("dense_failed")
    dense = pool.hits
    trace["dense_hits"] = len(dense)
    if pool.timed_out:
        return fallback("deadline")
    if not pool.had_index_hits:
        return fallback("dense_failed")
    if mode == "dense":
        return finish("dense", _candidates({"dense": dense}), reason)

    with _timed(trace, "fusion"):
        hybrid = _hybrid_candidates(bm25, dense, query)
    trace["fusion_hits"] = len(hybrid)
    if mode == "hybrid":
        return finish("hybrid", hybrid, reason)

    search_texts = {chunk.id: chunk.search_text for chunk, _, _ in (*bm25.values(), *dense.values())}
    try:
        with _timed(trace, "rerank"):
            pool, count = _rerank(conn, hybrid, search_texts, text, settings.rerank_top_k, reranker, allowed, deadline)
    except Exception as error:
        why = "deadline" if isinstance(error, TimeoutError) or time.monotonic() >= deadline else "rerank_failed"
        if calibrated("hybrid"):
            return finish("hybrid", hybrid, why)
        return fallback(why)
    trace["rerank_hits"] = count
    return finish("rerank", pool)


def search(
    conn: sqlite3.Connection,
    query: RecallQuery,
    settings: HybridSettings,
    *,
    allowed: Allowed,
    embedder,
    reranker,
    thresholds: Mapping[str, float] | None,
    trace: MutableMapping[str, float],
) -> SearchResult:
    """Search one generation. Only evaluation may explicitly bypass calibration with None."""
    trace.update(dict.fromkeys(_HIT_KEYS, 0))
    with _timed(trace, "search"):
        deadline = time.monotonic() + settings.timeout_seconds
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        try:
            return _search(conn, query, settings, allowed, embedder, reranker, thresholds, trace, deadline)
        finally:
            conn.set_progress_handler(None, 0)
