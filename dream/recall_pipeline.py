"""Shared local chunk recall for prompts, agent queries and offline replay."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from recall_adapters import AdapterError
from recall_chunks import CHUNK_VERSION, render_chunks
from recall_local import local_models
from recall_types import HybridSettings, RecallDiagnostics, RecallQuery, RecallResult
from retention_policy import POLICY_FILE, load_retention_policy


MODES = ("bm25", "dense", "hybrid", "rerank")
_CALIBRATION_SLOT = threading.BoundedSemaphore()


def calibration_key(options: HybridSettings, mode: str, event: str, budget: int, encoder, reranker) -> str:
    ranking = "weighted-rrf-v2" if mode in ("hybrid", "rerank") else "rrf-v1"
    fields = [ranking, CHUNK_VERSION, mode, event, budget]
    if mode != "bm25":
        if encoder is None:
            raise AdapterError("missing local encoder")
        fields.append(encoder.fingerprint)
    if mode == "rerank":
        if reranker is None:
            raise AdapterError("missing local reranker")
        fields.extend([reranker.fingerprint, options.rerank_top_k])
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def thresholds_for(options, query, encoder, reranker):
    if not options.calibration_path:
        return {}, None
    try:
        path = Path(options.calibration_path).expanduser()
        if path.stat().st_size > 65536:
            return {}, None
        raw = path.read_bytes()
        rows = json.loads(raw)["thresholds"]
        if not isinstance(rows, dict):
            return {}, None
    except (OSError, KeyError, ValueError, TypeError, RecursionError):
        return {}, None
    thresholds = {}
    for mode in MODES[:MODES.index(options.mode) + 1]:
        if mode == "dense" and options.mode != "dense":
            continue
        try:
            key = calibration_key(options, mode, query.hook_event, query.requested_codepoint_budget,
                                  encoder, reranker)
        except AdapterError:
            continue
        value = rows.get(key)
        if type(value) in (float, int) and -1e12 < value < 1e12:
            thresholds[mode] = float(value)
    return thresholds, hashlib.sha256(raw).hexdigest()


def allowed_documents(memory_root, constitution_path, kinds=None):
    from recall_context import constitution_guard, document_allowed

    guard = constitution_guard(memory_root, constitution_path)
    path = Path(memory_root) / POLICY_FILE if memory_root else None

    @lru_cache(maxsize=1)
    def policy_at(stamp):
        return load_retention_policy(memory_root)

    @lru_cache(maxsize=512)
    def permitted(doc, policy):
        return document_allowed(doc, policy=policy, memory_root=memory_root,
                                constitution_path=constitution_path, is_constitution=guard)

    def allowed(doc):
        if doc.source_kind not in ("approved_memory", "distilled_summary"):
            return False
        if kinds is not None and doc.source_kind not in kinds:
            return False
        stamp = None
        if path:
            try:
                status = path.stat()
                stamp = (status.st_ino, status.st_ctime_ns, status.st_mtime_ns, status.st_size)
            except FileNotFoundError:
                pass
        return permitted(doc, policy_at(stamp))

    return allowed


def without_excluded(allowed, options: HybridSettings):
    return lambda doc: doc.id not in options.exclude_ids and allowed(doc)


def rebuild(conn, config):
    from recall_chunk_index import build_index

    settings = config.recall_settings()
    options = settings.hybrid
    if not settings.enabled or options.mode == "off":
        raise ValueError("chunk recall disabled")
    encoder = None
    if options.mode != "bm25":
        encoder, _ = local_models(options)
        if encoder is None:
            raise AdapterError("missing encoder")
    allowed = without_excluded(
        allowed_documents(config.memory_root, config.data["character"]["constitution_path"]), options)
    return build_index(conn, embedder=encoder, allowed=allowed, allow_remote=options.encoder == "server")


def execute(conn, query: RecallQuery, options: HybridSettings, *, allowed, limit=None,
            calibrating=False, trace=None):
    from recall_hybrid import _infer, search

    start = time.monotonic()
    stages = {}
    allowed = without_excluded(allowed, options)
    try:
        encoder, reranker = local_models(options) if options.mode != "bm25" else (None, None)
        thresholds, version = None, None
        if not calibrating:
            if encoder is None:
                thresholds, version = thresholds_for(options, query, None, None)
            else:
                try:
                    thresholds, version = _infer(
                        lambda: thresholds_for(options, query, encoder, reranker),
                        start + options.timeout_seconds * .5, _CALIBRATION_SLOT,
                    )
                except (TimeoutError, RuntimeError):
                    thresholds, version = thresholds_for(options, query, None, None)
        remaining = max(0.0, options.timeout_seconds - (time.monotonic() - start))
        outcome = search(conn, query, replace(options, timeout_seconds=remaining), allowed=allowed, embedder=encoder,
                         reranker=reranker, thresholds=thresholds, trace=stages)
        if trace is not None:
            trace.append(outcome)
        selected = outcome.selected[:limit]
        before_render = time.monotonic()
        threshold = thresholds.get(outcome.mode) if thresholds else None
        text, shown = render_chunks((c for c in selected if allowed(c.document)),
                                    query.requested_codepoint_budget, threshold=threshold)
        stages["render_ms"] = (time.monotonic() - before_render) * 1000
        stages["delivered_count"] = len(shown)
        diagnostics = RecallDiagnostics(len(outcome.candidates), len(selected), outcome.fallback_reason,
                                        len(text), int((time.monotonic() - start) * 1000), version, stages)
        return RecallResult(selected, text, outcome.mode, version, diagnostics), shown
    except (AdapterError, sqlite3.Error, OSError, ValueError, ImportError):
        if calibrating or trace is not None:
            raise
        diagnostics = RecallDiagnostics(0, 0, "chunk-unavailable", 0,
                                        int((time.monotonic() - start) * 1000), None, stages)
        return RecallResult((), "", "empty", None, diagnostics), ()


def preflight(conn, settings):
    from recall_chunk_index import active_index

    options = settings.hybrid
    try:
        active = active_index(conn)
        if not active:
            return False, "no active chunk index"
        encoder, reranker = local_models(options)
        if options.mode != "bm25":
            if options.encoder == "server" and encoder is None:
                return False, 'encoder = "server" needs an enabled and valid [recall.embedder]'
            if encoder is None or active[1:] != (encoder.fingerprint, encoder.dimension):
                return False, "encoder and index differ"
            encoder.embed(["local check"])
        if options.mode == "rerank":
            if reranker is None:
                return False, "reranker unavailable"
            reranker.score("local check", ["local check"])
        budget = settings.prompt_budget_codepoints
        for event in ("prompt", "agent-query"):
            query = RecallQuery("", None, event, None, (), budget, frozenset(), False)
            gates, _ = thresholds_for(options, query, encoder, reranker)
            if options.mode not in gates or "bm25" not in gates or (options.mode == "rerank" and "hybrid" not in gates):
                return False, "missing or stale chunk calibration"
    except (AdapterError, ImportError, sqlite3.Error, OSError, ValueError):
        return False, "chunk recall unavailable"
    return True, "chunk index ready"
