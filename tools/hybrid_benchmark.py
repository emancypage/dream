"""Calibrate and replay frozen, private chunk retrieval experiments offline."""
from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from config import load_config
from pause_control import is_paused
from recall_benchmark import contains_fact, digest, read, retained, save, validate_cases
from recall_chunk_index import active_index, build_index
from recall_chunks import render_chunks
from recall_eval import _ensure_documents
from recall_hybrid import select_evidence
from recall_local import local_models
from recall_pipeline import MODES, allowed_documents, calibration_key, execute, without_excluded
from recall_render import _block_header
from recall_types import RecallQuery
from retention_policy import load_retention_policy
from storage import open_db_readonly

VARIANTS = dict(zip("DEFG", MODES, strict=True))
CHANNELS = ("hook", "pl", "en")


def load_test(corpus, queries, key, lock):
    if (digest(corpus), digest(queries), digest(key)) != (lock["corpus"], lock["inputs"], lock["key"]):
        raise ValueError("frozen test inputs changed")
    if len(queries) != len(key) or not queries:
        raise ValueError("invalid test cases")
    cases = []
    for query, answer in zip(queries, key, strict=True):
        if query["id"] != answer["id"] or query.keys() & answer.keys() != {"id"}:
            raise ValueError("question and key mismatch")
        cases.append({**query, **answer})
    return cases


def check_inputs(conn, corpus, cases, config):
    if is_paused() or len(retained(corpus, config)) != len(corpus["documents"]):
        raise ValueError("corpus no longer permitted")
    policy = load_retention_policy(config.memory_root)
    if any(policy.excludes(text=json.dumps(c, ensure_ascii=False)) for c in cases):
        raise ValueError("case excluded by retention")
    validate_cases(corpus, cases)
    expected = {d["id"]: d["content_sha256"] for d in corpus["documents"]}
    actual = dict(conn.execute("SELECT id,content_sha256 FROM recall_documents"))
    if expected != actual or not active_index(conn):
        raise ValueError("wrong or incomplete experiment index")


def query_for(case, channel, budget=4000):
    prompt = channel == "hook"
    project = case.get("project")
    return RecallQuery(case["question" if prompt else channel], None, "prompt" if prompt else "agent-query",
                       case.get("cwd"), (project,) if project else (), budget, frozenset(), False)


def cutoff(negative_maxima, rate=0.2):
    if not negative_maxima or not 0 <= rate < 1:
        raise ValueError("negative calibration cases required")
    scores = sorted(negative_maxima, reverse=True)
    boundary = scores[math.floor(rate * len(scores))]
    return math.nextafter(boundary, math.inf) if boundary != -math.inf else -1e10


def route_cutoff(negative_maxima, mode, event):
    rate = 0.2
    if mode in ("hybrid", "rerank"):
        rate = 0.10 if event == "prompt" else 0.125
    return cutoff(negative_maxima, rate)


def calibrate(conn, cases, settings, allowed, *, modes=MODES, progress=None, budget=4000):
    """Use the least restrictive cutoff meeting the false-result budget per route."""
    encoder, reranker = local_models(settings)
    thresholds, metrics = {}, {}
    for mode in modes:
        options = replace(settings, mode=mode)
        for channels in (("hook",), ("pl", "en")):
            negatives, positives = [], []
            started = time.monotonic()
            for case in cases:
                for channel in channels:
                    query = query_for(case, channel, budget)
                    trace = []
                    result, _ = execute(conn, query, options, allowed=allowed, calibrating=True, trace=trace)
                    if result.mode != mode or result.diagnostics.fallback_reason:
                        raise ValueError(f"unavailable calibration mode {mode}: {result.diagnostics.fallback_reason}")
                    candidates = trace[0].candidates
                    if case["required"]:
                        positives.append((case, candidates))
                    else:
                        negatives.append(max((c.score for c in candidates), default=-math.inf))
            event = "prompt" if channels == ("hook",) else "agent-query"
            threshold = route_cutoff(negatives, mode, event)
            key = calibration_key(options, mode, event, budget, encoder, reranker)
            thresholds[key] = threshold
            hits = 0
            for case, pool in positives:
                picked = select_evidence(pool, mode, threshold)
                _, shown = render_chunks(picked if event == "prompt" else picked[:5], budget, threshold=threshold)
                hits += contains_fact("\n".join(c.scrubbed_excerpt for c in shown), case["required"])
            metrics[mode + "/" + event] = dict(hits=hits, positives=len(positives), negatives=len(negatives),
                                                unwanted=sum(x >= threshold for x in negatives), threshold=threshold,
                                                seconds=round(time.monotonic() - started, 3))
            if progress:
                progress(mode, event, metrics[mode + "/" + event])
    return dict(fixture=digest(cases), thresholds=thresholds, metrics=metrics)


def measure(conn, options, allowed, case, channel, budget=4000):
    query = query_for(case, channel, budget)
    trace = []
    started = time.monotonic()
    result, shown = execute(conn, query, options, allowed=allowed, limit=None if channel == "hook" else 5,
                            trace=trace)
    elapsed = (time.monotonic() - started) * 1000
    if not result.calibration_version or result.diagnostics.fallback_reason in (
            "missing_calibration", "no_active_index", "embedding_mismatch"):
        raise ValueError(f"invalid replay configuration: {result.diagnostics.fallback_reason}")
    pool = trace[0].candidates
    relevant = set(case["relevant"])
    blocks = [dict(id=c.document.id, project=c.document.project_slug, kind=c.document.source_kind,
                   text=c.scrubbed_excerpt, chunk=c.chunk_id) for c in shown]
    reconstructed = "\n\n".join(_block_header(c.document) + c.scrubbed_excerpt for c in shown)
    if reconstructed != result.rendered_context or len(reconstructed) > query.requested_codepoint_budget:
        raise ValueError("rendered evidence or budget mismatch")
    if any(not allowed(c.document) for c in shown):
        raise ValueError("source no longer allowed")
    return dict(blocks=blocks, chars=len(reconstructed), ms=elapsed, stages=result.diagnostics.stages,
                mode=result.mode, fallback_reason=result.diagnostics.fallback_reason,
                candidate=any(c.document.id in relevant for c in pool),
                selected=any(c.document.id in relevant for c in result.selected),
                top20=contains_fact("\n".join(c.scrubbed_excerpt for c in pool[:20]), case["required"]))


def replay(conn, corpus, cases, options, allowed, *, channels=CHANNELS, progress=None, budget=4000):
    records = {}
    for i, case in enumerate(cases, 1):
        if is_paused():
            raise ValueError("recall paused")
        records[case["id"]] = {lang: measure(conn, options, allowed, case, lang, budget) for lang in channels}
        if progress and i % 10 == 0:
            progress(options.mode, i)
    return dict(corpus=digest(corpus), questions=digest(cases), records=records)


def build_copy(config, corpus):
    """Create an independent database, never replacing an existing store."""
    from dream import open_db
    import os

    if config.db_path.resolve() == load_config().db_path.resolve():
        raise ValueError("use a separate evaluation database")
    if config.db_path.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("use an evaluation database outside this checkout")
    if is_paused() or len(retained(corpus, config)) != len(corpus["documents"]):
        raise ValueError("corpus no longer permitted")
    settings = config.recall_settings()
    if not settings.enabled or settings.hybrid.mode == "off":
        raise ValueError("opt into chunk recall in the experiment configuration")
    encoder, _ = local_models(settings.hybrid)
    if settings.hybrid.mode != "bm25" and encoder is None:
        raise ValueError("encoder missing")
    allowed = without_excluded(
        allowed_documents(config.memory_root, config.data["character"]["constitution_path"]), settings.hybrid)
    os.close(os.open(config.db_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with closing(open_db(config.db_path)) as conn:
        _ensure_documents(conn, corpus["documents"])
        conn.commit()
        return build_index(conn, allowed=allowed, embedder=None if settings.hybrid.mode == "bm25" else encoder,
                           allow_remote=settings.hybrid.encoder == "server")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "calibrate", *VARIANTS])
    for name in ("config", "corpus"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("cases", "lock", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--key", type=Path)
    args = parser.parse_args()
    if is_paused() or (args.output and args.output.exists()):
        parser.error("paused or output already exists")
    config = load_config(args.config)
    if args.action == "build":
        print(json.dumps(build_copy(config, read(args.corpus))))
        return
    if not (args.output and args.lock and args.cases):
        parser.error("--cases, --lock and --output are required")
    options = config.recall_settings().hybrid
    if not config.recall_settings().enabled or options.mode == "off":
        parser.error("chunk recall disabled")
    budget = config.recall_settings().prompt_budget_codepoints
    corpus, lock = read(args.corpus), read(args.lock)
    allowed = allowed_documents(config.memory_root, config.data["character"]["constitution_path"])
    with closing(open_db_readonly(config.db_path)) as conn:
        if args.action == "calibrate":
            cases = read(args.cases)["cases"]
            if lock["calibration"] != digest(cases):
                parser.error("calibration cases changed")
            check_inputs(conn, corpus, cases, config)
            out = calibrate(conn, cases, options, allowed, progress=print, budget=budget,
                            modes=MODES[:MODES.index(options.mode) + 1])
        else:
            if not args.key:
                parser.error("--key is required for replay")
            cases = load_test(corpus, read(args.cases), read(args.key), lock)
            check_inputs(conn, corpus, cases, config)
            if budget != lock["budget"]:
                parser.error("context budget changed")
            out = replay(conn, corpus, cases, replace(options, mode=VARIANTS[args.action]), allowed,
                         progress=print, budget=budget)
        check_inputs(conn, corpus, cases, config)
    save(args.output, out)


if __name__ == "__main__":
    main()
