"""Offline lexical recall comparison. Run with PYTHONPATH pointing at a trusted Dream revision."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import time
from contextlib import closing
from pathlib import Path

from config import load_config
from dream import _open_ephemeral_eval_db
from eval_build import check_output_path, collect_eval_documents, write_private_json
from pause_control import is_paused
from recall_context import (_load_calibrations, recall_for_agent, retrieve, run_context)
from recall_documents import is_retained_document
from recall_eval import (_canonical, _default_settings, _ensure_documents,
                         _ranked_metrics, _run_queries)
from recall_render import RECALL_MARKER, _block_header
from recall_types import RecallQuery
from retention_policy import load_retention_policy
from storage import open_db_readonly


def digest(obj):
    return hashlib.sha256(_canonical(obj)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    path = check_output_path(path)
    if path.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or path.exists():
        raise ValueError("use a new private output path outside the repository")
    write_private_json(path, data)


def snapshot(config, historical):
    with closing(open_db_readonly(config.db_path)) as conn:
        documents, _ = collect_eval_documents(conn, config.memory_root, config=config)
        calibration = _load_calibrations(conn).get("lexical")
    if not calibration or calibration["fixture_sha256"] != digest(historical):
        raise ValueError("expected the fixture used for the active lexical calibration")
    excluded = sorted({doc for q in historical["queries"] for doc in q["relevant"]})
    return dict(documents=documents, calibration=calibration, excluded_targets=excluded)


def retained(data, config):
    policy = load_retention_policy(config.memory_root)
    return [row for row in data["documents"]
        if row["source_kind"] in ("approved_memory", "distilled_summary") and is_retained_document(
            row, policy=policy, memory_root=config.memory_root,
            constitution_path=config.data["character"]["constitution_path"]
        )]


def historical_sample(data, config):
    docs = retained(data, config)
    ids = {x["id"] for x in docs}
    policy = load_retention_policy(config.memory_root)
    questions = [q for q in data["queries"] if set(q["relevant"]) <= ids
                 and not policy.excludes(text=q["query"])]
    return dict(documents=docs, queries=questions)


def regression_diff(old, new):
    a, b = old["records"], new["records"]
    if old["corpus"] != new["corpus"] or a.keys() != b.keys():
        raise ValueError("different regression inputs")
    return dict(old=old["metrics"], new=new["metrics"], omitted=new["omitted"],
                selection_changed=[i for i in a if a[i]["selection"] != b[i]["selection"]],
                lost=[i for i in a if a[i]["hit"] and not b[i]["hit"]],
                gained=[i for i in a if not a[i]["hit"] and b[i]["hit"]])


def regression(data, conn):
    _ensure_documents(conn, data["documents"])
    outcomes = _run_queries(data, conn, _default_settings(), {})
    by_language = {}
    for lang in sorted({o["language"] for o in outcomes}):
        rows = [o for o in outcomes if o["language"] == lang]
        first, _, fifth, mrr = _ranked_metrics(rows)
        by_language[lang] = dict(n=len(rows), first=first, fifth=fifth, mrr=mrr,
                                 forbidden=sum(o["forbidden"] for o in rows))
    records = {q["id"]: dict(selection=digest(o["selected_ids"]), hit=bool(o["ranks"]),
                             delivered=o["delivered_ids"]) for q, o in zip(data["queries"], outcomes)}
    if len(records) != len(outcomes):
        raise ValueError("duplicate regression question")
    return dict(corpus=digest(data), metrics=by_language, records=records)


def normalize(text):
    return " ".join(text.casefold().split())


def contains_fact(text, required):
    normalized = normalize(text)
    return bool(required) and all(any(normalize(x) in normalized for x in group) for group in required)


def validate_cases(data, cases):
    docs = {x["id"]: x for x in data["documents"]}
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("empty set or duplicate question ID")
    for case in cases:
        required = case["required"]
        targets = set(case["relevant"])
        if not all(3 <= len(case[k].split()) <= 8 for k in ("pl", "en")):
            raise ValueError("queries require 3-8 words")
        if not case["question"].strip() or not isinstance(required, list) or bool(targets) != bool(required):
            raise ValueError("expected evidence for answerable questions only")
        if any(not isinstance(g, list) or not g or any(not s.strip() for s in g) for g in required):
            raise ValueError("expected non-empty groups of evidence phrases")
        if targets & set(data["excluded_targets"]) or not targets <= docs.keys():
            raise ValueError("target excluded, absent or used for calibration")
        if targets and not any(contains_fact(docs[i]["text"], required) for i in targets):
            raise ValueError("missing expected evidence in source for " + case["id"])


def measure(conn, settings, config, calibration, case, language):
    hook = language == "hook"
    text = case["question" if hook else language]
    cwd, project = case.get("cwd"), case.get("project")
    query = RecallQuery(text, None, "prompt" if hook else "agent-query", cwd, (project,) if project else (),
                        settings.prompt_budget_codepoints, frozenset(), False)
    paths = dict(memory_root=config.memory_root, constitution_path=config.data["character"]["constitution_path"])
    start = time.perf_counter()
    if hook:
        result = run_context(conn, query, settings, **paths)
    else:
        result = recall_for_agent(conn, settings, query_text=text, cwd=cwd, project_slug=project, limit=5,
                                  budget_codepoints=query.requested_codepoint_budget, **paths)
    elapsed = (time.perf_counter() - start) * 1000
    if result.mode != "lexical" or result.calibration_version != calibration["calibration_version"]:
        raise ValueError("unexpected retrieval mode or calibration")
    # Replay selection outside the timer. The agent result exposes only the blocks that fit.
    before = retrieve(conn, query, settings, {"lexical": calibration})
    selected = [c.document.id for c in before.selected]
    targets = set(case["relevant"])
    context = result.rendered_context
    blocks = []
    rest = context
    for candidate in result.selected:
        doc = candidate.document
        header = _block_header(doc)
        if not rest.startswith(header):
            if hook:
                continue
            raise ValueError("missing provenance")
        body, sep, rest = rest[len(header):].partition("\n\n" + RECALL_MARKER)
        if sep:
            rest = RECALL_MARKER + rest
        blocks.append(dict(id=doc.id, project=doc.project_slug, kind=doc.source_kind, text=body))
    if rest or len(context) > query.requested_codepoint_budget:
        raise ValueError("unaccounted output")
    return dict(blocks=blocks, chars=len(context), ms=elapsed, selection=digest(selected),
                candidate=any(c.document.id in targets for c in before.candidates),
                selected=bool(targets.intersection(selected if hook else selected[:5])))


def replay(data, cases, conn, config):
    validate_cases(data, cases)
    if len(retained(data, config)) != len(data["documents"]):
        raise ValueError("retention changed, create a new snapshot")
    policy = load_retention_policy(config.memory_root)
    if any(policy.excludes(text=json.dumps(c, ensure_ascii=False)) for c in cases):
        raise ValueError("case excluded by retention")
    _ensure_documents(conn, data["documents"])
    calibration = data["calibration"]
    conn.execute("INSERT INTO recall_calibrations(mode, calibration_version, threshold, fixture_sha256, created_at) "
                 "VALUES ('lexical', :calibration_version, :threshold, :fixture_sha256, CURRENT_TIMESTAMP)", calibration)
    conn.commit()
    conn.execute("PRAGMA query_only=ON")
    settings = _default_settings()
    records = {}
    for case in cases:
        records[case["id"]] = {lang: measure(conn, settings, config, calibration, case, lang)
                               for lang in ("pl", "en", "hook")}
    return dict(corpus=digest(data), questions=digest(cases), calibration=calibration, records=records)


def variants(old, new, cases):
    if old["corpus"] != new["corpus"] or old["questions"] != new["questions"] or new["questions"] != digest(cases):
        raise ValueError("question set or calibrated corpus changed")
    for case in cases:
        key = case["id"]
        a, b = old["records"][key], new["records"][key]
        for lang in ("pl", "en", "hook"):
            if a[lang]["selection"] != b[lang]["selection"]:
                raise ValueError("selection changed for " + key)
        yield case, {"A": a["pl"], "B": b["pl"], "C": a["en"], "D": b["en"],
                     "hook_old": a["hook"], "hook_new": b["hook"]}


def blind(case, row):
    body = [{"project": b["project"], "text": b["text"]} for b in row["blocks"]]
    return {"question": case["question"], "required": case["required"], "passages": body}


def review_sheet(old, new, cases):
    questions = {}
    for case, rows in variants(old, new, cases):
        if not case["required"]:
            continue
        for row in rows.values():
            item = blind(case, row)
            if item["passages"]:
                questions[digest(item)] = item
    items = list(questions.items())
    random.Random(20261212).shuffle(items)
    return {k: dict(item, verdict=None) for k, item in items}


FIELD = re.compile(r'\b(?:decisions|open_threads|user_facts|summary|preferences|references|projects)"\s*:')


def score(case, row, reviews):
    passages = row["blocks"]
    expected = bool(case["required"])
    evidence = any(contains_fact(b["text"], case["required"]) for b in passages)
    wrong = any(b["id"] in case.get("forbidden", ()) for b in passages)
    item = blind(case, row)
    review = reviews.get(digest(item), {})
    verdict = review.get("verdict")
    if verdict is not None:
        if type(verdict) is not bool or any(review.get(k) != v for k, v in item.items()):
            raise ValueError("review must contain the original question, passages and a boolean verdict")
        evidence = verdict
    visible = any(b["id"] in case["relevant"] for b in passages)
    leaked = sum(bool(FIELD.search(b["text"])) for b in passages if b["kind"] == "distilled_summary")
    fact = evidence and not wrong and bool(passages)
    reason = ("hit" if fact else "forbidden" if wrong else "excerpt" if visible else
              "budget" if row["selected"] else "rank" if row["candidate"] else "absent")
    return dict(hit=fact if expected else not passages, empty=not passages, forbidden=wrong,
                nominal=visible, false_hit=visible and not fact, json=leaked, stage=reason,
                reviewed=verdict is not None,
                blank=sum(not b["text"].strip() for b in passages), chars=row["chars"], ms=row["ms"])


def compare(left, right):
    delta = [int(y["hit"]) - int(x["hit"]) for x, y in zip(left, right, strict=True)]
    rng = random.Random(20261212)
    means = sorted(sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(10000))
    return dict(wins=delta.count(1), ties=delta.count(0), losses=delta.count(-1),
                gain=sum(delta) / len(delta), ci95=[means[249], means[9749]])


def report(old, new, cases, reviews=None):
    if reviews and reviews.keys() != review_sheet(old, new, cases).keys():
        raise ValueError("review sheet does not match these runs")
    rows = {case["id"]: {k: score(case, row, reviews or {}) for k, row in group.items()}
            for case, group in variants(old, new, cases)}
    positive = [c["id"] for c in cases if c["required"]]
    negative = [c["id"] for c in cases if not c["required"]]
    if not positive or not negative:
        raise ValueError("report requires both positive and negative questions")
    metrics = {}
    for k in next(iter(rows.values())):
        column = [r[k] for r in rows.values()]
        times = sorted(r["ms"] for r in column)
        metrics[k] = dict(hits=sum(rows[i][k]["hit"] for i in positive),
                          by_category={group: sum(rows[c["id"]][k]["hit"] for c in cases
                                                  if c.get("category") == group)
                                       for group in sorted({c["category"] for c in cases if "category" in c})},
                          empty_negative=sum(rows[i][k]["empty"] for i in negative),
                          empty_positive=sum(rows[i][k]["empty"] for i in positive),
                          p95_ms=times[math.ceil(.95 * len(times))-1],
                          mean_chars=statistics.mean(r["chars"] for r in column),
                          **{m: sum(r[m] for r in column) for m in ("nominal", "false_hit", "json", "blank", "forbidden", "reviewed")})
    pairs = {}
    for x, y in ("AB", "AC", "BD", "CD", "AD"):
        pairs[x+y] = compare([rows[i][x] for i in positive], [rows[i][y] for i in positive])
        pairs[x+y]["lost_ids"] = [i for i in positive if rows[i][x]["hit"] and not rows[i][y]["hit"]]
    criteria = dict(language_gain=pairs["BD"]["gain"] >= .05,
                    confidence=pairs["BD"]["ci95"][0] > 0,
                    empty_results=metrics["D"]["empty_negative"] >= max(metrics[k]["empty_negative"] for k in "AB"),
                    clean_text=not any(metrics[k]["json"] or metrics[k]["blank"] for k in "BD"))
    return dict(positive=len(positive), negative=len(negative), corpus=old["corpus"], questions=old["questions"],
                calibration=old["calibration"], criteria=criteria,
                metrics=metrics, pairs=pairs, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for command in ("snapshot", "regression", "regression-diff", "replay", "blind", "report"):
        p = commands.add_parser(command)
        if command in ("blind", "report", "regression-diff"):
            p.add_argument("--old", required=True, type=Path)
            p.add_argument("--new", required=True, type=Path)
        else:
            p.add_argument("--fixture", required=True, type=Path)
        if command in ("replay", "blind", "report"):
            p.add_argument("--cases", required=True, type=Path)
        if command == "report":
            p.add_argument("--reviews", type=Path)
        p.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if is_paused():
        parser.error("Dream paused")
    config = load_config()
    if args.action == "snapshot":
        result = snapshot(config, read(args.fixture))
    elif args.action == "regression":
        data = read(args.fixture)
        sample = historical_sample(data, config)
        with closing(_open_ephemeral_eval_db()) as conn:
            result = regression(sample, conn)
        result["omitted"] = {k: len(data[k])-len(sample[k]) for k in ("documents", "queries")}
    elif args.action == "regression-diff":
        result = regression_diff(read(args.old), read(args.new))
    elif args.action == "replay":
        with closing(_open_ephemeral_eval_db()) as conn:
            result = replay(read(args.fixture), read(args.cases)["cases"], conn, config)
    else:
        inputs = read(args.old), read(args.new), read(args.cases)["cases"]
        result = review_sheet(*inputs) if args.action == "blind" else report(
            *inputs, reviews=read(args.reviews) if args.reviews else None)
    save(args.output, result)
    print(json.dumps(result.get("metrics", {"sha256": digest(result)})))


if __name__ == "__main__":
    main()
