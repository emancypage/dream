"""Score paired Dream replays and prepare an offline blind review sheet."""
from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict

from recall_benchmark import contains_fact, digest


CHANNELS = ("hook", "pl", "en")
SEED = 20261213
BOOTSTRAP_DRAWS = 10_000


def _validate(variants, cases, primary):
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("empty case list or duplicate case ID")
    if primary == "B" or "B" not in variants or primary not in variants:
        raise ValueError("report requires baseline B and a distinct primary variant")
    questions = digest(cases)
    corpus = variants["B"]["corpus"]
    ids = {case["id"] for case in cases}
    for variant, run in variants.items():
        if variant not in {"A", "B", "C", "D", "E", "F", "G"}:
            raise ValueError("unknown replay variant")
        if run["corpus"] != corpus or run["questions"] != questions:
            raise ValueError("replays must use the same frozen corpus and questions")
        if run["records"].keys() != ids or any(set(row) != set(CHANNELS) for row in run["records"].values()):
            raise ValueError("replay must cover every case in all three formulations")
    for case in cases:
        required = case["required"]
        if not isinstance(required, list) or any(
            not isinstance(group, list) or not group or
            any(not isinstance(phrase, str) or not phrase.strip() for phrase in group)
            for group in required
        ):
            raise ValueError("each required evidence group needs a non-empty phrase")
    return corpus, questions


def _blind(case, formulation, row):
    item = dict(question=case["question"] if formulation == "hook" else case[formulation],
                answer=case.get("answer"), required=case["required"],
                passages=[dict(text=block["text"]) for block in row["blocks"]])
    return dict(id=digest(item), **item, verdict=None)


def _score(case, row, review=None):
    passages = row["blocks"]
    expected = bool(case["required"])
    empty = not passages
    forbidden = set(case.get("forbidden", ()))
    wrong = any(block["id"] in forbidden for block in passages)
    relevant = set(case.get("relevant", ()))
    visible = any(block["id"] in relevant for block in passages)
    evidence_text = "\n\n".join(block["text"] for block in passages)
    if review is None:
        evidence = contains_fact(evidence_text, case["required"])
    else:
        evidence = review
    fact = evidence and not wrong and not empty
    hit = fact if expected else empty
    if hit:
        stage = "hit" if expected else "empty"
    elif wrong:
        stage = "forbidden"
    elif not expected:
        stage = "unexpected"
    elif visible:
        stage = "excerpt"
    elif row["selected"]:
        stage = "budget"
    elif row["candidate"]:
        stage = "rank_or_threshold"
    else:
        stage = "absent_from_pool"
    return dict(hit=hit, empty=empty, forbidden=wrong, nominal=visible, false_hit=visible and not fact,
                candidate=row["candidate"], selected=row["selected"], top20=row.get("top20"),
                stage=stage, reviewed=review is not None, chars=row["chars"], ms=row["ms"],
                fallback_reason=row.get("fallback_reason"), stages=row.get("stages", {}))


def _category(case):
    return case.get("category") or "unknown"


def _special(case):
    return _category(case) in {"conflict", "multi"}


def _review_sheet(variants, cases, primary):
    required = []
    matched = []
    for case in sorted(cases, key=lambda case: case["id"]):
        left, right = (variants[variant]["records"][case["id"]] for variant in ("B", primary))
        if _special(case):
            required.extend((case, channel, run[channel]) for run in (left, right) for channel in CHANNELS)
        elif _score(case, left["hook"])["hit"] != _score(case, right["hook"])["hit"]:
            required.extend((case, "hook", run["hook"]) for run in (left, right))
        else:
            matched.append((case, left["hook"], right["hook"]))
    rng = random.Random(SEED)
    for case, left, right in rng.sample(matched, math.ceil(len(matched) / 10)):
        required.extend(((case, "hook", left), (case, "hook", right)))
    items = {}
    for case, channel, row in required:
        item = _blind(case, channel, row)
        items[item["id"]] = item
    unique = [items[item_id] for item_id in sorted(items)]
    rng.shuffle(unique)
    return unique


def review_sheet(variants, cases, *, primary="G"):
    """Return unique, shuffled review items with study inputs and text only."""
    _validate(variants, cases, primary)
    return _review_sheet(variants, cases, primary)


def _reviews(sheet, reviews):
    expected = {item["id"]: item for item in sheet}
    if reviews is None:
        return {}
    if not isinstance(reviews, list):
        raise ValueError("reviews must be a list of original review items with verdicts")
    verdicts = {}
    for item in reviews:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("invalid review item")
        item_id = item["id"]
        original = expected.get(item_id)
        if original is None or item_id in verdicts:
            raise ValueError("review item is unknown or duplicated")
        verdict = item.get("verdict")
        if dict(item, verdict=None) != original or (verdict is not None and type(verdict) is not bool):
            raise ValueError("review requires unchanged content and a boolean or null verdict")
        verdicts[item_id] = verdict
    return {item_id: verdict for item_id, verdict in verdicts.items() if verdict is not None}


def _rate(count, total):
    return count / total if total else None


def _p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None


def _metrics(cases, rows):
    values = [rows[case["id"]] for case in cases]
    positive = [rows[case["id"]] for case in cases if case["required"]]
    negative = [rows[case["id"]] for case in cases if not case["required"]]
    top20 = [row["top20"] for row in positive if row["top20"] is not None]
    hits = sum(row["hit"] for row in positive)
    false_results = sum(not row["empty"] for row in negative)
    correct = hits + len(negative) - false_results
    return dict(n=len(values), correct=correct, accuracy=_rate(correct, len(values)),
                positive=len(positive), negative=len(negative), hits=hits,
                hit_rate=_rate(hits, len(positive)), false_results=false_results,
                false_result_rate=_rate(false_results, len(negative)), empty_negative=len(negative) - false_results,
                empty_positive=sum(row["empty"] for row in positive),
                candidate_hits=sum(row["candidate"] for row in positive),
                selected_hits=sum(row["selected"] for row in positive),
                top20_hits=sum(top20), top20_n=len(top20), top20_rate=_rate(sum(top20), len(top20)),
                forbidden=sum(row["forbidden"] for row in values),
                nominal=sum(row["nominal"] for row in values), false_hit=sum(row["false_hit"] for row in values),
                reviewed=sum(row["reviewed"] for row in values),
                p95_ms=_p95([row["ms"] for row in values]),
                mean_chars=statistics.mean(row["chars"] for row in values) if values else None,
                loss_stages=dict(Counter(row["stage"] for row in values if not row["hit"])),
                fallbacks=dict(Counter(row["fallback_reason"] for row in values if row["fallback_reason"])))


def _breakdown(cases, rows, key):
    groups = defaultdict(list)
    for case in cases:
        groups[case.get(key) or "unknown"].append(case)
    return {name: _metrics(group, rows) for name, group in sorted(groups.items())}


def _channel_metrics(cases, rows, holdout):
    metrics = _metrics(cases, rows)
    metrics["by_category"] = _breakdown(cases, rows, "category")
    metrics["by_language"] = _breakdown(cases, rows, "lang")
    metrics["by_project"] = _breakdown(cases, rows, "project")
    metrics["holdout"] = _metrics([case for case in cases if case["id"] in holdout], rows)
    stage_values = defaultdict(list)
    for row in rows.values():
        for stage, ms in row["stages"].items():
            if stage.endswith("_ms") and isinstance(ms, (float, int)):
                stage_values[stage].append(ms)
    metrics["stage_p95_ms"] = {stage: _p95(values) for stage, values in sorted(stage_values.items())}
    return metrics


def _bootstrap(groups, size):
    rng = random.Random(SEED)
    samples = [0.0] * BOOTSTRAP_DRAWS
    for category in sorted(groups):
        strata = tuple(groups[category].values())
        group_size = len(strata)
        weight = sum(n for _, n in strata) / size
        rates = {total / n for total, n in strata}
        if len(rates) == 1:
            rate = rates.pop() * weight
            samples = [sample + rate for sample in samples]
            continue
        for i in range(BOOTSTRAP_DRAWS):
            total, n = map(sum, zip(*rng.choices(strata, k=group_size)))
            samples[i] += total / n * weight
    samples.sort()
    return [samples[249], samples[9749]]


def _compare(cases, left, right):
    deltas = {case["id"]: int(right[case["id"]]["hit"]) - int(left[case["id"]]["hit"]) for case in cases}
    strata = defaultdict(lambda: defaultdict(lambda: (0, 0)))
    for case in cases:
        group = case.get("fact_group") or case["id"]
        category = _category(case)
        total, n = strata[category][group]
        strata[category][group] = total + deltas[case["id"]], n + 1
    confidence = _bootstrap(strata, len(cases)) if deltas else None
    outcomes = Counter(deltas.values())
    gain = _rate(sum(deltas.values()), len(deltas))
    return dict(n=len(deltas), wins=outcomes[1], ties=outcomes[0], losses=outcomes[-1], gain=gain,
                gain_pp=None if gain is None else gain * 100,
                ci95=confidence, ci95_pp=None if confidence is None else [x * 100 for x in confidence],
                lost_ids=[case_id for case_id, delta in deltas.items() if delta == -1])


def _switch_criteria(metrics, pairs, primary):
    before = metrics["B"]["hook"]
    selected = metrics[primary]["hook"]
    english = metrics[primary]["en"]
    pair = pairs["B" + primary]["hook"]["positive"]
    identifiers = selected["by_category"].get("identifier")
    long = selected["by_category"].get("long")
    return dict(
        hit_gain=pair["gain"] >= .10 if pair["gain"] is not None else None,
        confidence=pair["ci95"][0] > 0 if pair["ci95"] is not None else None,
        negative_results=(selected["false_result_rate"] <= .20 and
                          selected["false_result_rate"] <= before["false_result_rate"])
        if selected["negative"] else None,
        en_hit_rate=all(metrics[k]["en"]["hits"] - english["hits"] <= .02 * english["positive"] for k in "AB")
        if english["positive"] and "A" in metrics else None,
        identifiers=identifiers["hits"] >= before["by_category"]["identifier"]["hits"] if identifiers else None,
        long_documents=long["hits"] >= 12 if long and long["positive"] >= 15 else None,
        p95_ms=selected["p95_ms"] <= 1500,
    )


def report(variants, cases, *, primary="G", reviews=None, holdout=()):
    """Return aggregate scores, paired contrasts and aggregate review status."""
    corpus, questions = _validate(variants, cases, primary)
    by_id = {case["id"]: case for case in cases}
    holdout = set(holdout)
    if holdout - by_id.keys():
        raise ValueError("project holdout contains unknown case IDs")
    sheet = _review_sheet(variants, cases, primary)
    verdicts = _reviews(sheet, reviews)
    rows = {}
    for variant, run in sorted(variants.items()):
        rows[variant] = {channel: {} for channel in CHANNELS}
        for case_id, formulations in run["records"].items():
            case = by_id[case_id]
            for channel, row in formulations.items():
                verdict = verdicts.get(_blind(case, channel, row)["id"]) if verdicts else None
                rows[variant][channel][case_id] = _score(case, row, verdict)
    metrics = {variant: {channel: _channel_metrics(cases, channel_rows, holdout)
                         for channel, channel_rows in formulation_rows.items()}
               for variant, formulation_rows in rows.items()}
    populations = dict(positive=[case for case in cases if case["required"]],
                       negative=[case for case in cases if not case["required"]])
    contrasts = {variant + primary for variant in variants if variant != primary}
    pairs = {pair: {channel: {population: _compare(group, rows[pair[0]][channel], rows[pair[1]][channel])
                              for population, group in populations.items()}
                    for channel in CHANNELS}
             for pair in sorted(contrasts)}
    return dict(corpus=corpus, questions=questions, primary=primary, metrics=metrics, pairs=pairs,
                positive=len(populations["positive"]), negative=len(populations["negative"]),
                criteria=_switch_criteria(metrics, pairs, primary),
                review=dict(total=len(sheet), completed=len(verdicts), complete=len(sheet) == len(verdicts)))
