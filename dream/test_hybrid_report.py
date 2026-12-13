import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hybrid_report


def _case(case_id, required, **extra):
    return dict(id=case_id, question=f"Pytanie {case_id}?", pl=f"polski {case_id}", en=f"English {case_id}",
                required=required, relevant=["source-key"] if required else [],
                **(dict(answer="Dwie kontrole po zakończeniu testu." if required else None,
                        category="decision" if required else "unknown_detail", project="restricted-project",
                        lang="en") | extra))


def _row(*text, block_id="source-key", top20=None, elapsed=20):
    row = dict(blocks=[dict(id=block_id, text=passage, project="restricted-project", kind="approved_memory")
                       for passage in text], candidate=bool(text), selected=bool(text),
               chars=sum(map(len, text)), ms=elapsed, stages={"search_ms": elapsed - 1})
    if top20 is not None:
        row["top20"] = top20
    return row


def _run(cases, case_rows):
    return dict(corpus="snapshot-hash", questions=hybrid_report.digest(cases), records={
        case["id"]: {channel: case_rows[case["id"]] for channel in hybrid_report.CHANNELS}
        for case in cases})


def test_reports_multi_passage_hits_false_results_and_data_coverage():
    cases = [_case("multi", [["2", "two"], ["after the test"]], category="multi"),
             _case("wrong", [], forbidden=["outdated"])]
    baseline = _run(cases, {"multi": _row("two checks"), "wrong": _row()})
    primary = _run(cases, {"multi": _row("2 checks", "after the test", top20=True, elapsed=30),
                           "wrong": _row("Wrong detail", block_id="outdated", elapsed=45)})
    summary = hybrid_report.report({"B": baseline, "G": primary}, cases, holdout=["multi"])
    hook = summary["metrics"]["G"]["hook"]
    assert (hook["hits"], hook["false_results"], hook["accuracy"]) == (1, 1, .5)
    assert (hook["top20_hits"], hook["top20_n"], hook["top20_rate"]) == (1, 1, 1.0)
    assert summary["metrics"]["B"]["hook"]["top20_rate"] is None
    assert hook["by_language"]["en"]["forbidden"] == 1
    assert hook["by_category"]["multi"]["hits"] == hook["holdout"]["hits"] == 1
    assert hook["by_project"]["restricted-project"]["false_results"] == 1
    assert hook["p95_ms"] == 45 and hook["stage_p95_ms"]["search_ms"] == 44
    pair = summary["pairs"]["BG"]["hook"]
    assert (pair["positive"]["wins"], pair["positive"]["gain_pp"], pair["positive"]["ci95_pp"]) == (1, 100, [100, 100])
    assert pair["negative"]["losses"] == 1
    assert not summary["criteria"]["negative_results"]


def test_blind_sheet_is_stable_and_only_contains_evidence_and_expected_answer():
    cases = [_case("diff", [["two"]]), _case("multi", [["two"]], category="multi")]
    cases += [_case(f"match{i}", [["two"], ["test"]]) for i in range(20)]
    baseline_rows = {case["id"]: _row("two checks after the test") for case in cases}
    baseline_rows["diff"] = _row()
    primary_rows = dict(baseline_rows, diff=_row("two checks"))
    variants = {"B": _run(cases, baseline_rows), "G": _run(cases, primary_rows)}
    sheet = hybrid_report.review_sheet(variants, cases)
    assert sheet == hybrid_report.review_sheet(dict(reversed(list(variants.items()))), cases)
    assert len(sheet) == 7
    assert len({item["id"] for item in sheet}) == 7
    assert all(set(item) == {"id", "question", "answer", "required", "passages", "verdict"} for item in sheet)
    assert {item["question"] for item in sheet if "multi" in item["question"]} == {
        "Pytanie multi?", "polski multi", "English multi"}
    assert all(item["answer"] == cases[0]["answer"] for item in sheet)
    assert "source-key" not in json.dumps(sheet)
    assert "restricted-project" not in json.dumps(sheet)


def test_review_verdict_is_tied_to_unchanged_content_and_cannot_override_forbidden():
    case = _case("conflict", [["two"]], category="conflict", forbidden=["outdated"])
    cases = [case]
    variants = {"B": _run(cases, {"conflict": _row("a pair of checks")}),
                "G": _run(cases, {"conflict": _row("two checks", block_id="outdated")})}
    sheet = hybrid_report.review_sheet(variants, cases)
    edited = [dict(item, verdict=True) for item in sheet if item["question"] == case["question"]]
    summary = hybrid_report.report(variants, cases, reviews=edited)
    assert summary["metrics"]["B"]["hook"]["hits"] == 1
    assert summary["metrics"]["G"]["hook"]["hits"] == 0
    assert summary["review"] == dict(total=6, completed=2, complete=False)
    with pytest.raises(ValueError, match="unchanged content"):
        hybrid_report.report(variants, cases, reviews=[dict(edited[0], passages=[])])
    with pytest.raises(ValueError, match="unchanged content"):
        hybrid_report.report(variants, cases, reviews=[dict(edited[0], verdict=1)])
    with pytest.raises(ValueError, match="duplicated"):
        hybrid_report.report(variants, cases, reviews=[edited[0], edited[0]])


def test_comparison_resamples_fact_groups_within_fixed_category_shares():
    cases = [_case("win", [["two"]], fact_group="one-intent"),
             _case("loss", [["two"]], fact_group="one-intent"),
             _case("other", [["two"]], category="identifier")]
    baseline = _run(cases, {"win": _row(), "loss": _row("two"), "other": _row()})
    primary = _run(cases, {"win": _row("two"), "loss": _row(), "other": _row("two")})
    summary = hybrid_report.report({"B": baseline, "F": primary}, cases, primary="F")
    pair = summary["pairs"]["BF"]["hook"]["positive"]
    assert (pair["wins"], pair["ties"], pair["losses"], pair["lost_ids"]) == (2, 0, 1, ["loss"])
    assert pair["ci95"] == [1 / 3, 1 / 3]


def test_comparison_rejects_mismatched_corpus_questions_or_formulations():
    cases = [_case("x", [["two"]])]
    run = _run(cases, {"x": _row()})
    for variant in (dict(run, corpus="other"), dict(run, questions="other")):
        with pytest.raises(ValueError, match="frozen corpus and questions"):
            hybrid_report.report({"B": run, "G": variant}, cases)
    missing = dict(run, records={"x": {"hook": _row()}})
    with pytest.raises(ValueError, match="three formulations"):
        hybrid_report.report({"B": run, "G": missing}, cases)
