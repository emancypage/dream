import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from config import load_config
from dream import _open_ephemeral_eval_db

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import recall_benchmark as benchmark
import recall_probes as probes


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setenv("DREAM_MEMORY_ROOT", str(tmp_path / "memory"))
    monkeypatch.setenv("DREAM_CONTROL_STATE_DIR", str(tmp_path / "control"))
    config = load_config(tmp_path / "none.toml")
    data = dict(documents=[
        dict(id="doc1", project_slug=None, text=json.dumps({"summary": "Atlas requires two successful restores.", "user_facts": []}),
             source_kind="distilled_summary", trust_level="model_distilled", source_path="distilled:atlas"),
        dict(id="doc2", project_slug=None, text="Other unrelated text.", source_kind="approved_memory", trust_level="user_approved",
             source_path="extra.md")],
        calibration=dict(threshold=0.001, calibration_version="fixed", fixture_sha256="synthetic"),
        excluded_targets=["doc2"])
    cases = [dict(id="positive", question="Kiedy usunąć kopię Atlas?", pl="Atlas usunięcie kopii",
                  en="Atlas backup deletion", required=[["two", "2"], ["successful restores"]], relevant=["doc1"]),
             dict(id="negative", question="Co słychać u Zety?", pl="Zeta plan dnia",
                  en="Zeta day schedule", required=[], relevant=[])]
    return data, cases, config


def test_replay_with_frozen_threshold_and_blind_review(sample, tmp_path):
    data, cases, config = sample
    with _open_ephemeral_eval_db() as conn:
        result = benchmark.replay(data, cases, conn, config)
    blind = benchmark.review_sheet(result, result, cases)
    assert len(blind) == 1
    key, entry = next(iter(blind.items()))
    assert set(entry) == {"question", "required", "verdict", "passages"}
    assert "doc1" not in json.dumps(entry)
    assert entry["passages"][0]["text"] == "Atlas requires two successful restores."
    summary = benchmark.report(result, result, cases)
    assert summary["pairs"]["BD"]["ci95"] == [0, 0]
    assert all(m["hits"] == m["empty_negative"] == 1 for m in summary["metrics"].values())
    entry["verdict"] = False
    assert benchmark.report(result, result, cases, blind)["metrics"]["D"]["hits"] == 0
    data["calibration"]["threshold"] = 1.0
    with _open_ephemeral_eval_db() as conn:
        high = benchmark.replay(data, cases, conn, config)
    assert not high["records"]["positive"]["en"]["blocks"]
    with pytest.raises(ValueError, match="corpus changed"):
        benchmark.report(high, result, cases)


def test_nominal_match_without_a_fact_fails_and_other_source_can_answer(sample):
    _, cases, _ = sample
    case = cases[0]
    row = dict(blocks=[dict(id="doc1", project=None, kind="distilled_summary", text='user_facts": []}')],
               ms=1, chars=16, candidate=True, selected=True)
    score = benchmark.score(case, row, {})
    assert score["false_hit"] and not score["hit"] and score["stage"] == "excerpt"
    row["blocks"][0]["text"] = "Atlas has two incomplete restores."
    assert not benchmark.score(case, row, {})["hit"]
    row["blocks"][0].update(id="alternative", text="Atlas has 2 successful restores.")
    assert benchmark.score(case, row, {})["hit"]
    assert not benchmark.score(dict(case, forbidden=["alternative"]), row, {})["hit"]
    assert not benchmark.score(cases[1], row, {})["hit"]


def test_holdout_and_retention_are_enforced(sample):
    data, cases, config = sample
    with pytest.raises(ValueError, match="calibration"):
        benchmark.validate_cases(data, [dict(cases[0], relevant=["doc2"])])
    bad = dict(cases[0], required=[[]])
    with pytest.raises(ValueError, match="evidence"):
        benchmark.validate_cases(data, [bad])
    config.memory_root.mkdir()
    (config.memory_root / ".dream-retention.json").write_text(json.dumps({"text_markers": ["Atlas"]}))
    with pytest.raises(ValueError, match="retention changed"):
        benchmark.replay(data, cases, _open_ephemeral_eval_db(), config)


def test_differences_are_paired_and_selection_drift_is_rejected(sample):
    data, cases, config = sample
    result = benchmark.replay(data, cases, _open_ephemeral_eval_db(), config)
    changed = copy.deepcopy(result)
    changed["records"]["positive"]["en"]["blocks"] = []
    assert benchmark.report(result, changed, cases)["pairs"]["CD"]["losses"] == 1
    changed["records"]["positive"]["en"]["selection"] = "different"
    with pytest.raises(ValueError, match="selection changed"):
        benchmark.report(result, changed, cases)


@pytest.mark.parametrize("channel", ["mcp", "cli"])
def test_synthetic_session_is_pinned_before_starting_codex(monkeypatch, channel):
    real = subprocess.run

    def fake(args, **kw):
        if args[0] != "codex":
            return real(args, **kw)
        assert args[args.index("-s")+1] == "read-only"
        assert "--ephemeral" in args and "--ignore-user-config" in args
        assert Path(kw["env"]["CLAUDE_DREAM_DB"]).parent == Path(kw["env"]["HOME"])
        assert ("mcp_servers.dream.required=true" in args) == (channel == "mcp")
        item = (dict(type="mcp_tool_call", tool="recall_search", arguments={"query": "Atlas backup deletion"},
                     status="completed") if channel == "mcp" else
                dict(type="command_execution", command="dream recall 'Atlas backup deletion'", exit_code=0))
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(dict(type="item.completed", item=item)))

    monkeypatch.setattr(subprocess, "run", fake)
    result = probes.run(channel, 0, "test-model")
    assert result["success"] and result["identifier"] and result["length"] and result["actual"] == channel


def test_regression_detects_dropped_result_and_preserves_input_identity(sample):
    data, _, config = sample
    data["queries"] = [dict(id="atlas", query="atlas", language="en", relevant=["doc1"])]
    original = benchmark.regression(benchmark.historical_sample(data, config), _open_ephemeral_eval_db())
    updated = copy.deepcopy(original)
    updated["omitted"] = dict(queries=0, documents=0)
    updated["records"]["atlas"]["hit"] = False
    diff = benchmark.regression_diff(original, updated)
    assert diff["lost"] == ["atlas"] and diff["selection_changed"] == []
    updated["corpus"] = "other"
    with pytest.raises(ValueError, match="different regression inputs"):
        benchmark.regression_diff(original, updated)


def test_too_little_space_is_not_evidence(sample):
    data, cases, config = sample
    data["documents"][0]["text"] = json.dumps({
        "summary": "Atlas backup deletion details. " * 80 + "Requires two successful restores.",
        "user_facts": [],
    })
    with _open_ephemeral_eval_db() as conn:
        result = benchmark.replay(data, cases, conn, config)
    answer = benchmark.score(cases[0], result["records"]["positive"]["en"], {})
    assert answer["nominal"] and answer["false_hit"] and not answer["hit"]


def test_output_is_private_and_never_replaces_a_previous_run(tmp_path):
    path = tmp_path / "artifact.json"
    benchmark.save(path, {"original": True})
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError):
        benchmark.save(path, {"original": False})
    assert benchmark.read(path)["original"]
