import argparse
import datetime as dt
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

import distill
import dream
from config import load_config
from model_types import ProviderError
from retention_policy import POLICY_FILE, RetentionPolicy

SCHEMA = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    return conn


def _add_session(conn, session_id, started_at="2026-12-01T00:00:00Z", project="proj"):
    conn.execute(
        "INSERT INTO sessions(session_id, project_slug, jsonl_path, jsonl_mtime, started_at, total_chars) "
        "VALUES (?, ?, ?, 0, ?, 1000)",
        (session_id, project, f"/tmp/{session_id}.jsonl", started_at),
    )
    conn.commit()


def _config(tmp_path):
    return load_config(tmp_path / "absent.toml", overrides={
        "storage": {"db_path": str(tmp_path / "dream.db"), "memory_root": str(tmp_path / "memory")}})


def _on(monkeypatch, day):
    monkeypatch.setattr(distill, "_today", lambda: dt.date(2026, 12, day))


def _stored(conn, session_id):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (f"distill_failed:{session_id}",)).fetchone()
    return json.loads(row[0]) if row else None


def _skipped(conn, policy=RetentionPolicy()):
    return distill.skipped_sessions(conn, policy)


def _exclude_project(tmp_path, project):
    memory_root = tmp_path / "memory"
    memory_root.mkdir(exist_ok=True)
    (memory_root / POLICY_FILE).write_text(json.dumps({"project_slugs": [project]}), encoding="utf-8")


def _selected(conn, tmp_path, **kwargs):
    return [sid for sid, _chars in distill.sessions_needing_distill(conn, config=_config(tmp_path), **kwargs)]


def test_failure_counts_once_per_date(monkeypatch):
    conn = _db()
    _on(monkeypatch, 1)
    assert distill.record_distill_failure(conn, "bad", "exit_1") == 1
    assert distill.record_distill_failure(conn, "bad", "exit_1") == 1
    _on(monkeypatch, 2)
    assert distill.record_distill_failure(conn, "bad", "exit_1") == 2
    assert _stored(conn, "bad") == {"nights": 2, "last_date": "2026-12-02", "code": "exit_1"}


def test_selection_leaves_out_skipped_sessions(monkeypatch, tmp_path):
    conn = _db()
    _add_session(conn, "bad")
    _add_session(conn, "ok")
    for day in (1, 2):
        _on(monkeypatch, day)
        distill.record_distill_failure(conn, "bad", "exit_1")
    assert _selected(conn, tmp_path) == ["ok"]
    assert _selected(conn, tmp_path, only_skipped=True) == ["bad"]
    assert _skipped(conn) == [("bad", 2, "2026-12-02", "exit_1")]


def test_unreadable_counter_counts_as_zero(monkeypatch, tmp_path):
    conn = _db()
    _add_session(conn, "bad")
    _add_session(conn, "ok")
    conn.execute("INSERT INTO meta(key, value) VALUES ('distill_failed:bad', 'not json')")
    conn.execute("INSERT INTO meta(key, value) VALUES ('distill_failed:ok', '{\"nights\": \"many\"}')")
    conn.commit()
    assert _skipped(conn) == []
    assert sorted(_selected(conn, tmp_path)) == ["bad", "ok"]
    _on(monkeypatch, 1)
    assert distill.record_distill_failure(conn, "bad", "exit_1") == 1


def test_counter_without_session_row_is_not_counted(monkeypatch):
    conn = _db()
    for day in (1, 2):
        _on(monkeypatch, day)
        distill.record_distill_failure(conn, "gone", "exit_1")
    assert _skipped(conn) == []


def test_excluded_project_is_not_reported_as_skipped(monkeypatch):
    conn = _db()
    _add_session(conn, "bad")
    for day in (1, 2):
        _on(monkeypatch, day)
        distill.record_distill_failure(conn, "bad", "exit_1")
    assert _skipped(conn, RetentionPolicy(project_slugs=("proj",))) == []


def _args(tmp_path, **overrides):
    values = dict(db=tmp_path / "dream.db", min_chars=500, project=None, config=_config(tmp_path),
                  limit=50, max_sessions=5, yes=True, model=None, refresh=False, retry_skipped=False)
    values.update(overrides)
    return argparse.Namespace(**values)


def _fake_distill(monkeypatch, failing, error=None):
    calls = []

    def fake(conn, session_id, **kwargs):
        calls.append(session_id)
        if session_id in failing:
            raise error or RuntimeError("secret provider text")
        return SimpleNamespace(input_tokens=None, output_tokens=None, cache_creation_tokens=None,
                               cache_read_tokens=None, notes={}, summary="ok")

    monkeypatch.setattr(dream, "distill_session", fake)
    return calls


def _cli_db(monkeypatch, *session_ids):
    conn = _db()
    for session_id in session_ids:
        _add_session(conn, session_id)
    monkeypatch.setattr(dream, "open_db", lambda _path: conn)
    return conn


def _run(monkeypatch, tmp_path, day, **overrides):
    _on(monkeypatch, day)
    return dream.cmd_distill(_args(tmp_path, **overrides))


def _failed_keys(conn):
    return [row[0] for row in conn.execute("SELECT key FROM meta") if row[0].startswith("distill_failed:")]


def test_session_is_skipped_after_two_failed_nights(monkeypatch, tmp_path, capsys):
    _cli_db(monkeypatch, "bad", "ok")
    calls = _fake_distill(monkeypatch, {"bad"})
    assert _run(monkeypatch, tmp_path, 1) == 1
    assert _run(monkeypatch, tmp_path, 2) == 1
    calls.clear()
    capsys.readouterr()
    assert _run(monkeypatch, tmp_path, 3) == 0
    assert calls == ["ok"]
    assert "Skipped after 2 failed nights: 1. Retry: dream distill --retry-skipped --yes" in capsys.readouterr().out


def test_two_runs_on_one_date_count_once(monkeypatch, tmp_path):
    conn = _cli_db(monkeypatch, "bad", "ok")
    calls = _fake_distill(monkeypatch, {"bad"})
    _run(monkeypatch, tmp_path, 1)
    _run(monkeypatch, tmp_path, 1)
    assert calls.count("bad") == 2
    assert _stored(conn, "bad")["nights"] == 1
    assert _skipped(conn) == []


def test_success_clears_the_counter(monkeypatch, tmp_path):
    conn = _cli_db(monkeypatch, "bad", "ok")
    _fake_distill(monkeypatch, {"bad"})
    assert _run(monkeypatch, tmp_path, 1) == 1
    assert _stored(conn, "bad")["nights"] == 1
    _fake_distill(monkeypatch, set())
    assert _run(monkeypatch, tmp_path, 2) == 0
    assert _stored(conn, "bad") is None


def test_run_where_every_session_fails_counts_nothing(monkeypatch, tmp_path):
    conn = _cli_db(monkeypatch, "bad", "bad2")
    calls = _fake_distill(monkeypatch, {"bad", "bad2"})
    for day in (1, 2, 3):
        calls.clear()
        assert _run(monkeypatch, tmp_path, day) == 1
    assert sorted(calls) == ["bad", "bad2"]
    assert _failed_keys(conn) == []


def test_retry_skipped_selects_only_skipped_sessions(monkeypatch, tmp_path):
    conn = _cli_db(monkeypatch, "bad", "ok")
    _fake_distill(monkeypatch, {"bad"})
    _run(monkeypatch, tmp_path, 1)
    _run(monkeypatch, tmp_path, 2)
    calls = _fake_distill(monkeypatch, set())
    assert _run(monkeypatch, tmp_path, 3, retry_skipped=True) == 0
    assert calls == ["bad"]
    assert _skipped(conn) == []


def test_failed_retry_keeps_the_session_skipped(monkeypatch, tmp_path):
    conn = _cli_db(monkeypatch, "bad", "bad2", "ok")
    _fake_distill(monkeypatch, {"bad", "bad2"})
    _run(monkeypatch, tmp_path, 1)
    _run(monkeypatch, tmp_path, 2)
    calls = _fake_distill(monkeypatch, {"bad"})
    assert _run(monkeypatch, tmp_path, 3, retry_skipped=True) == 1
    assert sorted(calls) == ["bad", "bad2"]
    assert [row.session_id for row in _skipped(conn)] == ["bad"]
    assert _stored(conn, "bad") == {"nights": 3, "last_date": "2026-12-03", "code": "RuntimeError"}


def test_retry_reaches_a_session_skipped_in_refresh_runs(monkeypatch, tmp_path):
    conn = _cli_db(monkeypatch, "bad", "ok")
    conn.executemany("INSERT INTO distilled(session_id, prompt_version, notes_json) VALUES (?, 'old', '{}')",
                     [("bad",), ("ok",)])
    conn.commit()
    _fake_distill(monkeypatch, {"bad"})
    _run(monkeypatch, tmp_path, 1, refresh=True)
    _run(monkeypatch, tmp_path, 2, refresh=True)
    assert [row.session_id for row in _skipped(conn)] == ["bad"]
    calls = _fake_distill(monkeypatch, set())
    assert _run(monkeypatch, tmp_path, 3, retry_skipped=True) == 0
    assert calls == ["bad"]
    assert _skipped(conn) == []


def test_excluded_project_is_left_out_of_the_skip_line(monkeypatch, tmp_path, capsys):
    conn = _cli_db(monkeypatch, "ok")
    _add_session(conn, "bad", project="old")
    _fake_distill(monkeypatch, {"bad"})
    _run(monkeypatch, tmp_path, 1)
    _run(monkeypatch, tmp_path, 2)
    _exclude_project(tmp_path, "old")
    capsys.readouterr()
    assert _run(monkeypatch, tmp_path, 3) == 0
    assert "Skipped after" not in capsys.readouterr().out


def test_skipped_session_does_not_use_the_limit(monkeypatch, tmp_path):
    conn = _cli_db(monkeypatch, "ok")
    _add_session(conn, "bad", started_at="2026-12-05T00:00:00Z")
    calls = _fake_distill(monkeypatch, {"bad"})
    _run(monkeypatch, tmp_path, 1)
    _run(monkeypatch, tmp_path, 2)
    calls.clear()
    assert _run(monkeypatch, tmp_path, 3, limit=1) == 0
    assert calls == ["ok"]


def test_retry_skipped_with_nothing_skipped(monkeypatch, tmp_path, capsys):
    _cli_db(monkeypatch, "ok")
    calls = _fake_distill(monkeypatch, set())
    assert _run(monkeypatch, tmp_path, 1, retry_skipped=True) == 0
    assert calls == []
    assert "Nothing to distill." in capsys.readouterr().out


class _CodedError(Exception):
    code = "secret provider text"


@pytest.mark.parametrize("error, stored", [
    (RuntimeError("secret provider text"), "RuntimeError"),
    (ProviderError("secret provider text", code="exit_1:status_400"), "exit_1:status_400"),
    (_CodedError("secret provider text"), "_CodedError"),
])
def test_only_the_provider_code_or_the_exception_name_is_stored(monkeypatch, tmp_path, error, stored):
    conn = _cli_db(monkeypatch, "bad", "ok")
    _fake_distill(monkeypatch, {"bad"}, error=error)
    _run(monkeypatch, tmp_path, 1)
    assert _stored(conn, "bad")["code"] == stored
    assert "secret provider text" not in json.dumps(_stored(conn, "bad"))


def _status_output(monkeypatch, tmp_path, capsys, *, failed_nights, policy_text=None):
    conn = dream.open_db(tmp_path / "dream.db")
    _add_session(conn, "bad")
    for day in range(1, failed_nights + 1):
        _on(monkeypatch, day)
        distill.record_distill_failure(conn, "bad", "exit_1")
    conn.close()
    if policy_text is not None:
        (tmp_path / "memory").mkdir()
        (tmp_path / "memory" / POLICY_FILE).write_text(policy_text, encoding="utf-8")
    assert dream.cmd_status(SimpleNamespace(db=tmp_path / "dream.db", config=_config(tmp_path), usage=False)) == 0
    return capsys.readouterr().out


def test_status_lists_skipped_sessions(monkeypatch, tmp_path, capsys):
    out = _status_output(monkeypatch, tmp_path, capsys, failed_nights=2)
    assert "Distill skipped:    1\n" in out
    assert "  bad  exit_1  2026-12-02\n" in out
    assert "  Retry: dream distill --retry-skipped --yes\n" in out


def test_status_with_nothing_skipped(monkeypatch, tmp_path, capsys):
    out = _status_output(monkeypatch, tmp_path, capsys, failed_nights=1)
    assert "Distill skipped:    0\n" in out
    assert "Retry:" not in out


def test_status_leaves_out_excluded_projects(monkeypatch, tmp_path, capsys):
    out = _status_output(monkeypatch, tmp_path, capsys, failed_nights=2,
                         policy_text=json.dumps({"project_slugs": ["proj"]}))
    assert "Distill skipped:    0\n" in out
    assert "Retry:" not in out


def test_status_works_with_an_invalid_retention_policy(monkeypatch, tmp_path, capsys):
    out = _status_output(monkeypatch, tmp_path, capsys, failed_nights=2, policy_text="not json")
    assert "Distill skipped:    1\n" in out
