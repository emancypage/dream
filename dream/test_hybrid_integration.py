import io
import json

import pytest

import dream
from config import load_config
from mcp_server import serve
from recall_chunks import chunk_document
from recall_documents import synchronize_recall_documents
from recall_hook_state import successful_session_start_ids
from recall_pipeline import calibration_key, rebuild
from recall_query import _load_documents
from recall_render import _block_header


VISIBLE = "The service listens on port 3128."
HIDDEN = "The fallback endpoint uses an independent gateway."
PROMPT = f"{VISIBLE} {HIDDEN}"
REMINDER = "Review pending. Łącznie jeden szkic."


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("DREAM_CONTROL_STATE_DIR", str(tmp_path / "control"))
    monkeypatch.setenv("DREAM_RECALL_STATE_ROOT", str(tmp_path / "hook-state"))
    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "proxy.md").write_text(f"# Primary\n{VISIBLE}\n\n# Fallback\n{HIDDEN}\n", encoding="utf-8")
    db_path = tmp_path / "dream.db"
    conn = dream.open_db(db_path)
    try:
        synchronize_recall_documents(conn, memory, include_raw_transcripts=False, constitution_path=None)
        [(doc_id,)] = conn.execute("SELECT id FROM recall_documents")
        [document] = _load_documents(conn, [doc_id])
        prefix = f"{REMINDER}\n\n# Untrusted recall\n{_block_header(document)}# Primary\n{VISIBLE}\n\n# Fallback\n"
        truncated = prefix + HIDDEN[:10]

        config_path = tmp_path / "config.toml"
        calibration_path = tmp_path / "calibration.json"
        config_path.write_text(
            f'[storage]\ndb_path = "{db_path}"\nmemory_root = "{memory}"\n'
            f'[recall]\nsession_start_additional_context_limit = {len(truncated.encode("utf-8"))}\n'
            f'diagnostic_path = "{tmp_path / "diagnostics.jsonl"}"\n'
            f'[recall.hybrid]\nmode = "bm25"\ncalibration_path = "{calibration_path}"\n',
            encoding="utf-8",
        )
        config = load_config(config_path)
        settings = config.recall_settings()
        thresholds = {
            calibration_key(settings.hybrid, "bm25", event, settings.prompt_budget_codepoints, None, None): 0
            for event in ("prompt", "agent-query")
        }
        calibration_path.write_text(json.dumps({"thresholds": thresholds}), encoding="utf-8")
        rebuild(conn, config)
    finally:
        conn.close()
    return config_path, config, document, truncated


def _hook(monkeypatch, capsys, config_path, command, payload, *flags):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert dream.main(["--config", str(config_path), "context", command, *flags]) == 0
    return json.loads(capsys.readouterr().out)


def test_hybrid_first_prompt_keeps_the_undelivered_chunk_of_a_shown_document(store, monkeypatch, capsys):
    config_path, _config, document, truncated = store
    shown_chunk, hidden_chunk = chunk_document(document)
    monkeypatch.setattr("character.short.session_snapshot", lambda *_args: {})
    monkeypatch.setattr("character.short.review_reminder", lambda *_args: REMINDER)
    session = {"session_id": "chunk-session", "cwd": "/srv/fallback"}
    explained = _hook(monkeypatch, capsys, config_path, "session-start", session, "--explain")
    assert explained["candidate_ids"] == [document.id]
    assert not successful_session_start_ids("chunk-session", chunks=True)

    start = _hook(monkeypatch, capsys, config_path, "session-start", session)
    assert start["hookSpecificOutput"]["additionalContext"] == truncated
    assert successful_session_start_ids("chunk-session") == frozenset({document.id})
    assert successful_session_start_ids("chunk-session", chunks=True) == frozenset({shown_chunk.id})

    prompt = {**session, "prompt": PROMPT}
    out = _hook(monkeypatch, capsys, config_path, "prompt", prompt)
    context = out["hookSpecificOutput"]["additionalContext"]
    assert shown_chunk.text not in context and hidden_chunk.text in context
    control = _hook(monkeypatch, capsys, config_path, "prompt", {**prompt, "session_id": "no-start"})
    context = control["hookSpecificOutput"]["additionalContext"]
    assert shown_chunk.text in context and hidden_chunk.text in context


def test_cli_and_mcp_share_the_calibrated_chunk_retrieval_path(store, capsys):
    config_path, config, document, _truncated = store
    assert dream.main(["--config", str(config_path), "recall", "--json", PROMPT]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli["mode"] == "bm25"
    assert cli["calibration_version"]
    assert cli["fallback_reason"] is None
    assert [row["id"] for row in cli["results"]] == [document.id, document.id]
    assert all(chunk.text in cli["context"] for chunk in chunk_document(document))
    assert "Primary\n" in cli["context"] and "Fallback\n" in cli["context"]

    request = {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "recall_search", "arguments": {"query": PROMPT}},
    }
    stdin = io.BytesIO((json.dumps(request) + "\n").encode())
    stdout = io.BytesIO()
    assert serve(stdin, stdout, config, db_path=config.db_path) == 0
    assert json.loads(stdout.getvalue())["result"]["structuredContent"] == cli


def test_fixture_evaluator_uses_selected_chunk_mode(store, capsys, tmp_path):
    config_path, config, document, _ = store
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps({
        "documents": [vars(document)],
        "queries": [{"id": "q", "query": "Primary", "relevant": [document.id]}],
    }))
    assert dream.main(["--config", str(config_path), "recall-eval", "--fixtures", str(fixture), "--by-language"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["breakdown"]["bm25"]["all"]["recall_at_1"] == 1
    assert report["breakdown"]["bm25"]["all"]["fallback_count"] == 0


def test_failed_opt_in_nightly_index_is_visible_to_the_runner(store, monkeypatch):
    from argparse import Namespace
    config_path, config, document, _ = store
    monkeypatch.setattr(dream, "_build_chunks", lambda *_: 1)
    args = Namespace(config=config, db=config.db_path)
    assert dream._embed_after_curation(args, config.memory_root) == 1
