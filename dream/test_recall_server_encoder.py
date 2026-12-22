import dataclasses
import io
import json
import shutil
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

import dream
from config import load_config
from recall_adapters import OpenAICompatibleEmbedder
from recall_chunk_index import active_index, build_index
from recall_local import local_models
from recall_pipeline import calibration_key, preflight
from recall_types import RecallDocument
from storage import open_db_readonly
from test_recall_embedder_http import DIMENSION, MODEL, embedding_server  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from hybrid_benchmark import build_copy

POLISH_QUESTION = "Gdzie jest baza danych?"
ENGLISH_QUESTION = "npm deployment"


def _config(tmp_path, *, hybrid="", mode="dense", **embedder):
    values = {"enabled": True, "type": "openai-compatible", "model": MODEL, "dimension": DIMENSION, **embedder}
    path = tmp_path / "config.toml"
    path.write_text("\n".join([
        "[storage]", f'db_path = "{tmp_path / "dream.db"}"', f'memory_root = "{tmp_path / "memory"}"',
        "[character]", f'constitution_path = "{tmp_path / "constitution.md"}"',
        "[recall]", f'diagnostic_path = "{tmp_path / "diagnostics.jsonl"}"',
        "[recall.hybrid]", f'mode = "{mode}"', 'encoder = "server"',
        f'calibration_path = "{tmp_path / "thresholds.json"}"', hybrid,
        "[recall.embedder]", *(f"{key} = {json.dumps(value)}" for key, value in values.items()),
    ]) + "\n", encoding="utf-8")
    return path


def _calibrate(tmp_path, config, modes=("bm25", "dense")):
    settings = config.recall_settings()
    encoder, _ = local_models(settings.hybrid)
    thresholds = {
        calibration_key(settings.hybrid, mode, event, settings.prompt_budget_codepoints, encoder, None):
            0.5 if mode == "dense" else 0.0
        for mode in modes for event in ("prompt", "agent-query")
    }
    (tmp_path / "thresholds.json").write_text(json.dumps({"thresholds": thresholds}), encoding="utf-8")


@pytest.fixture
def server_store(tmp_path, monkeypatch, embedding_server):  # noqa: F811
    monkeypatch.setenv("DREAM_CONTROL_STATE_DIR", str(tmp_path / "control"))
    monkeypatch.setenv("DREAM_RECALL_STATE_ROOT", str(tmp_path / "hook-state"))
    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "storage.md").write_text("# Storage\nPostgres runs on the second host.\n", encoding="utf-8")
    (memory / "shipping.md").write_text("# Shipping\nThe npm deployment needs a signed tag.\n", encoding="utf-8")
    path = _config(tmp_path, base_url=embedding_server.url)
    with closing(dream.open_db(tmp_path / "dream.db")):
        pass
    assert dream.main(["--config", str(path), "index-chunks"]) == 0
    _calibrate(tmp_path, load_config(path))
    return SimpleNamespace(path=path, root=tmp_path, server=embedding_server)


def _recall(store, capsys, question):
    capsys.readouterr()
    assert dream.main(["--config", str(store.path), "recall", "--json", question]) == 0
    return json.loads(capsys.readouterr().out)


def _active(store):
    with closing(open_db_readonly(store.root / "dream.db")) as conn:
        return active_index(conn)


def test_question_in_another_language_finds_the_chunk_through_the_server(server_store, capsys):
    result = _recall(server_store, capsys, POLISH_QUESTION)
    assert (result["mode"], result["fallback_reason"]) == ("dense", None)
    assert "Postgres runs on the second host." in result["context"]
    assert "signed tag" not in result["context"]


def test_stopped_server_falls_back_to_words(server_store, capsys):
    server_store.server.behave("status-500")
    result = _recall(server_store, capsys, ENGLISH_QUESTION)
    assert (result["mode"], result["fallback_reason"]) == ("bm25", "embed_failed")
    assert "signed tag" in result["context"]


def test_hanging_server_does_not_hold_the_prompt_hook(server_store, monkeypatch, capsys):
    server_store.server.behave("slow", delay=6)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"session_id": "slow-server", "cwd": str(server_store.root), "prompt": ENGLISH_QUESTION})))
    capsys.readouterr()
    started = time.monotonic()
    assert dream.main(["--config", str(server_store.path), "context", "prompt"]) == 0
    assert time.monotonic() - started < 4
    assert "signed tag" in json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]


def test_index_from_another_model_is_not_searched_with_server_vectors(server_store, capsys):
    with closing(dream.open_db(server_store.root / "dream.db")) as conn, conn:
        conn.execute("UPDATE recall_chunk_generations SET fingerprint='local:other-model'")
    result = _recall(server_store, capsys, ENGLISH_QUESTION)
    assert (result["mode"], result["fallback_reason"]) == ("bm25", "embedding_mismatch")
    assert "signed tag" in result["context"]


@pytest.mark.parametrize("behaviour", ["model-mismatch", "wrong-dimension", "status-500"])
def test_failed_rebuild_is_visible_and_keeps_the_active_index(server_store, capsys, behaviour):
    before = _active(server_store)
    (server_store.root / "memory" / "new.md").write_text("# New\nA pottery glaze note.\n", encoding="utf-8")
    server_store.server.behave(behaviour)
    assert dream.main(["--config", str(server_store.path), "index-chunks"]) == 1
    assert "Chunk index incomplete" in capsys.readouterr().err
    assert _active(server_store) == before


@pytest.mark.parametrize("embedder", [
    {"enabled": False},
    {"dimension": 0},
    {"base_url": "http://192.0.2.1:8081"},
])
def test_unusable_server_settings_keep_word_search_and_are_reported(server_store, capsys, embedder):
    _config(server_store.root, **{"base_url": server_store.server.url, **embedder})
    before = len(server_store.server.requests)
    result = _recall(server_store, capsys, ENGLISH_QUESTION)
    assert result["mode"] == "bm25"
    assert "signed tag" in result["context"]
    assert len(server_store.server.requests) == before
    with closing(open_db_readonly(server_store.root / "dream.db")) as conn:
        ready, detail = preflight(conn, load_config(server_store.path).recall_settings())
    assert not ready and "recall.embedder" in detail


def test_preflight_accepts_a_working_server(server_store):
    with closing(open_db_readonly(server_store.root / "dream.db")) as conn:
        assert preflight(conn, load_config(server_store.path).recall_settings())[0]


class RemoteServer(OpenAICompatibleEmbedder):
    """Reports itself as remote while the test server stays on loopback."""

    remote_data_egress = True


def test_remote_server_needs_the_server_encoder(server_store, monkeypatch, capsys):
    remote = RemoteServer(server_store.server.url, MODEL, DIMENSION, 1.5)
    with closing(dream.open_db(server_store.root / "dream.db")) as conn:
        with pytest.raises(ValueError, match="local embedding model"):
            build_index(conn, embedder=remote, allowed=lambda _: True)
    monkeypatch.setattr("recall_local.build_embedder", lambda _settings: remote)
    (server_store.root / "memory" / "new.md").write_text("# New\nA pottery glaze note.\n", encoding="utf-8")
    assert dream.main(["--config", str(server_store.path), "index-chunks"]) == 0
    result = _recall(server_store, capsys, "ceramika")
    assert result["mode"] == "dense" and "pottery glaze" in result["context"]


def _document_id(store, name):
    with closing(open_db_readonly(store.root / "dream.db")) as conn:
        return conn.execute("SELECT id FROM recall_documents WHERE source_path LIKE ?", (f"%{name}",)).fetchone()[0]


def _exclude(store, *ids):
    _config(store.root, base_url=store.server.url, hybrid=f"exclude_ids = {json.dumps(ids)}")


def test_newly_excluded_document_disappears_before_and_after_a_rebuild(server_store, capsys):
    _exclude(server_store, _document_id(server_store, "storage.md"))
    assert "Postgres" not in _recall(server_store, capsys, POLISH_QUESTION)["context"]
    assert "Postgres" not in _recall(server_store, capsys, "Postgres host")["context"]
    assert dream.main(["--config", str(server_store.path), "index-chunks"]) == 0
    with closing(open_db_readonly(server_store.root / "dream.db")) as conn:
        texts = [text for (text,) in conn.execute("SELECT text FROM recall_chunks")]
    assert len(texts) == 1 and "signed tag" in texts[0]


def test_excluded_document_is_never_sent_to_the_server(server_store):
    path = server_store.root / "memory" / "credentials.md"
    path.write_text("# Access\nThe pottery vault opens at noon.\n", encoding="utf-8")
    with closing(dream.open_db(server_store.root / "dream.db")) as conn:
        dream._sync_recall_documents(conn, server_store.root / "memory", constitution_path=None)
    _exclude(server_store, _document_id(server_store, "credentials.md"))
    (server_store.root / "memory" / "new.md").write_text("# New\nA glaze note.\n", encoding="utf-8")
    server_store.server.requests.clear()
    assert dream.main(["--config", str(server_store.path), "index-chunks"]) == 0
    sent = "\n".join(server_store.server.posted_inputs())
    assert "A glaze note." in sent and "pottery vault" not in sent


@pytest.mark.parametrize("mode", ["dense", "off"])
def test_server_encoder_never_gets_whole_documents(server_store, capsys, mode):
    _config(server_store.root, base_url=server_store.server.url, mode=mode)
    fixture = str(server_store.root / "private.json")
    shutil.copy(dream.ROOT / "fixtures" / "recall" / "public.json", fixture)
    server_store.server.requests.clear()
    with closing(dream.open_db(server_store.root / "dream.db")) as conn:
        dream._embed_recall_documents(conn, load_config(server_store.path))
        assert conn.execute("SELECT count(*) FROM recall_embeddings").fetchone() == (0,)
    capsys.readouterr()
    assert dream.main(["--config", str(server_store.path), "embed"]) == 2
    assert "dream index-chunks" in capsys.readouterr().err
    assert dream.main(["--config", str(server_store.path), "recall-calibrate", "--fixtures", fixture,
                       "--mode", "lexical_plus_embedder"]) == 2
    assert "chunk recall" in capsys.readouterr().err
    assert server_store.server.requests == []


def test_turning_chunk_recall_off_stops_sending_questions(server_store, capsys):
    _config(server_store.root, base_url=server_store.server.url, mode="off")
    server_store.server.requests.clear()
    assert _recall(server_store, capsys, ENGLISH_QUESTION)["fallback_reason"] is None
    assert server_store.server.requests == []


def test_session_start_does_not_use_the_server(server_store, monkeypatch, capsys):
    server_store.server.requests.clear()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"session_id": "start", "cwd": str(server_store.root), "source": "startup"})))
    assert dream.main(["--config", str(server_store.path), "context", "session-start"]) == 0
    assert server_store.server.requests == []


def test_long_question_is_shortened_for_the_server(server_store, capsys):
    server_store.server.requests.clear()
    result = _recall(server_store, capsys, POLISH_QUESTION + " bardzo" * 2000)
    assert result["mode"] == "dense"
    (sent,) = server_store.server.posted_inputs()
    assert sent.startswith(POLISH_QUESTION) and len(sent) == 2000


def test_benchmark_build_uses_the_server_and_skips_excluded_documents(server_store, tmp_path, monkeypatch):
    monkeypatch.setenv("DREAM_CONFIG", str(server_store.path))
    with closing(open_db_readonly(server_store.root / "dream.db")) as conn:
        conn.row_factory = sqlite3.Row
        fields = [field.name for field in dataclasses.fields(RecallDocument)]
        rows = [{name: row[name] for name in fields} for row in conn.execute("SELECT * FROM recall_documents")]
    _exclude(server_store, _document_id(server_store, "storage.md"))
    config = load_config(server_store.path)
    config.data["storage"]["db_path"] = str(tmp_path / "evaluation.db")
    server_store.server.requests.clear()
    assert build_copy(config, {"documents": rows})["chunks"] == 1
    sent = "\n".join(server_store.server.posted_inputs())
    assert "signed tag" in sent and "Postgres" not in sent
