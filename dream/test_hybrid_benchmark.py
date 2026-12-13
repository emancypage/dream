import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from config import ConfigError, load_config
from dream import open_db
from recall_chunk_index import build_index
from recall_chunks import CHUNK_VERSION
from recall_documents import synchronize_recall_documents
from recall_pipeline import allowed_documents, execute, thresholds_for
from recall_types import HybridSettings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from hybrid_benchmark import calibrate, cutoff, digest, load_test, measure, query_for, route_cutoff


def test_freeze_validates_inputs_and_answer_binding():
    inputs = [{"id": "a", "question": "Which team?"}]
    key = [{"id": "a", "required": [["north"]]}]
    lock = dict(inputs=digest(inputs), key=digest(key), corpus=digest({}))
    assert load_test({}, inputs, key, lock) == [{**inputs[0], **key[0]}]
    with pytest.raises(ValueError, match="changed"):
        load_test({}, inputs, [], lock)
    with pytest.raises(ValueError, match="changed"):
        load_test({"new": 1}, inputs, key, lock)


def test_cutoff_keeps_at_most_the_planned_false_positive_rate_even_with_ties():
    assert 8 < cutoff([9, 8, 8, 7, 6]) < 9
    assert cutoff([1, 1, 1, 1, 1]) > 1
    assert cutoff([-float("inf")] * 5) < 0
    with pytest.raises(ValueError):
        cutoff([])


def test_calibration_reserves_extra_margin_for_fused_modes():
    scores = list(range(40))
    for mode in ("hybrid", "rerank"):
        assert sum(v >= route_cutoff(scores, mode, "prompt") for v in scores) == 4
        assert sum(v >= route_cutoff(scores, mode, "agent-query") for v in scores) == 5
    assert route_cutoff(scores, "dense", "prompt") == cutoff(scores)


def test_old_fusion_cutoffs_cannot_activate_new_scoring(tmp_path):
    options = HybridSettings(mode="rerank", calibration_path=str(tmp_path / "old.json"))
    query = query_for({"question": "harvest"}, "hook")
    encoder = type("Encoder", (), {"fingerprint": "dense-model"})
    reranker = type("Reranker", (), {"fingerprint": "cross-model"})
    thresholds = {}
    for mode in ("bm25", "hybrid", "rerank"):
        fields = ["rrf-v1", CHUNK_VERSION, mode, "prompt", 4000]
        if mode != "bm25":
            fields.append(encoder.fingerprint)
        if mode == "rerank":
            fields.extend([reranker.fingerprint, options.rerank_top_k])
        thresholds[hashlib.sha256(json.dumps(fields).encode()).hexdigest()] = 0.1
    Path(options.calibration_path).write_text(json.dumps({"thresholds": thresholds}))
    assert thresholds_for(options, query, encoder, reranker)[0] == {"bm25": 0.1}


def test_calibration_replay_and_policy_refresh_are_read_only(tmp_path):
    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "bird.md").write_text("The green heron nests in the north.")
    conn = open_db(tmp_path / "test.sqlite")
    synchronize_recall_documents(conn, memory, include_raw_transcripts=False, constitution_path=None)
    allowed = allowed_documents(memory, None)
    build_index(conn, allowed=allowed)
    conn.execute("PRAGMA query_only=ON")
    options = HybridSettings(mode="bm25", calibration_path=str(tmp_path / "calibration.json"))
    positive = dict(id="positive", question="green heron", pl="green bird", en="heron nests",
                    relevant=[conn.execute("SELECT id FROM recall_documents").fetchone()[0]],
                    required=[["north"]])
    negative = dict(id="negative", question="stone", pl="rock", en="mountain", relevant=[], required=[])
    query = query_for(positive, "hook")
    assert not execute(conn, query, options, allowed=allowed)[0].rendered_context
    calibration = calibrate(conn, [positive, negative], options, allowed, modes=("bm25",))
    Path(options.calibration_path).write_text(json.dumps(calibration))
    assert len(calibration["thresholds"]) == 2
    assert "north" in measure(conn, options, allowed, positive, "hook")["blocks"][0]["text"]
    assert not measure(conn, options, allowed, negative, "en")["blocks"]
    assert not thresholds_for(options, replace(query, requested_codepoint_budget=500), None, None)[0]
    (memory / ".dream-retention.json").write_text(json.dumps({"memory_paths": ["bird.md"]}))
    assert not execute(conn, query, options, allowed=allowed)[0].rendered_context
    conn.close()


@pytest.mark.parametrize("line", ['mode = "cloud"', 'timeout_seconds = 9', 'encoder_dir = "relative"',
                                    'encoder = "other"', 'rerank_top_k = true'])
def test_invalid_chunk_configuration_is_rejected(tmp_path, line):
    path = tmp_path / "config.toml"
    path.write_text("[recall.hybrid]\n" + line + "\n")
    with pytest.raises(ConfigError):
        load_config(path)
