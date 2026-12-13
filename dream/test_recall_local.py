import sys
from types import SimpleNamespace

import pytest

from recall_adapters import AdapterError
from recall_local import local_models


def _settings(root, *, mode="rerank", encoder="e5"):
    return SimpleNamespace(
        mode=mode, encoder=encoder, encoder_dir=str(root), reranker_dir=str(root)
    )


def test_local_models_use_content_identity_without_loading_runtime(tmp_path, monkeypatch):
    weights = tmp_path / "model.onnx"
    tokenizer = tmp_path / "tokenizer.json"
    weights.write_bytes(b"synthetic model")
    tokenizer.write_bytes(b"synthetic tokenizer")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    monkeypatch.setitem(sys.modules, "numpy", None)

    assert local_models(_settings(tmp_path, mode="off")) == (None, None)
    encoder, reranker = local_models(_settings(tmp_path))
    assert encoder.dimension == 384
    assert encoder.remote_data_egress is reranker.remote_data_egress is False
    assert local_models(_settings(tmp_path)) == (encoder, reranker)
    encoder_identity = encoder.fingerprint
    assert encoder.embed([]) == []
    with pytest.raises(AdapterError):
        encoder.embed(["synthetic input"])
    model_copy = tmp_path / "copy"
    model_copy.mkdir()
    (model_copy / weights.name).write_bytes(weights.read_bytes())
    (model_copy / tokenizer.name).write_bytes(tokenizer.read_bytes())
    assert local_models(_settings(model_copy))[0].fingerprint == encoder_identity
    tokenizer.write_bytes(b"different tokenizer")
    assert local_models(_settings(tmp_path))[0].fingerprint != encoder_identity
    (tmp_path / "extra.onnx").write_bytes(b"ambiguous model")
    assert local_models(_settings(tmp_path)) == (None, None)


@pytest.fixture
def local_runtime(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"?": 0, "<pad>": 1, "<s>": 2, "</s>": 3, "query:": 4,
             "passage:": 5, "short": 6, "long": 7, "question": 8},
            unk_token="?",
        )
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> $B:1 </s>:1",
        special_tokens=[("<s>", 2), ("</s>", 3)],
    )
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "model.onnx").write_bytes(b"synthetic model")
    runtime = SimpleNamespace(feeds=[], dimension=384, output="last_hidden_state", bad_output=None)

    class SessionOptions:
        def add_session_config_entry(self, key, value):
            pass

    class Session:
        def __init__(self, path, *, sess_options, providers):
            assert sess_options.intra_op_num_threads == 4
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self):
            names = ("input_ids", "attention_mask", "token_type_ids")
            return [SimpleNamespace(name=name, type="tensor(int64)") for name in names]

        def get_outputs(self):
            return [SimpleNamespace(name=runtime.output)]

        def run(self, names, feed):
            assert names == [runtime.output]
            runtime.feeds.append(feed)
            if runtime.bad_output is not None:
                return [runtime.bad_output]
            ids = feed["input_ids"]
            if runtime.output == "logits":
                return [np.where((ids == 6).any(axis=1), -0.5, 3.25).reshape(-1, 1)]
            values = np.zeros((*ids.shape, runtime.dimension), dtype=np.float32)
            values[..., 0] = ids
            values[..., 1] = 1
            return [values]

    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(SessionOptions=SessionOptions, InferenceSession=Session)
    )
    return runtime, np


def test_e5_masks_padding_and_preserves_input_order(tmp_path, local_runtime):
    runtime, np = local_runtime
    encoder, _ = local_models(_settings(tmp_path))
    texts = ["long long long", "short"]
    result = np.asarray(encoder.embed_documents(texts))
    feed = runtime.feeds[0]
    assert feed["input_ids"].tolist() == [[2, 5, 6, 3, 1, 1], [2, 5, 7, 7, 7, 3]]
    assert feed["attention_mask"].tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]
    assert np.allclose(result, [encoder.embed_documents([item])[0] for item in texts])
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
    encoder.embed(["short"])
    assert runtime.feeds[-1]["input_ids"][0, 1] == 4


def test_bge_uses_cls_pooling_and_validates_dimension(tmp_path, local_runtime):
    runtime, np = local_runtime
    runtime.dimension = 1024
    encoder, _ = local_models(_settings(tmp_path, encoder="bge-m3"))
    result = encoder.embed(["short"])[0]
    assert len(result) == 1024
    assert np.allclose(result[:2], [2 / np.sqrt(5), 1 / np.sqrt(5)])
    runtime.dimension = 384
    with pytest.raises(AdapterError):
        encoder.embed(["short"])


def test_reranker_truncates_pairs_and_rejects_bad_logits(tmp_path, local_runtime):
    runtime, np = local_runtime
    runtime.output = "logits"
    _, reranker = local_models(_settings(tmp_path))
    assert reranker.score("question", ["long " * 700, "short"]) == [3.25, -0.5]
    pair = runtime.feeds[-1]
    assert pair["input_ids"].shape == (1, 512)
    assert pair["input_ids"][0, :3].tolist() == [2, 8, 3]
    assert pair["token_type_ids"][0, 3] == 1
    runtime.bad_output = np.array([[float("nan")]])
    with pytest.raises(AdapterError):
        reranker.score("question", ["short"])
