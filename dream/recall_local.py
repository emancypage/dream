"""Lazy CPU inference with local ONNX models for hybrid recall."""

from __future__ import annotations

import hashlib
import stat
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from recall_adapters import AdapterError, build_embedder

if TYPE_CHECKING:
    from recall_types import HybridSettings


_MAX_LENGTH = 512
_MAX_BATCH = 16
_MAX_BATCH_TOKENS = 4096
_ENCODER_DIMENSIONS = {"e5": 384, "bge-m3": 1024}
_INPUT_NAMES = {"input_ids", "attention_mask", "token_type_ids"}


@dataclass(frozen=True)
class _Artifact:
    path: Path
    version: tuple[int, ...]

    @classmethod
    def from_path(cls, path: Path) -> _Artifact:
        resolved = path.resolve(strict=True)
        info = resolved.stat()
        if not stat.S_ISREG(info.st_mode):
            raise OSError("Local model artifact must be a regular file")
        version = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return cls(resolved, version)

    def verify(self):
        if self != self.from_path(self.path):
            raise AdapterError("Local model artifacts changed")


@contextmanager
def _model_errors():
    try:
        yield
    except AdapterError:
        raise
    except Exception:
        raise AdapterError("Local ONNX model is unavailable or returned invalid output") from None


class _LocalModel:
    remote_data_egress = False

    def __init__(self, encoder: str, model: _Artifact, tokenizer: _Artifact):
        self._encoder = encoder
        self._model = model
        self._tokenizer = tokenizer
        self._load_lock = threading.Lock()
        self._runtime = None

    @cached_property
    def fingerprint(self) -> str:
        dimension = getattr(self, "dimension", 1)
        identity = hashlib.sha256(f"dream-onnx-v1\0{self._encoder}\0{dimension}\0".encode())
        with _model_errors():
            for artifact in (self._model, self._tokenizer):
                artifact.verify()
                with artifact.path.open("rb") as file:
                    identity.update(hashlib.file_digest(file, "sha256").digest())
                artifact.verify()
        return f"onnx:{self._encoder}:{dimension}:{identity.hexdigest()}"

    def _load(self):
        with self._load_lock:
            if self._runtime is not None:
                return self._runtime

            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer

            self._model.verify()
            self._tokenizer.verify()
            tokenizer = Tokenizer.from_file(str(self._tokenizer.path))
            padding = tokenizer.padding
            if padding is None:
                pad_token = next(
                    (token for token in ("<pad>", "[PAD]") if tokenizer.token_to_id(token) is not None),
                    None,
                )
                if pad_token is None:
                    raise AdapterError("Local tokenizer has no padding token")
                padding = {"pad_id": tokenizer.token_to_id(pad_token), "pad_type_id": 0}
            tokenizer.no_padding()
            tokenizer.enable_truncation(_MAX_LENGTH, strategy="longest_first")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            session = ort.InferenceSession(
                str(self._model.path), sess_options=options, providers=["CPUExecutionProvider"]
            )
            inputs = {}
            for value in session.get_inputs():
                if value.name not in _INPUT_NAMES or value.type not in {"tensor(int32)", "tensor(int64)"}:
                    raise AdapterError("Local ONNX model has unsupported inputs")
                inputs[value.name] = np.int64 if value.type == "tensor(int64)" else np.int32
            if not {"input_ids", "attention_mask"} <= inputs.keys():
                raise AdapterError("Local ONNX model requires input_ids and attention_mask")
            output = "logits" if self._encoder == "mmarco" else "last_hidden_state"
            if output not in {value.name for value in session.get_outputs()}:
                raise AdapterError("Local ONNX model has an unsupported output")
            self._model.verify()
            self._tokenizer.verify()
            self._runtime = (np, tokenizer, padding, session, inputs, output)
            return self._runtime

    def _infer(self, texts, transform):
        if not texts:
            return []
        with _model_errors():
            np, tokenizer, padding, session, inputs, output = self._load()
            tokens = tokenizer.encode_batch(texts)
            lengths = [len(item.ids) for item in tokens]
            order = sorted(range(len(tokens)), key=lengths.__getitem__)
            result = [None] * len(order)
            values = {
                "input_ids": (padding["pad_id"], "ids"),
                "attention_mask": (0, "attention_mask"),
                "token_type_ids": (padding["pad_type_id"], "type_ids"),
            }
            start = 0
            while start < len(order):
                end = start + 1
                while end < min(start + _MAX_BATCH, len(order)):
                    width = lengths[order[end]]
                    if width > max(32, lengths[order[start]] * 2) or width * (end - start + 1) > _MAX_BATCH_TOKENS:
                        break
                    end += 1
                positions = order[start:end]
                shape = (len(positions), lengths[positions[-1]])
                feed = {}
                for name, dtype in inputs.items():
                    pad, attribute = values[name]
                    array = np.full(shape, pad, dtype=dtype)
                    for row, position in enumerate(positions):
                        array[row, :lengths[position]] = getattr(tokens[position], attribute)
                    feed[name] = array
                batch = session.run([output], feed)[0]
                processed = transform(np, batch, feed["attention_mask"])
                if len(processed) != len(positions) or not np.isfinite(processed).all():
                    raise AdapterError("Local ONNX model returned invalid values")
                for position, value in zip(positions, processed.tolist(), strict=True):
                    result[position] = value
                start = end
            return result


class _LocalEmbedder(_LocalModel):
    @property
    def dimension(self) -> int:
        return _ENCODER_DIMENSIONS[self._encoder]

    def _pool(self, np, batch, mask):
        if batch.shape != (*mask.shape, self.dimension):
            raise AdapterError("Local ONNX encoder returned an invalid shape")
        if self._encoder == "e5":
            pooled = np.einsum("bld,bl->bd", batch, mask, dtype=np.float32, casting="unsafe")
            pooled /= mask.sum(axis=1, keepdims=True)
        else:
            pooled = batch[:, 0, :]
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise AdapterError("Local ONNX encoder returned an invalid vector")
        return pooled / norms

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        items = [f"query: {text}" for text in texts] if self._encoder == "e5" else list(texts)
        return self._infer(items, self._pool)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        items = [f"passage: {text}" for text in texts] if self._encoder == "e5" else list(texts)
        return self._infer(items, self._pool)


class _LocalReranker(_LocalModel):
    @staticmethod
    def _logits(np, batch, mask):
        if batch.shape != (mask.shape[0], 1):
            raise AdapterError("Local ONNX reranker must return one logit per pair")
        return batch[:, 0]

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return self._infer([(query, text) for text in texts], self._logits)


@lru_cache(maxsize=3)
def _cached_model(encoder: str, model: _Artifact, tokenizer: _Artifact):
    cls = _LocalReranker if encoder == "mmarco" else _LocalEmbedder
    return cls(encoder, model, tokenizer)


def _local_model(encoder: str, directory: str):
    if not directory:
        return None
    try:
        root = Path(directory).expanduser()
        models = tuple(root.glob("*.onnx"))
        if len(models) != 1:
            return None
        return _cached_model(
            encoder, _Artifact.from_path(models[0]), _Artifact.from_path(root / "tokenizer.json")
        )
    except (OSError, RuntimeError, ValueError):
        return None


def local_models(settings: HybridSettings) -> tuple[_LocalEmbedder | None, _LocalReranker | None]:
    if settings.mode == "off":
        return None, None
    embedder = None
    if settings.encoder == "server":
        try:
            embedder = build_embedder(settings.server)
        except AdapterError:
            pass
    elif settings.encoder in _ENCODER_DIMENSIONS:
        embedder = _local_model(settings.encoder, settings.encoder_dir)
    return embedder, _local_model("mmarco", settings.reranker_dir)
