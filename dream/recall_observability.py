"""Bounded local statistics for opt-in chunk recall."""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recall_types import RecallResult, RecallSettings


_SCHEMA_VERSION = 1
_MAX_STATE_BYTES = 16 * 1024
_LATENCY_WINDOW = 256
_MAX_SAMPLE = 1_000_000_000
_MAX_COUNTER = (1 << 63) - 1
_MODES = ("bm25", "dense", "hybrid", "rerank", "empty", "other")
_FALLBACK_REASONS = (
    "no_active_index", "index_failed", "missing_calibration",
    "embedder_unavailable", "embedding_mismatch", "embed_failed", "dense_failed",
    "reranker_unavailable", "rerank_failed", "bm25_failed", "deadline", "chunk-unavailable", "other",
)
_TIMINGS = ("bm25_ms", "embed_ms", "dense_ms", "fusion_ms", "rerank_ms", "select_ms", "search_ms", "render_ms")
_COUNTS = ("bm25_hits", "dense_hits", "fusion_hits", "rerank_hits", "pool_hits", "selected_hits", "delivered_count")


def _path(settings: RecallSettings) -> Path:
    diagnostic_path = Path(settings.diagnostic_path).expanduser()
    return diagnostic_path.with_name(diagnostic_path.name + ".hybrid.json")


def _read(path: Path) -> dict:
    try:
        with path.open("rb") as handle:
            payload = handle.read(_MAX_STATE_BYTES + 1)
        if len(payload) > _MAX_STATE_BYTES:
            return {}
        state = json.loads(payload)
    except (OSError, ValueError, RecursionError):
        return {}
    if isinstance(state, dict) and state.get("version") == _SCHEMA_VERSION:
        return state
    return {}


def _integer(value: object, limit: int) -> int:
    return value if type(value) is int and 0 <= value <= limit else 0


def _sample(value: object) -> float | None:
    if type(value) in (float, int) and 0 <= value <= _MAX_SAMPLE:
        return float(value)
    return None


def _group(state: dict, key: str, labels: tuple[str, ...]) -> dict[str, int]:
    prior = state.get(key)
    if not isinstance(prior, dict):
        prior = {}
    return {label: _integer(prior.get(label), _MAX_COUNTER) for label in labels}


def _latencies(state: dict) -> list[int]:
    recent = state.get("recent_microseconds")
    if not isinstance(recent, list):
        return []
    return [
        value for value in recent[-_LATENCY_WINDOW:]
        if type(value) is int and 0 <= value <= _MAX_SAMPLE * 1000
    ]


def _add(counter: int, amount: int) -> int:
    return min(counter + amount, _MAX_COUNTER)


def _observe(state: dict, result: RecallResult) -> dict:
    diag = result.diagnostics
    mode = result.mode if result.mode in _MODES else "other"
    reason = diag.fallback_reason
    if reason is not None and reason not in _FALLBACK_REASONS:
        reason = "other"

    runs = _add(_integer(state.get("runs"), _MAX_COUNTER), 1)
    empty = _add(_integer(state.get("empty"), _MAX_COUNTER), int(not result.rendered_context))
    modes = _group(state, "modes", _MODES)
    modes[mode] = _add(modes[mode], 1)
    fallbacks = _group(state, "fallbacks", _FALLBACK_REASONS)
    if reason is not None:
        fallbacks[reason] = _add(fallbacks[reason], 1)

    duration_totals = _group(state, "duration_totals", _TIMINGS)
    duration_samples = _group(state, "duration_samples", _TIMINGS)
    hit_totals = _group(state, "hit_totals", _COUNTS)
    stages = {}
    for key in _TIMINGS:
        value = _sample(diag.stages.get(key))
        if value is not None:
            duration_totals[key] = _add(duration_totals[key], round(value * 1000))
            duration_samples[key] = _add(duration_samples[key], 1)
            stages[key] = value
    for key in _COUNTS:
        value = _sample(diag.stages.get(key))
        if value is not None and value.is_integer():
            hit_totals[key] = _add(hit_totals[key], int(value))
            stages[key] = int(value)

    recent = _latencies(state)
    elapsed = _sample(diag.elapsed_ms)
    if elapsed is not None:
        recent.append(round(elapsed * 1000))

    version = diag.calibration_version
    if not version or len(version) != 64 or any(char not in "0123456789abcdef" for char in version):
        version = None

    return {
        "version": _SCHEMA_VERSION,
        "runs": runs,
        "empty": empty,
        "modes": modes,
        "fallbacks": fallbacks,
        "duration_totals": duration_totals,
        "duration_samples": duration_samples,
        "hit_totals": hit_totals,
        "recent_microseconds": recent[-_LATENCY_WINDOW:],
        "last": {
            "run": runs, "mode": mode, "fallback": reason, "elapsed_ms": elapsed,
            "calibration_version": version, "stages": stages,
        },
    }


def _write(path: Path, state: dict) -> None:
    payload = json.dumps(state, separators=(",", ":"), allow_nan=False).encode("ascii")
    if len(payload) > _MAX_STATE_BYTES:
        return
    temporary = path.with_suffix(".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
    os.replace(temporary, path)


def record(settings: RecallSettings, result: RecallResult) -> None:
    """Persist only allowlisted numbers and labels, without waiting on other writers."""
    if not settings.enabled or settings.hybrid.mode == "off":
        return
    try:
        path = _path(settings)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            _write(path, _observe(_read(path), result))
    except (OSError, ValueError):
        pass


def metrics_lines(settings: RecallSettings) -> list[str]:
    """Expose aggregates from the local snapshot using fixed series names and labels."""
    if not settings.enabled or settings.hybrid.mode == "off":
        return []
    try:
        state = _read(_path(settings))
    except (OSError, ValueError):
        return []
    if not state:
        return []

    prefix = "dream_recall_hybrid_"
    counts = (
        ("runs", "Recorded chunk recall runs."),
        ("empty", "Recorded chunk recall runs that rendered no fragments."),
    )
    lines = []
    for key, help_text in counts:
        name = f"{prefix}{key}_total"
        lines.extend([f"# HELP {name} {help_text}", f"# TYPE {name} counter",
                      f"{name} {_integer(state.get(key), _MAX_COUNTER)}"])

    groups = (
        ("modes", "modes_total", "mode", _MODES, "Recorded runs by effective retrieval mode."),
        ("fallbacks", "fallbacks_total", "reason", _FALLBACK_REASONS, "Recorded runs by fallback reason."),
        ("hit_totals", "stage_fragments_total", "stage", _COUNTS, "Fragments returned at each retrieval stage."),
        ("duration_samples", "stage_executions_total", "stage", _TIMINGS, "Timed executions of each retrieval stage."),
        ("duration_totals", "stage_duration_seconds_total", "stage", _TIMINGS, "Time spent in each retrieval stage in seconds."),
    )
    for key, suffix, label, values, help_text in groups:
        name = prefix + suffix
        lines.extend([f"# HELP {name} {help_text}", f"# TYPE {name} counter"])
        for value, count in _group(state, key, values).items():
            number = count / 1_000_000 if key == "duration_totals" else count
            lines.append(f'{name}{{{label}="{value.removesuffix("_ms")}"}} {number}')

    recent = sorted(_latencies(state))
    if recent:
        p95 = recent[math.ceil(0.95 * len(recent)) - 1] / 1_000_000
        name = f"{prefix}duration_seconds"
        lines.extend([
            f"# HELP {name}_p95 95th percentile duration of the last {_LATENCY_WINDOW} recorded chunk recall runs.",
            f"# TYPE {name}_p95 gauge",
            f"{name}_p95 {p95}",
            f"# HELP {name}_samples Number of durations in the chunk recall percentile window.",
            f"# TYPE {name}_samples gauge",
            f"{name}_samples {len(recent)}",
        ])
    return lines
