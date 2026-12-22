"""Immutable contracts for automatic memory recall."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields


@dataclass(frozen=True)
class AdapterSettings:
    """Configuration of one optional recall adapter (embedder or reranker).

    The connection fields after ``remote_data_egress`` are read by the
    ``openai-compatible`` embedder only; the reranker table never sets them.
    """

    enabled: bool
    type: str
    remote_data_egress: bool
    base_url: str = "http://127.0.0.1:8081"
    model: str = "bge-m3"
    dimension: int = 1024
    timeout_seconds: float = 1.5
    dense_candidates: int = 200
    api_key_env: str | None = None


@dataclass(frozen=True)
class HybridSettings:
    mode: str = "off"
    encoder: str = "e5"
    encoder_dir: str = ""
    reranker_dir: str = ""
    rerank_top_k: int = 10
    timeout_seconds: float = 2.8
    calibration_path: str = ""
    exclude_ids: tuple[str, ...] = ()
    server: AdapterSettings | None = None


@dataclass(frozen=True)
class RecallSettings:
    """Core recall configuration plus its optional adapter settings."""

    enabled: bool
    install_hooks: bool
    allow_raw_transcript_prompt: bool
    first_prompt_only: bool
    session_start_budget_codepoints: int
    prompt_budget_codepoints: int
    session_start_additional_context_limit: int
    prompt_additional_context_limit: int
    diagnostic_path: str
    calibration_path: str
    embedder: AdapterSettings
    reranker: AdapterSettings
    # Recall usage breaks exact ranking ties only when true (off until calibrated).
    usage_tie_break: bool = False
    hybrid: HybridSettings = HybridSettings()


@dataclass(frozen=True)
class RecallDocument:
    """A canonical, searchable recall document (identity plus content)."""

    id: str
    content_sha256: str
    source_kind: str
    trust_level: str
    project_slug: str | None
    source_path: str
    source_updated_at: str
    indexed_at: str
    source_version: str
    text: str


@dataclass(frozen=True)
class RecallQuery:
    """A retrieval request produced by a hook event or manual invocation."""

    query_text: str
    session_id: str | None
    hook_event: str
    cwd: str | None
    repository_roots: tuple[str, ...]
    requested_codepoint_budget: int
    excluded_source_ids: frozenset[str]
    allow_raw_transcript: bool


@dataclass(frozen=True)
class RecallCandidate:
    """A retrieved document with its scrubbed excerpt and ranking evidence."""

    document: RecallDocument
    scrubbed_excerpt: str
    component_ranks: Mapping[str, int]
    score: float
    best_component_rank: int
    chunk_id: str = ""


class PendingExcerpt:
    """A document text that a ``LazyRecallCandidate`` scrubs on first read."""

    __slots__ = ("text", "scrub")

    def __init__(self, text: str, scrub):
        self.text = text
        self.scrub = scrub


class LazyRecallCandidate(RecallCandidate):
    """A RecallCandidate whose excerpt is scrubbed on first read and then kept.

    A session start ranks hundreds of candidates but renders only the few
    that fit its budget, so scrubbing every one up front was most of its
    work. Construct it with a ``PendingExcerpt`` (or a scrubbed string) as
    ``scrubbed_excerpt``; reading the attribute always returns scrubbed text,
    never the raw document. It compares equal to a RecallCandidate with the
    same field values.
    """

    def _read_excerpt(self) -> str:
        value = self.__dict__["_scrubbed_excerpt"]
        if isinstance(value, PendingExcerpt):
            value = value.scrub(value.text)
            self.__dict__["_scrubbed_excerpt"] = value
        return value

    def _store_excerpt(self, value) -> None:
        # Only the dataclass __init__ reaches this (via object.__setattr__); the class stays frozen.
        self.__dict__["_scrubbed_excerpt"] = value

    scrubbed_excerpt = property(_read_excerpt, _store_excerpt)

    def __eq__(self, other):
        if not isinstance(other, RecallCandidate):
            return NotImplemented
        return all(getattr(self, field.name) == getattr(other, field.name) for field in fields(RecallCandidate))

    __hash__ = None


@dataclass(frozen=True)
class RecallDiagnostics:
    """Bounded, structured diagnostics for one recall run."""

    candidate_count: int
    selected_count: int
    fallback_reason: str | None
    selected_codepoints: int
    elapsed_ms: int
    calibration_version: str | None
    stages: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RecallResult:
    """The outcome of one recall run: selection, rendered context, and diagnostics."""

    selected: tuple[RecallCandidate, ...]
    rendered_context: str
    mode: str
    calibration_version: str | None
    diagnostics: RecallDiagnostics


@dataclass(frozen=True)
class CalibrationRecord:
    """A calibrated score threshold for one retrieval mode."""

    mode: str
    calibration_version: str
    threshold: float
    fixture_sha256: str
    created_at: str
