"""Strict provider/source configuration with TOML -> env -> CLI precedence."""

from __future__ import annotations

import copy
import math
import os
import re
import tomllib
from dataclasses import dataclass
from urllib.parse import urlsplit
from pathlib import Path
from typing import Any

from recall_types import AdapterSettings, HybridSettings, RecallSettings


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "dream" / "config.toml"

_TOP_KEYS = {"storage", "stages", "providers", "sources", "review", "recall", "character", "consolidate", "delegate"}
_STORAGE_KEYS = {"db_path", "memory_root"}
_STAGE_KEYS = {"provider", "model", "reasoning_effort", "timeout_seconds"}
_PROVIDER_KEYS = {"type", "auth", "executable", "extra_args", "refusal_fallback_model"}
_SOURCE_KEYS = {"name", "type", "root", "enabled"}
_REVIEW_KEYS = {"mode", "backup_keep"}
_RECALL_KEYS = {
    "enabled",
    "install_hooks",
    "allow_raw_transcript_prompt",
    "first_prompt_only",
    "session_start_budget_codepoints",
    "prompt_budget_codepoints",
    "session_start_additional_context_limit",
    "prompt_additional_context_limit",
    "diagnostic_path",
    "calibration_path",
    "embedder",
    "reranker",
    "usage_tie_break",
    "hybrid",
}
_RECALL_BOOL_KEYS = {"enabled", "install_hooks", "allow_raw_transcript_prompt", "first_prompt_only", "usage_tie_break"}
_RECALL_BUDGET_KEYS = {
    "session_start_budget_codepoints",
    "prompt_budget_codepoints",
    "session_start_additional_context_limit",
    "prompt_additional_context_limit",
}
_RECALL_PATH_KEYS = {"diagnostic_path", "calibration_path"}
_ADAPTER_KEYS = {"enabled", "type", "remote_data_egress"}
# The embedder alone gains connection keys; the reranker keeps the three above.
_EMBEDDER_KEYS = _ADAPTER_KEYS | {"base_url", "model", "dimension", "timeout_seconds", "dense_candidates", "api_key_env"}
_EMBEDDER_TYPES = ("none", "openai-compatible")
_EMBEDDER_MAX_TIMEOUT_SECONDS = 3.0
# The dense list joins RRF fusion and the top-100 rescore; far more than a
# prompt can show, and small enough for every SQLite IN list built from it.
_EMBEDDER_MAX_DENSE_CANDIDATES = 2000
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RECALL_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "install_hooks": False,
    "allow_raw_transcript_prompt": False,
    "first_prompt_only": True,
    "session_start_budget_codepoints": 18000,
    "prompt_budget_codepoints": 4000,
    "session_start_additional_context_limit": 18000,
    "prompt_additional_context_limit": 1200,
    "diagnostic_path": "~/.cache/dream/recall-diagnostics.jsonl",
    "calibration_path": "~/.config/dream/recall-calibration.json",
    "usage_tie_break": False,
}
_DEFAULT_ADAPTER = AdapterSettings(enabled=False, type="none", remote_data_egress=False)
_CONSOLIDATE_KEYS = {"mode", "subset_files"}
_CONSOLIDATE_MODES = {"full", "subset"}
_DELEGATE_INT_KEYS = {"suggestion_expiry_days", "compact_over_chars", "compact_target_chars", "compact_max_files_per_run"}
_DELEGATE_KEYS = {"enabled"} | _DELEGATE_INT_KEYS


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ConsolidateSettings:
    """How the nightly consolidation reads the memory store.

    ``full`` sends the whole store (today's behaviour, and the rollback);
    ``subset`` sends MEMORY.md plus at most ``subset_files`` related topic files
    and leaves the staleness audit to the weekly ``dream audit``.
    """

    mode: str = "full"
    subset_files: int = 15


@dataclass(frozen=True)
class DelegateSettings:
    enabled: bool = False
    suggestion_expiry_days: int = 14
    compact_over_chars: int = 40_000
    compact_target_chars: int = 25_000
    compact_max_files_per_run: int = 2


@dataclass(frozen=True)
class DreamConfig:
    data: dict[str, Any]
    path: Path | None
    optional_config_errors: tuple[str, ...] = ()

    @property
    def db_path(self) -> Path:
        return Path(self.data["storage"]["db_path"]).expanduser()

    @property
    def memory_root(self) -> Path:
        raw = self.data["storage"]["memory_root"]
        # Keep the packaged default portable across home-directory names.
        raw = raw.replace("__HOME_SLUG__", str(Path.home()).replace("/", "-"))
        return Path(raw).expanduser()

    def stage(self, name: str) -> dict[str, Any]:
        try:
            return dict(self.data["stages"][name])
        except KeyError as exc:
            raise ConfigError(f"missing stage configuration: {name}") from exc

    def provider(self, name: str) -> dict[str, Any]:
        try:
            return dict(self.data["providers"][name])
        except KeyError as exc:
            raise ConfigError(f"unknown provider: {name}") from exc

    @property
    def sources(self) -> list[dict[str, Any]]:
        return [dict(source) for source in self.data.get("sources", [])]

    def recall_settings(self) -> RecallSettings:
        recall = self.data.get("recall")
        recall = recall if isinstance(recall, dict) else {}
        embedder = self._adapter_settings("embedder", recall)
        hybrid = dict(recall.get("hybrid", {}))
        hybrid["exclude_ids"] = tuple(hybrid.get("exclude_ids", ()))
        if hybrid.get("encoder") == "server":
            hybrid["server"] = embedder
            embedder = _DEFAULT_ADAPTER
        return RecallSettings(
            **{key: recall.get(key, _RECALL_DEFAULTS[key]) for key in _RECALL_DEFAULTS},
            embedder=embedder,
            reranker=self._adapter_settings("reranker", recall),
            hybrid=HybridSettings(**hybrid),
        )

    def consolidate_settings(self) -> ConsolidateSettings:
        raw = self.data.get("consolidate")
        raw = raw if isinstance(raw, dict) else {}
        defaults = ConsolidateSettings()
        return ConsolidateSettings(
            mode=raw.get("mode", defaults.mode),
            subset_files=raw.get("subset_files", defaults.subset_files),
        )

    def delegate_settings(self) -> DelegateSettings:
        raw = self.data.get("delegate", {})
        return DelegateSettings(**{key: raw[key] for key in _DELEGATE_KEYS if key in raw})

    @staticmethod
    def _adapter_settings(name: str, recall: dict[str, Any]) -> AdapterSettings:
        raw = recall.get(name)
        if raw is None:
            return _DEFAULT_ADAPTER
        problems: list[str] = []
        _validate_adapter_table(name, raw, problems)
        if problems:
            # An invalid optional adapter falls back to its safe disabled default.
            return _DEFAULT_ADAPTER
        settings = AdapterSettings(
            enabled=raw.get("enabled", False),
            type=raw.get("type", "none"),
            remote_data_egress=raw.get("remote_data_egress", False),
        )
        if name != "embedder":
            return settings
        return AdapterSettings(
            settings.enabled, settings.type, settings.remote_data_egress,
            base_url=raw.get("base_url", _DEFAULT_ADAPTER.base_url),
            model=raw.get("model", _DEFAULT_ADAPTER.model),
            dimension=raw.get("dimension", _DEFAULT_ADAPTER.dimension),
            timeout_seconds=float(raw.get("timeout_seconds", _DEFAULT_ADAPTER.timeout_seconds)),
            dense_candidates=raw.get("dense_candidates", _DEFAULT_ADAPTER.dense_candidates),
            api_key_env=raw.get("api_key_env", _DEFAULT_ADAPTER.api_key_env),
        )


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _unknown_keys(label: str, data: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"unknown {label} options: {', '.join(unknown)}")


_OPENAI_COMPATIBLE_PROVIDER_KEYS = {"type", "base_url", "model", "api_key_env", "remote_data_egress", "timeout_seconds"}


def is_loopback_url(url: str) -> bool:
    """True only for 127.0.0.0/8, ::1 and the literal name localhost."""
    import ipaddress
    from urllib.parse import urlsplit

    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def has_url_extras(url: str) -> bool:
    """True when a URL carries userinfo, a query or a fragment (all can disguise the host)."""
    from urllib.parse import urlsplit

    # An empty query or fragment ("...:8080?") parses as absent but corrupts the endpoint path.
    if "?" in url or "#" in url:
        return True
    try:
        parts = urlsplit(url)
        return bool(parts.username is not None or parts.password is not None or parts.query or parts.fragment)
    except ValueError:
        return True


def is_valid_bearer_token(token: str) -> bool:
    """True when every character is visible ASCII, so the Authorization header is well formed.

    http.client rejects a header value with CR, LF or other control
    characters with a ValueError that quotes the complete value; callers
    check the token first and report the variable name instead.
    """
    return bool(token) and all("!" <= char <= "~" for char in token)


def _validate_openai_compatible_provider(name: str, provider: dict[str, Any]) -> None:
    """A local model server; sending prompts off this machine needs explicit consent."""
    from urllib.parse import urlsplit

    _unknown_keys(f"provider {name}", provider, _OPENAI_COMPATIBLE_PROVIDER_KEYS)
    base_url = provider.get("base_url")
    try:
        parts = urlsplit(base_url) if isinstance(base_url, str) else None
        valid_url = bool(parts and parts.scheme in {"http", "https"} and parts.hostname)
        # .port raises ValueError for a malformed or out-of-range port.
        valid_url = valid_url and (parts.port is None or parts.port > 0)
    except ValueError:
        valid_url = False
    if not valid_url:
        raise ConfigError(f"provider {name} requires base_url as an http(s) URL with a host")
    if has_url_extras(base_url):
        raise ConfigError(f"provider {name} base_url must not contain credentials, a query or a fragment")
    for key in ("model", "api_key_env"):
        if key in provider and (not isinstance(provider[key], str) or not provider[key].strip()):
            raise ConfigError(f"provider {name} {key} must be a non-empty string")
    egress = provider.get("remote_data_egress", False)
    if not isinstance(egress, bool):
        raise ConfigError(f"provider {name} remote_data_egress must be a boolean")
    timeout = provider.get("timeout_seconds", 600)
    if type(timeout) is not int or timeout <= 0:
        raise ConfigError(f"provider {name} timeout_seconds must be a positive integer")
    if not egress and not is_loopback_url(base_url):
        raise ConfigError(
            f"provider {name} base_url is not a loopback address; "
            "set remote_data_egress = true to allow sending prompts to it"
        )


def _validate(data: dict[str, Any]) -> list[str]:
    """Strictly validate core configuration; record optional adapter problems.

    Unknown or mistyped core keys raise ConfigError. Problems in the optional
    [recall.embedder] / [recall.reranker] tables are returned instead, so an
    invalid optional adapter can never block loading the core configuration.
    """
    optional_errors: list[str] = []
    _unknown_keys("top-level", data, _TOP_KEYS)
    _unknown_keys("storage", data.get("storage", {}), _STORAGE_KEYS)
    for name, stage in data.get("stages", {}).items():
        _unknown_keys(f"stage {name}", stage, _STAGE_KEYS)
        if "provider" not in stage:
            raise ConfigError(f"stage {name} requires provider")
    for name, provider in data.get("providers", {}).items():
        if provider.get("type") == "openai-compatible":
            _validate_openai_compatible_provider(name, provider)
            continue
        _unknown_keys(f"provider {name}", provider, _PROVIDER_KEYS)
        if provider.get("type") not in {"codex-cli", "claude-cli"}:
            raise ConfigError(f"provider {name} has unsupported type: {provider.get('type')!r}")
        if "refusal_fallback_model" in provider:
            fallback = provider["refusal_fallback_model"]
            if provider["type"] != "claude-cli" or not isinstance(fallback, str) or not fallback.strip():
                raise ConfigError(f"provider {name} refusal_fallback_model requires claude-cli and a nonempty model ID")
    for source in data.get("sources", []):
        _unknown_keys(f"source {source.get('name', '?')}", source, _SOURCE_KEYS)
        if source.get("type") not in {"codex-jsonl", "claude-jsonl", "opencode-sqlite"}:
            raise ConfigError(f"unsupported source type: {source.get('type')!r}")
    _unknown_keys("review", data.get("review", {}), _REVIEW_KEYS)
    if data.get("review", {}).get("mode") not in {"suggest-only", "auto-apply"}:
        raise ConfigError("review.mode must be suggest-only or auto-apply")
    providers = data.get("providers", {})
    for name, stage in data.get("stages", {}).items():
        if stage["provider"] not in providers:
            raise ConfigError(f"stage {name} references unknown provider {stage['provider']!r}")
    _validate_character(data)
    _validate_recall(data.get("recall", {}), optional_errors)
    _validate_consolidate(data.get("consolidate", {}))
    _validate_delegate(data)
    return optional_errors


def _validate_delegate(data: dict[str, Any]) -> None:
    from curate import MAX_CURATION_FIELD_CHARS

    raw = data.get("delegate", {})
    if not isinstance(raw, dict):
        raise ConfigError("delegate must be a table")
    _unknown_keys("delegate", raw, _DELEGATE_KEYS)
    if "enabled" in raw and type(raw["enabled"]) is not bool:
        raise ConfigError("delegate.enabled must be a boolean")
    for key in _DELEGATE_INT_KEYS & raw.keys():
        if type(raw[key]) is not int or raw[key] <= 0:
            raise ConfigError(f"delegate.{key} must be a positive integer")
    settings = DelegateSettings(**{key: raw[key] for key in _DELEGATE_KEYS if key in raw})
    if settings.compact_target_chars >= settings.compact_over_chars:
        raise ConfigError("delegate.compact_target_chars must be below compact_over_chars")
    if settings.compact_over_chars >= MAX_CURATION_FIELD_CHARS:
        raise ConfigError(f"delegate.compact_over_chars must be below {MAX_CURATION_FIELD_CHARS}")
    model = data.get("stages", {}).get("delegate", {}).get("model")
    if settings.enabled and not (isinstance(model, str) and model.strip()):
        raise ConfigError("delegate.enabled requires stages.delegate.model")


def _validate_consolidate(raw: Any) -> None:
    if not isinstance(raw, dict):
        raise ConfigError("consolidate must be a table")
    _unknown_keys("consolidate", raw, _CONSOLIDATE_KEYS)
    if "mode" in raw and raw["mode"] not in _CONSOLIDATE_MODES:
        raise ConfigError("consolidate.mode must be full or subset")
    value = raw.get("subset_files")
    if "subset_files" in raw and (type(value) is not int or value <= 0):
        raise ConfigError("consolidate.subset_files must be a positive integer")


def _validate_recall(recall: Any, optional_errors: list[str]) -> None:
    if recall is None:
        return
    if not isinstance(recall, dict):
        raise ConfigError("recall must be a table")
    _unknown_keys("recall", recall, _RECALL_KEYS)
    for key in sorted(_RECALL_BOOL_KEYS):
        if key in recall and not isinstance(recall[key], bool):
            raise ConfigError(f"recall.{key} must be a boolean")
    for key in sorted(_RECALL_BUDGET_KEYS):
        value = recall.get(key)
        if key in recall and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            raise ConfigError(f"recall.{key} must be a positive integer")
    for key in sorted(_RECALL_PATH_KEYS):
        value = recall.get(key)
        if key in recall and (not isinstance(value, str) or not value):
            raise ConfigError(f"recall.{key} must be a non-empty string")
    hybrid = recall.get("hybrid", {})
    if not isinstance(hybrid, dict):
        raise ConfigError("recall.hybrid must be a table")
    _unknown_keys("recall.hybrid", hybrid, set(vars(HybridSettings())) - {"server"})
    options = HybridSettings(**hybrid)
    if options.mode not in ("off", "bm25", "dense", "hybrid", "rerank"):
        raise ConfigError("invalid recall.hybrid.mode")
    if options.encoder not in ("e5", "bge-m3", "server"):
        raise ConfigError("invalid recall.hybrid.encoder")
    if type(options.rerank_top_k) is not int or options.rerank_top_k not in (10, 20):
        raise ConfigError("recall.hybrid.rerank_top_k must be 10 or 20")
    if type(options.timeout_seconds) not in (int, float) or not 0 < options.timeout_seconds <= 3:
        raise ConfigError("recall.hybrid.timeout_seconds must be in (0, 3]")
    if not isinstance(options.exclude_ids, (list, tuple)) or not all(isinstance(i, str) and i for i in options.exclude_ids):
        raise ConfigError("recall.hybrid.exclude_ids must be a list of document IDs")
    for key in ("encoder_dir", "reranker_dir", "calibration_path"):
        value = getattr(options, key)
        if not isinstance(value, str) or (value and not Path(value).expanduser().is_absolute()):
            raise ConfigError(f"recall.hybrid.{key} must be an absolute path")
    for name in ("embedder", "reranker"):
        if name in recall:
            _validate_adapter_table(name, recall[name], optional_errors)


def _validate_adapter_table(name: str, raw: Any, optional_errors: list[str]) -> None:
    """Record (never raise) problems in one optional adapter table."""
    if not isinstance(raw, dict):
        optional_errors.append(f"recall.{name} must be a table")
        return
    unknown = sorted(set(raw) - (_EMBEDDER_KEYS if name == "embedder" else _ADAPTER_KEYS))
    if unknown:
        optional_errors.append(f"unknown recall.{name} options: {', '.join(unknown)}")
    for key in ("enabled", "remote_data_egress"):
        if key in raw and not isinstance(raw[key], bool):
            optional_errors.append(f"recall.{name}.{key} must be a boolean")
    if "type" in raw and (not isinstance(raw["type"], str) or not raw["type"]):
        optional_errors.append(f"recall.{name}.type must be a non-empty string")
    elif name == "embedder" and "type" in raw and raw["type"] not in _EMBEDDER_TYPES:
        optional_errors.append(f"recall.embedder.type must be one of: {', '.join(_EMBEDDER_TYPES)}")
    if name == "embedder":
        _validate_embedder_connection(raw, optional_errors)


def _valid_base_url(value: Any) -> bool:
    if not isinstance(value, str) or "@" in value or has_url_extras(value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # raises ValueError for a malformed or out-of-range port
    except ValueError:
        return False
    return parts.scheme in {"http", "https"} and bool(parts.hostname)


def _validate_embedder_connection(raw: dict[str, Any], optional_errors: list[str]) -> None:
    """Record problems in the embedder's connection keys; values are never echoed.

    The loopback/egress rule needs the adapter and is checked when the
    embedder is built (see recall_adapters.build_embedder).
    """
    def positive_int(value: Any, maximum: int | None = None) -> bool:
        return type(value) is int and value > 0 and (maximum is None or value <= maximum)

    if "base_url" in raw and not _valid_base_url(raw["base_url"]):
        optional_errors.append("recall.embedder.base_url must be an http(s) URL with a host and no credentials, query or fragment")
    if "model" in raw and (not isinstance(raw["model"], str) or not raw["model"].strip()):
        optional_errors.append("recall.embedder.model must be a non-empty string")
    if "dimension" in raw and not positive_int(raw["dimension"], 4096):
        optional_errors.append("recall.embedder.dimension must be an integer between 1 and 4096")
    timeout = raw.get("timeout_seconds")
    # A query embed must leave room inside the 5 s hook timeout.
    if "timeout_seconds" in raw and (type(timeout) not in (int, float) or not math.isfinite(timeout)
                                     or not 0 < timeout <= _EMBEDDER_MAX_TIMEOUT_SECONDS):
        optional_errors.append(f"recall.embedder.timeout_seconds must be a positive number of at most {_EMBEDDER_MAX_TIMEOUT_SECONDS:g} seconds")
    if "dense_candidates" in raw and not positive_int(raw["dense_candidates"], _EMBEDDER_MAX_DENSE_CANDIDATES):
        optional_errors.append(f"recall.embedder.dense_candidates must be an integer between 1 and {_EMBEDDER_MAX_DENSE_CANDIDATES}")
    if "api_key_env" in raw and (not isinstance(raw["api_key_env"], str) or not _ENV_NAME.fullmatch(raw["api_key_env"])):
        optional_errors.append("recall.embedder.api_key_env must be an environment variable name")


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> DreamConfig:
    default_data = _read_toml(ROOT / "default-config.toml")
    chosen = path or Path(os.environ.get("DREAM_CONFIG", DEFAULT_CONFIG_PATH)).expanduser()
    data = _merge(default_data, _read_toml(chosen)) if chosen.exists() else default_data

    # Legacy compatibility only when no stage-specific setting was supplied.
    legacy_backend = os.environ.get("DREAM_BACKEND")
    if legacy_backend:
        data["stages"]["distill"]["provider"] = legacy_backend
        data["stages"]["consolidate"]["provider"] = legacy_backend
    for stage_name in ("distill", "consolidate"):
        prefix = f"DREAM_{stage_name.upper()}_"
        if os.environ.get(prefix + "PROVIDER"):
            data["stages"][stage_name]["provider"] = os.environ[prefix + "PROVIDER"]
        if os.environ.get(prefix + "MODEL"):
            data["stages"][stage_name]["model"] = os.environ[prefix + "MODEL"]
    if os.environ.get("CLAUDE_DREAM_DB"):
        data["storage"]["db_path"] = os.environ["CLAUDE_DREAM_DB"]
    if os.environ.get("DREAM_MEMORY_ROOT"):
        data["storage"]["memory_root"] = os.environ["DREAM_MEMORY_ROOT"]
    if overrides:
        data = _merge(data, overrides)
    optional_errors = _validate(data)
    return DreamConfig(
        data=data,
        path=chosen if chosen.exists() else None,
        optional_config_errors=tuple(optional_errors),
    )


def _validate_character(data):
    raw = data.get("character", {})
    if not isinstance(raw, dict):
        raise ConfigError("character must be a table")
    bools = {"enabled", "allow_same_family_judge", "hook_injection"}
    paths = {"constitution_path", "state_root"}
    ints = {"render_max_pairs", "render_budget_codepoints", "max_context_codepoints", "max_response_codepoints", "max_seed_expansions", "backup_keep"}
    _unknown_keys("character", raw, bools | paths | ints)
    for key, value in raw.items():
        if key in bools and type(value) is not bool:
            raise ConfigError(f"character.{key} must be a boolean")
        if key in paths and (not isinstance(value, str) or not value.strip()):
            raise ConfigError(f"character.{key} must be a nonempty path")
        if key in ints and (type(value) is not int or value < (0 if key == "max_seed_expansions" else 1)):
            raise ConfigError(f"character.{key} must be a positive integer")
    constitution = Path(raw["constitution_path"]).expanduser().resolve()
    memory_root = DreamConfig(data, None).memory_root.resolve()
    if constitution.is_relative_to(memory_root):
        raise ConfigError("character constitution_path must stay outside the memory root")
    for name, stage in data.get("stages", {}).items():
        if not name.startswith("character_"):
            continue
        if name not in {"character_extract", "character_generate", "character_judge", "character_eval_response"}:
            raise ConfigError(f"unknown character stage: {name}")
        for key, value in stage.items():
            if key == "timeout_seconds":
                if type(value) is not int or value <= 0:
                    raise ConfigError(f"stage {name} timeout_seconds must be positive integer")
            elif not isinstance(value, str) or not value.strip():
                raise ConfigError(f"stage {name} {key} must be nonempty string")
    if raw.get("enabled"):
        cfg = DreamConfig(data=data, path=None)
        families = {name: provider_family(cfg, name) for name in (
            "character_extract", "character_generate", "character_judge", "character_eval_response"
        )}
        if not raw.get("allow_same_family_judge") and any(
            families[name] == families["character_judge"]
            for name in ("character_extract", "character_generate")
        ):
            raise ConfigError("character judge family must differ from extraction and generation")


def provider_family(config: DreamConfig, stage: str) -> str:
    """Return a known provider/auth family; never infer one from a model name."""
    provider = config.provider(config.stage(stage)["provider"])
    if provider.get("type") == "claude-cli" and "auth" not in provider:
        return "anthropic"
    if provider.get("type") == "codex-cli" and provider.get("auth") == "chatgpt-subscription":
        return "openai"
    raise ConfigError(f"stage {stage} has unknown provider auth/family")
