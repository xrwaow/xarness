"""Config file (JSON, default ``~/.config/xarness/config.json``).

Sectioned layout:

    {
      "models":    {"<name>": {ProviderProfile fields}},
      "sandboxes": {"<name>": {SandboxSettings fields}},
      "presets":   {"<name>": {"model": ..., "sandbox": ...,
                     "subagent_model": "same"}},
      "ui":        {"theme": "..."},
      "defaults":  {"preset": "default"},
      "tool_output_limit": 32768
    }

A model's ``name`` is implied by its key in ``models``. The API key is never
stored here; ``api_key_env`` names the env var that holds it (null = no key
needed).
"""

from __future__ import annotations

import fcntl
import functools
import json
import logging
import os
import posixpath
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

DEFAULT_CONFIG_PATH = Path("~/.config/xarness/config.json").expanduser()

LOG = logging.getLogger(__name__)

DEFAULT_THEME = "ayu-darker"

# Canonical container path of the external-references area. Refs are bound
# read-only under this absolute path (a tmpfs nested in the container-only
# /tmp), and both the tools and the shell address them here directly. See
# sandbox._ref_binds for why it cannot live under /workspace.
REFS_ANCHOR = "/tmp/refs"

# Config written on first run (no file at DEFAULT_CONFIG_PATH yet): a
# key-less local server, two OpenRouter models with pinned provider
# routing, and one MCP server. Fields at their default are omitted.
STARTER_CONFIG: dict[str, Any] = {
    "models": {
        "local": {
            "base_url": "http://127.0.0.1:9931/v1",
            "api_key_env": None,
            "model_id": "local",
        },
        "glm-flash": {
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY",
            "model_id": "z-ai/glm-5.3-flash",
            "max_context": 256000, "cot_strength": "medium",
            "provider": {"order": [
                "cohere/nvfp4", "primeintellect", "novita/fp8", "z-ai/fp8",
            ]},
            "supports_vision": True,
        },
        "deepseek-flash": {
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY",
            "model_id": "deepseek/deepseek-v4.1-flash-1017",
            "max_context": 256000, "cot_strength": "medium",
            "provider": {"order": ["deepinfra/fp8", "primeintellect"]},
            "supports_vision": True,
        },
    },
    "presets": {"default": {"model": "glm-flash"}},
    "mcp": {"servers": {"exa-ai": {"url": "https://mcp.exa.ai/mcp"}}},
}


def validate_filter_path(entry: str) -> str:
    """Return a workspace-relative filter path, or raise ValueError.

    Shared by config validation and the live /filter command so both accept
    exactly the same set of paths."""
    raw = entry.strip()
    parts = Path(raw).parts
    if not raw or Path(raw).is_absolute() or not parts or ".." in parts:
        raise ValueError(f"invalid filter path: {entry!r}")
    return raw


def validate_ref_mount(value: str | None) -> str | None:
    """Normalize and validate an external-ref container mount point.

    Shared by ``RefSpec`` config validation and ``sandbox.bind_ref``:
    absolute mounts must live strictly under ``REFS_ANCHOR``; relative mounts
    must stay inside the workspace without ``..``, ``.``, or ``.git``."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if value.startswith("/"):
        mount = posixpath.normpath(value)
        if mount == REFS_ANCHOR or not mount.startswith(REFS_ANCHOR + "/"):
            raise ValueError(
                f"absolute mount must be below {REFS_ANCHOR}/: {value!r}"
            )
        return mount
    value = value.strip("/")
    if not value:
        return None
    norm = posixpath.normpath(value)
    if ".." in Path(norm).parts or norm in (".", ".git") or norm.startswith(".git/"):
        raise ValueError(
            f"mount must be a relative workspace path without '..' or '.git': {value!r}"
        )
    return norm


class ConfigError(Exception):
    """Raised when the config file is missing, malformed, or invalid."""


class CotStrength(str, Enum):
    OFF = "off"
    AUTO = "auto"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"


# The levels a pick can set: everything but the two that send nothing.
EFFORT_LEVELS = frozenset(s.value for s in CotStrength) - {"off", "auto"}


# Used when "auto" cannot be resolved (probe failed or unavailable).
DEFAULT_CONTEXT = 128_000


class ProviderProfile(BaseModel):
    """A single provider/model configuration."""

    model_config = ConfigDict(extra="forbid")

    base_url: str
    api_key_env: str | None
    model_id: str
    # The key in the config's "models" section; set when parsing.
    name: str | None = None
    # A positive token count, or "auto" (default): ask the provider (GET
    # /models for vLLM/LM Studio/OpenRouter/Groq, GET /props for llama.cpp)
    # and fall back to DEFAULT_CONTEXT.
    max_context: int | Literal["auto"] = "auto"
    cot_strength: CotStrength = CotStrength.AUTO
    # Send assistant reasoning back to the model on later rounds.
    keep_reasoning: bool = True
    # The model accepts image content parts (vision). Off by default; when
    # False the TUI refuses to attach images to messages.
    supports_vision: bool = False
    # Auto-compact after each turn once the context estimate passes
    # auto_compact_threshold of max_context (0.9 = 90% full).
    auto_compact: bool = True
    auto_compact_threshold: float = Field(default=0.9, gt=0.0, le=1.0)
    # OpenRouter-style provider routing, sent verbatim as the request's
    # "provider" field; ignored by endpoints that don't support it.
    provider: dict[str, Any] | None = None
    # Within that routing: forbid OpenRouter from serving the request with a
    # different provider when the requested one cannot (default: pinned).
    allow_fallbacks: bool = False

    @field_validator("max_context")
    @classmethod
    def _validate_max_context(cls, value: int | str) -> int | str:
        if value == "auto" or (
            isinstance(value, int) and not isinstance(value, bool) and value > 0
        ):
            return value
        raise ValueError('max_context must be a positive int or "auto"')

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("must be an http(s) URL, e.g. https://api.openai.com/v1")
        return value

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env(cls, value: str | None) -> str | None:
        """Treat null/blank as "no key needed" (local models), not an error."""
        return value if value is None or value.strip() else None


class RefSpec(BaseModel):
    """One ``auto_include_refs`` entry with an explicit mount point.

    Plain string entries mean "bind at ``/tmp/refs/<alias>``"; a RefSpec can
    instead mount the host path anywhere workspace-relative (e.g. ``mount:
    ".venv"`` to drop a host-built venv into the project) and mark it
    writable."""

    model_config = ConfigDict(extra="forbid")

    path: str
    # Container path of the mount (None = the canonical refs area,
    # ``/tmp/refs/<alias>`` with the alias derived from the path's basename);
    # an empty string is normalized to None. Explicit mounts are either under
    # /tmp/refs/ or workspace-relative.
    mount: str | None = None
    read_only: bool = True

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("path must be a non-empty host path")
        if ".." in Path(value).parts:
            raise ValueError(f"path must not contain '..': {value!r}")
        return value

    @field_validator("mount")
    @classmethod
    def _validate_mount(cls, value: str | None) -> str | None:
        return validate_ref_mount(value)


class SandboxSettings(BaseModel):
    """One named sandbox profile (the "sandboxes" config section).

    ``sandboxes.default`` is the global profile; other profiles inherit from
    it and list only the keys they override. Resolved **per session** at
    creation, saved in the session file, and fixed for the session's
    lifetime except via /sandbox or /filter."""

    model_config = ConfigDict(extra="forbid")

    allow_network: bool = True
    # On by default: GPU work is the common case and the driver userland is
    # already reachable (bound read-only from /usr/lib(64)). `--gpu false`
    # turns the device/sysfs binds off.
    gpu_access: bool = True
    # Off by default; on disables the git guard entirely (the agent manages
    # git itself) — tracking guarantees no longer hold.
    allow_git_write: bool = False
    auto_include_refs: list[RefSpec] = Field(default_factory=list)
    # Paths not mounted into the container (a mount exclusion, not a
    # gitignore). Changing it changes the container argv, so the persistent
    # shell restarts.
    filter_list: list[str] = Field(default_factory=list)
    # False = tools run as a user-level stateful bash on the host (an
    # unsandboxed mode; the TUI shows a visible marker). Formerly named
    # ``use_container``; the old key is rejected (see _reject_renamed_keys).
    use_sandbox: bool = True
    # Replaces the hardcoded 120 s; a per-command timeout_seconds overrides.
    default_timeout: float = Field(default=120.0, gt=0)
    # False: no checkpoints, diff bar, accept/reject or file revert; undo is
    # conversation-only; no auto-init of a repo.
    enable_tracking: bool = True
    # Use the host's own absolute paths and toolchains inside the container:
    # the workspace at its real path, the worktree's .venv, host ~/.cargo /
    # ~/.rustup / ~/.cache/uv, and the host's ./target. Builds and installs
    # the agent runs then land on the host and share its caches instead of
    # rebuilding in a sandbox-local view. Trades away the container's
    # path-neutrality (host paths/username become visible).
    host_toolchain: bool = False

    @field_validator("filter_list")
    @classmethod
    def _validate_filter_list(cls, value: list[str]) -> list[str]:
        for entry in value:
            validate_filter_path(entry)
        return value

    @field_validator("auto_include_refs", mode="before")
    @classmethod
    def _normalize_refs(cls, value: Any) -> Any:
        """Plain string entries become ``{"path": ...}`` so RefSpec's own
        validation (non-empty, no '..') applies uniformly; the normalized
        field always holds :class:`RefSpec` — a plain-path spec meaning
        "bind at ``/tmp/refs/<alias>``"."""
        if not isinstance(value, list):
            return value
        return [{"path": entry} if isinstance(entry, str) else entry for entry in value]

    @model_validator(mode="before")
    @classmethod
    def _migrate_keys(cls, data: Any) -> Any:
        """Keys that moved or were renamed, fixed up on the way in.

        ``use_container`` fails with the new name instead of pydantic's bare
        "extra_forbidden"; ``tool_output_limit`` moved to the config root and
        is ignored here instead of failing every pre-existing config."""
        if not isinstance(data, dict):
            return data
        if "use_container" in data:
            raise ValueError(
                "use_container was renamed to use_sandbox; update the key in "
                "this sandbox profile"
            )
        if "tool_output_limit" in data:
            # A DeprecationWarning is hidden by Python's default filters —
            # log instead, so the user actually sees it.
            LOG.warning(
                "tool_output_limit belongs at the top level of the config "
                "file, not inside a sandbox profile; the sandbox-level key "
                "is ignored"
            )
            data = {k: v for k, v in data.items() if k != "tool_output_limit"}
        return data

    def merged_over(self, base: SandboxSettings) -> SandboxSettings:
        """Inheritance: keys this profile sets explicitly win over ``base``."""
        # Deep copy: inherited list fields must not be shared with the cache.
        merged = base.model_copy(deep=True)
        for name in type(self).model_fields:
            if name in self.model_fields_set:
                setattr(merged, name, getattr(self, name))
        return merged


class McpServerSpec(BaseModel):
    """One MCP server's transport: what to run or connect to.

    Shared by the config entry (:class:`McpServerSettings`) and the
    ``add_mcp_server`` command, so the fields and their validation are
    declared once: a server the client can describe is exactly one the
    config will accept."""

    model_config = ConfigDict(extra="forbid")

    command: str | None = None
    args: list[str] = Field(default_factory=list)
    # Streamable HTTP endpoint (e.g. https://mcp.exa.ai/mcp). Exactly one of
    # command/url is required.
    url: str | None = None
    # Extra variables layered over the host environment. Provider keys are
    # inherited too (the host process owns them); keep third-party servers
    # to trusted packages.
    env: dict[str, str] = Field(default_factory=dict)
    # Working directory; a relative path is resolved against the workspace.
    cwd: str | None = None
    # Per-call timeout (seconds). Process startup uses a smaller cap so a
    # broken command cannot hold session creation for the full call budget.
    timeout: float = Field(default=120.0, gt=0)

    @field_validator("command", "url", "cwd", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        return (value.strip() or None) if isinstance(value, str) else value

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith(("http://", "https://")):
            raise ValueError("url must be an http(s) URL")
        return value

    @field_validator("cwd")
    @classmethod
    def _validate_cwd(cls, value: str | None) -> str | None:
        if value is not None and ".." in Path(value).parts:
            raise ValueError(f"cwd must not contain '..': {value!r}")
        return value

    @field_validator("args")
    @classmethod
    def _validate_strings(cls, value: list[str]) -> list[str]:
        return [str(item) for item in value if str(item)]

    @model_validator(mode="after")
    def _one_transport(self) -> McpServerSpec:
        if bool(self.command) == bool(self.url):
            raise ValueError("set exactly one of 'command' (stdio) or 'url' (HTTP)")
        return self


class McpServerSettings(McpServerSpec):
    """One MCP server (the ``mcp.servers`` config map).

    A server is either a stdio child process (``command`` + ``args``) or a
    remote Streamable HTTP endpoint (``url``). Servers are host-side and
    deliberately not sandboxed: an MCP server is a trusted extension, and
    the UI says so where its tools appear."""

    enabled: bool = True
    # Tools the user switched off from /tools. Persisted with the server so
    # the choice survives a restart. ``enabled`` is the global scope only; a
    # server switched on for one workspace stays ``enabled: false`` here and
    # is listed in that workspace's row (load_workspace_mcp_servers).
    disabled_tools: list[str] = Field(default_factory=list)

    @field_validator("disabled_tools")
    @classmethod
    def _validate_disabled_tools(cls, value: list[str]) -> list[str]:
        return [str(item) for item in value if str(item)]

    @classmethod
    def from_spec(cls, spec: McpServerSpec) -> McpServerSettings:
        """A config entry from an already-validated spec.

        The transport was checked when the spec was built, so this only
        fills in the config-only defaults (enabled, disabled_tools)."""
        return cls.model_construct(
            **spec.model_dump(), enabled=True, disabled_tools=[],
        )


class McpSettings(BaseModel):
    """The config's ``mcp`` section."""

    model_config = ConfigDict(extra="forbid")

    servers: dict[str, McpServerSettings] = Field(default_factory=dict)

    @field_validator("servers")
    @classmethod
    def _validate_names(
        cls, value: dict[str, McpServerSettings],
    ) -> dict[str, McpServerSettings]:
        for name in value:
            if not name or not all(
                char.isalnum() or char in "_-" for char in name
            ):
                raise ValueError(
                    f"invalid MCP server name {name!r}: use letters, digits, "
                    "'_' or '-'"
                )
        return value


class PresetSettings(BaseModel):
    """One named preset: a model + sandbox profile."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    sandbox: str | None = None
    # Which model this preset's subagents run: unset = the preset's own
    # model, "same" = the spawning agent's (which an override may have
    # changed), anything else a key of "models". Checked in
    # SectionedConfig, which is the only place that sees the model map.
    subagent_model: str | None = None


class SectionedConfig(BaseModel):
    """The parsed config file (one pydantic root model: the whole file is
    validated in a single pass; ``models`` entries get their ``name`` from
    the section key)."""

    models: dict[str, ProviderProfile] = Field(default_factory=dict)
    sandboxes: dict[str, SandboxSettings] = Field(default_factory=dict)
    presets: dict[str, PresetSettings] = Field(default_factory=dict)
    theme: str = DEFAULT_THEME
    default_preset: str = "default"
    # Host-side MCP servers exposed as tools (see mcp.py).
    mcp: McpSettings = Field(default_factory=McpSettings)
    # Not a sandbox concern: the cap on tool-result text sent to the model.
    tool_output_limit: int | None = Field(default=None, ge=256)

    @field_validator("models", mode="before")
    @classmethod
    def _inject_names(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        return {name: {"name": name, **fields} for name, fields in value.items()}

    @model_validator(mode="after")
    def _validate_subagent_models(self) -> SectionedConfig:
        """A mistyped ``subagent_model`` fails at startup, not mid-turn."""
        for name, preset in self.presets.items():
            value = preset.subagent_model
            if value is None or value == "same" or value in self.models:
                continue
            raise ValueError(
                f"presets.{name}.subagent_model: no model named {value!r} — "
                'use a key of the "models" section, or "same" for the '
                f"spawning agent's model; available models: "
                + (", ".join(self.models) or "none")
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _flatten_ui_defaults(cls, data: Any) -> Any:
        """The file nests these under 'ui'/'defaults'; the model keeps them
        flat (theme, default_preset)."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        ui = data.pop("ui", None)
        if isinstance(ui, dict) and ui.get("theme"):
            data["theme"] = ui["theme"]
        defaults = data.pop("defaults", None)
        if isinstance(defaults, dict) and defaults.get("preset"):
            data["default_preset"] = defaults["preset"]
        return data

    def resolve_sandbox(self, name: str | None) -> tuple[str, SandboxSettings]:
        """Resolve a sandbox profile by name ("default" when None), with
        inheritance from ``sandboxes.default``."""
        key = name or "default"
        if key not in self.sandboxes:
            raise ConfigError(
                f"no sandbox profile named {key!r}; available: "
                + (", ".join(self.sandboxes) or "none")
            )
        settings = self.sandboxes[key]
        if key != "default" and "default" in self.sandboxes:
            settings = settings.merged_over(self.sandboxes["default"])
        return key, settings

    def resolve_model(self, name: str | None = None) -> tuple[str, ProviderProfile]:
        """Resolve a model profile by name, defaulting to the default
        preset's model."""
        key = name or self.default_preset_model()
        if key not in self.models:
            raise ConfigError(
                f"no model named {key!r}; available: " + (", ".join(self.models) or "none")
            )
        return key, self.models[key]

    def default_preset_model(self) -> str | None:
        preset = self.presets.get(self.default_preset)
        if preset and preset.model:
            return preset.model
        # No preset carrying a model: a single defined model is unambiguous.
        if len(self.models) == 1:
            return next(iter(self.models))
        return None

    def default_preset_sandbox(self) -> str | None:
        preset = self.presets.get(self.default_preset)
        return preset.sandbox if preset else None


def _format_validation_error(path: Path, exc: ValidationError) -> ConfigError:
    lines = [
        f"  - {'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']} (got {repr(e.get('input'))[:60]})"
        for e in exc.errors()
    ]
    return ConfigError(f"invalid config in {path}:\n" + "\n".join(lines))


def _read(path: Path) -> dict[str, Any]:
    """Read and parse the config file into a top-level object."""
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"could not read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"could not parse {path} as JSON:\n{exc}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a JSON object at the top level")
    return data


_SECTIONED_CACHE_SIZE = 1


@functools.lru_cache(maxsize=_SECTIONED_CACHE_SIZE)
def _load_cached(path: str, mtime_ns: int) -> SectionedConfig:
    """Parse+validate one config file, cached on (path, mtime). ``mtime_ns``
    is only the cache key; the file is re-read whenever it changes."""
    return _parse_sectioned(Path(path))


def _parse_sectioned(path: Path) -> SectionedConfig:
    data = _read(path)
    # Unknown top-level keys (e.g. 'server') are ignored: forward
    # compatibility with newer configs.
    try:
        sectioned = SectionedConfig.model_validate(data)
    except ValidationError as exc:
        raise _format_validation_error(path, exc) from None
    sectioned.sandboxes.setdefault("default", SandboxSettings())
    return sectioned


def load_sectioned(path: Path) -> SectionedConfig:
    """Load and validate the config file (cached on path + mtime)."""
    path = Path(path)
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return _parse_sectioned(path)
    return _load_cached(str(path), mtime_ns)


def ensure_config(path: Path = DEFAULT_CONFIG_PATH) -> list[str]:
    """Single startup check for the config file.

    Missing file: create one from the starter config. Anything else is left
    alone — load_sectioned reports malformed/invalid files properly."""
    if path.exists():
        return []
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(STARTER_CONFIG, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"could not create {path}: {exc}") from exc
    return [
        f"created starter config at {path} — edit it to point at your provider"
    ]


def save_preferences(
    path: Path,
    *,
    default_theme: str | None = None,
    default_profile: str | None = None,
) -> None:
    """Persist UI preferences (chosen theme / profile) into the config file so
    they carry over to the next session.

    ``default_profile`` lands where the loader reads it back: as
    ``defaults.preset`` (when a preset already carries that model) or as the
    default preset's model."""

    def mutate(data: dict[str, Any]) -> None:
        if default_theme is not None:
            data.setdefault("ui", {})["theme"] = default_theme
        if default_profile is not None:
            presets = data.setdefault("presets", {})
            defaults = data.setdefault("defaults", {})
            current = defaults.get("preset") or "default"
            matching = [
                name for name, fields in presets.items()
                if isinstance(fields, dict)
                and fields.get("model") == default_profile
            ]
            if matching:
                defaults["preset"] = matching[0]
            else:
                presets.setdefault(current, {})["model"] = default_profile

    _update(path, mutate)


def save_mcp_settings(path: Path, settings: McpSettings) -> None:
    """Persist the ``mcp`` section, leaving the rest of the file untouched.

    The host owns the config file (the UI sends commands, never paths), so
    this is the one place a server toggle or an added server is written
    back. A failed write is reported to the session's client; it is not
    fatal to the running session."""
    def mutate(data: dict[str, Any]) -> None:
        data["mcp"] = {
            "servers": {
                name: server.model_dump(mode="json", exclude_none=True)
                for name, server in settings.servers.items()
            },
        }

    _update(path, mutate)


def _update(path: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    """Read-modify-write the config under an advisory lock.

    Two processes write this file (the TUI its theme, the host its MCP
    servers and default model): without the lock one read-modify-write pair
    would silently drop the other's change."""
    lock_path = path.with_name(f"{path.name}.lock")
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                data = _read(path)
                mutate(data)
                _atomic_write(path, data)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    except OSError as exc:
        raise ConfigError(f"could not write {path}: {exc}") from exc


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    """Write JSON through a same-directory temp file and rename."""
    tmp = path.with_suffix(f".json.tmp-{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(data, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise ConfigError(f"could not write {path}: {exc}") from exc


def resolve_api_key(
    profile: ProviderProfile, env: dict[str, str] | None = None,
) -> str | None:
    """Read the API key from the env var named by ``api_key_env``.

    ``env`` defaults to this process's environment. The daemon resolves keys
    against its own environment, which it inherits from whichever client
    spawned it; rotating a key therefore requires a host restart. The
    mapping is used only for the lookup and is never persisted or logged."""
    if profile.api_key_env is None:
        return None
    source = os.environ if env is None else env
    key = source.get(profile.api_key_env)
    if not key:
        raise ConfigError(
            f"environment variable {profile.api_key_env!r} (api_key_env from config) is not set; "
            "the API key is read from the environment, never from the config file"
        )
    return key
