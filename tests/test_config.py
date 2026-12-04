"""Tests for config loading and validation."""

import json
from pathlib import Path

import pytest

from xarness.config import (
    ConfigError,
    CotStrength,
    RefSpec,
    SandboxSettings,
    SectionedConfig,
    load_sectioned,
    resolve_api_key,
    save_preferences,
)


def write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def minimal_model() -> dict:
    return {"base_url": "https://api.openai.com/v1", "api_key_env": "MY_KEY",
            "model_id": "gpt-4.1"}


def test_defaults_are_auto(tmp_path: Path) -> None:
    profile = load_sectioned(write(tmp_path, {"models": {"a": minimal_model()}})).models["a"]
    assert profile.max_context == "auto"
    assert profile.cot_strength is CotStrength.AUTO
    assert profile.auto_compact is True
    assert profile.auto_compact_threshold == 0.9
    assert profile.allow_fallbacks is False


@pytest.mark.parametrize("missing", ["base_url", "api_key_env", "model_id"])
def test_required_model_fields(tmp_path: Path, missing: str) -> None:
    entry = {k: v for k, v in minimal_model().items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        load_sectioned(write(tmp_path, {"models": {"a": entry}}))


def test_profile_fields_parsed(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        {"models": {"a": {
            "base_url": "https://api.openai.com/v1/",
            "api_key_env": "MY_KEY",
            "model_id": "gpt-4.1",
            "max_context": 128000,
            "cot_strength": "medium",
        }}},
    )
    profile = load_sectioned(path).models["a"]
    assert profile.base_url == "https://api.openai.com/v1"  # trailing slash trimmed
    assert profile.api_key_env == "MY_KEY"
    assert profile.model_id == "gpt-4.1"
    assert profile.max_context == 128_000
    assert profile.cot_strength is CotStrength.MEDIUM
    assert profile.name == "a"  # implied by the section key


def test_null_api_key_env_needs_no_key(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {"a": {
        "base_url": "http://127.0.0.1:8080/v1",
        "api_key_env": None,
        "model_id": "qwen",
    }}})
    profile = load_sectioned(path).models["a"]
    assert profile.api_key_env is None
    assert resolve_api_key(profile) is None


def test_empty_api_key_env_is_normalized_to_none(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {"a": {
        "base_url": "http://127.0.0.1:8080/v1",
        "api_key_env": "",
        "model_id": "qwen",
    }}})
    assert load_sectioned(path).models["a"].api_key_env is None


def test_resolve_api_key_reads_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write(tmp_path, {"models": {"a": {**minimal_model(), "api_key_env": "MY_KEY"}}})
    profile = load_sectioned(path).models["a"]
    monkeypatch.setenv("MY_KEY", "sk-test")
    assert resolve_api_key(profile) == "sk-test"
    monkeypatch.delenv("MY_KEY")
    with pytest.raises(ConfigError, match="MY_KEY"):
        resolve_api_key(profile)


def test_resolve_model_by_default_preset(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        {
            "models": {
                "a": {"base_url": "https://a.example/v1", "api_key_env": "MY_KEY", "model_id": "model-a"},
                "b": {"base_url": "https://b.example/v1", "api_key_env": "MY_KEY", "model_id": "model-b"},
            },
            "presets": {"default": {"model": "b"}},
        },
    )
    sectioned = load_sectioned(path)
    assert sectioned.resolve_model(None)[0] == "b"
    assert sectioned.resolve_model("a")[0] == "a"


def test_resolve_model_errors_list_available(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {
        "a": {"base_url": "https://a.example/v1", "api_key_env": "MY_KEY", "model_id": "model-a"},
    }})
    with pytest.raises(ConfigError, match="available: a"):
        load_sectioned(path).resolve_model("nope")


def test_resolve_model_no_models_says_none(tmp_path: Path) -> None:
    path = write(tmp_path, {})
    with pytest.raises(ConfigError, match="available: none"):
        load_sectioned(path).resolve_model(None)


def test_default_theme(tmp_path: Path) -> None:
    path = write(tmp_path, {"ui": {"theme": "one-light"}})
    assert load_sectioned(path).theme == "one-light"
    path2 = write(tmp_path, {})
    assert load_sectioned(path2).theme == "ayu-darker"  # default


def test_save_preferences(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        {
            "models": {
                "a": {"base_url": "https://x.test/v1", "api_key_env": "MY_KEY", "model_id": "m"},
                "b": {"base_url": "https://y.test/v1", "api_key_env": "MY_KEY", "model_id": "m2"},
            },
            "presets": {"default": {"model": "a"}},
        },
    )
    save_preferences(path, default_theme="one-light", default_profile="b")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["ui"]["theme"] == "one-light"
    assert load_sectioned(path).resolve_model(None)[0] == "b"


def test_save_preferences_prefers_matching_preset(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        {
            "models": {
                "a": {"base_url": "https://api.example.test/v1", "api_key_env": "MY_KEY", "model_id": "a"},
                "b": {"base_url": "https://api.example.test/v1", "api_key_env": "MY_KEY", "model_id": "b"},
            },
            "presets": {"default": {"model": "a"}, "fast": {"model": "b"}},
            "defaults": {"preset": "default"},
        },
    )
    save_preferences(path, default_profile="b")
    data = json.loads(path.read_text())
    assert data["defaults"]["preset"] == "fast"
    assert load_sectioned(path).default_preset_model() == "b"


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        load_sectioned(tmp_path / "nope.json")


def test_malformed_json_reports_file(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="could not parse"):
        load_sectioned(path)


def test_invalid_field_names_the_field(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {"a": {**minimal_model(), "cot_strength": "maximum"}}})
    with pytest.raises(ConfigError, match="cot_strength") as excinfo:
        load_sectioned(path)
    # No raw pydantic traceback text in the message.
    assert "Traceback" not in str(excinfo.value)


def test_missing_required_field_is_specific(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {"a": {"base_url": "https://api.openai.com/v1"}}})
    with pytest.raises(ConfigError, match="model_id"):
        load_sectioned(path)


def test_negative_max_context_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {"a": {**minimal_model(), "max_context": -5}}})
    with pytest.raises(ConfigError, match="max_context"):
        load_sectioned(path)


def test_typo_field_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {"a": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1",  # typo: should be model_id
    }}})
    with pytest.raises(ConfigError, match="model"):
        load_sectioned(path)


def test_auto_compact_options_honored(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {"a": {
        **minimal_model(), "auto_compact": True, "auto_compact_threshold": 0.75,
    }}})
    profile = load_sectioned(path).models["a"]
    assert profile.auto_compact is True
    assert profile.auto_compact_threshold == 0.75


@pytest.mark.parametrize("threshold", [0, -0.5, 1.5])
def test_bad_auto_compact_threshold_rejected(tmp_path: Path, threshold: float) -> None:
    path = write(tmp_path, {"models": {"a": {
        **minimal_model(), "auto_compact_threshold": threshold,
    }}})
    with pytest.raises(ConfigError, match="auto_compact_threshold"):
        load_sectioned(path)


def test_sandbox_settings_defaults() -> None:
    settings = SandboxSettings()
    # On by default; `xarness --network false` (or a sandbox profile) turns
    # it off, and the sandbox then sets UV_OFFLINE and drops the net namespace.
    assert settings.allow_network is True
    # GPU device/sysfs binds are on by default; `xarness --gpu false` (or a
    # profile's gpu_access: false) keeps them out of the container.
    assert settings.gpu_access is True
    assert settings.allow_git_write is False  # secure by default
    assert settings.use_sandbox is True
    assert settings.enable_tracking is True
    assert settings.auto_include_refs == []


def test_tool_output_limit_is_top_level(tmp_path: Path, caplog) -> None:
    """The output cap is a tool-registry concern, not a sandbox one: it
    lives at the config's top level only. A stale sandbox-level key is
    ignored (with a warning) instead of failing validation."""
    path = write(tmp_path, {"tool_output_limit": 4096})
    config = load_sectioned(path)
    assert config.tool_output_limit == 4096

    with caplog.at_level("WARNING"):
        _, settings = load_sectioned(write(tmp_path, {
            "sandboxes": {"default": {"tool_output_limit": 8192}},
        })).resolve_sandbox("default")
    assert not hasattr(settings, "tool_output_limit")
    assert any("tool_output_limit" in r.message for r in caplog.records)
    # The sandbox key neither round-trips nor shadows the root value.
    sectioned = load_sectioned(write(tmp_path, {
        "tool_output_limit": 4096,
        "sandboxes": {"default": {"tool_output_limit": 8192}},
    }))
    _, settings = sectioned.resolve_sandbox("default")
    assert sectioned.tool_output_limit == 4096
    assert "tool_output_limit" not in settings.model_dump()


def test_legacy_use_container_key_is_rejected_with_the_new_name(tmp_path: Path) -> None:
    """The setting was renamed to use_sandbox; the old key fails with a
    message naming its replacement instead of pydantic's extra_forbidden."""
    path = write(tmp_path, {"sandboxes": {"default": {"use_container": False}}})
    with pytest.raises(ConfigError, match="use_sandbox"):
        load_sectioned(path)


def test_subagent_model_lives_in_the_preset(tmp_path: Path) -> None:
    """`subagent_model` is a preset key: unset by default, "same" and a
    model key both accepted, and a typo fails at load with the key named."""
    def write_presets(presets: dict) -> Path:
        return write(tmp_path, {
            "models": {
                "a": minimal_model(),
                "b": {**minimal_model(), "model_id": "gpt-4.1-mini"},
            },
            "presets": presets,
        })

    config = load_sectioned(write_presets({"default": {"model": "a"}}))
    assert config.presets["default"].subagent_model is None
    config = load_sectioned(write_presets({
        "default": {"model": "a", "subagent_model": "same"},
        "cheap": {"model": "a", "subagent_model": "b"},
    }))
    assert config.presets["default"].subagent_model == "same"
    assert config.presets["cheap"].subagent_model == "b"

    with pytest.raises(ConfigError, match=r"presets.cheap.subagent_model"):
        load_sectioned(write_presets({
            "cheap": {"model": "a", "subagent_model": "gpt-4.1-mini"},
        }))


def test_sandbox_inheritance_over_default(tmp_path: Path) -> None:
    path = write(tmp_path, {
        "sandboxes": {
            "default": {"allow_network": False},
            "fast": {"gpu_access": False},
        },
    })
    _, settings = load_sectioned(path).resolve_sandbox("fast")
    assert settings.allow_network is False  # inherited
    assert settings.gpu_access is False  # overridden


def test_sandbox_ref_with_dotdot_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, {
        "sandboxes": {"default": {"auto_include_refs": ["../escape"]}},
    })
    with pytest.raises(ConfigError, match=r"\.\."):
        load_sectioned(path)


def test_ref_spec_entries(tmp_path: Path) -> None:
    path = write(tmp_path, {
        "sandboxes": {"default": {"auto_include_refs": [
            "~/notes/api.md",
            {"path": "docs/spec.md", "mount": ".venv", "read_only": False},
        ]}},
    })
    refs = load_sectioned(path).resolve_sandbox(None)[1].auto_include_refs
    assert refs[0] == RefSpec(path="~/notes/api.md")
    spec = refs[1]
    assert spec.path == "docs/spec.md"
    assert spec.mount == ".venv"
    assert spec.read_only is False


def test_ref_spec_bad_mount_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, {
        "sandboxes": {"default": {"auto_include_refs": [
            {"path": "x", "mount": "../escape"},
        ]}},
    })
    with pytest.raises(ConfigError, match="mount"):
        load_sectioned(path)


def test_filter_list_rejects_dot_dotdot_and_absolute(tmp_path: Path) -> None:
    for i, bad in enumerate((".", "..", "/etc", "a/../b")):
        directory = tmp_path / str(i)
        directory.mkdir()
        path = write(directory, {
            "sandboxes": {"default": {"filter_list": [bad]}},
        })
        with pytest.raises(ConfigError, match="filter path"):
            load_sectioned(path)


def test_sandbox_unknown_key_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, {
        "sandboxes": {"default": {"netwrok": True}},
    })
    with pytest.raises(ConfigError, match="netwrok"):
        load_sectioned(path)


def test_resolve_sandbox_error_says_none_when_no_profiles() -> None:
    sectioned = SectionedConfig()
    with pytest.raises(ConfigError) as exc:
        sectioned.resolve_sandbox(None)
    assert "available: none" in str(exc.value)


def test_unknown_server_section_is_ignored(tmp_path: Path) -> None:
    """The old "server" section no longer exists; unknown sections don't
    break config loading."""
    path = write(tmp_path, {"server": {"port": 8080}})
    assert load_sectioned(path).models == {}


def test_auto_context_and_effort_parse(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {"a": {
        **minimal_model(), "max_context": "auto", "cot_strength": "auto",
    }}})
    profile = load_sectioned(path).resolve_model("a")[1]
    assert profile.max_context == "auto"
    assert profile.cot_strength is CotStrength.AUTO


def test_bad_context_rejected(tmp_path: Path) -> None:
    for bad in ("huge", -1, 0):
        path = write(tmp_path, {"models": {"a": {
            **minimal_model(), "max_context": bad,
        }}})
        with pytest.raises(ConfigError, match="max_context"):
            load_sectioned(path)


def test_bad_effort_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, {"models": {"a": {
        **minimal_model(), "cot_strength": "maximum",
    }}})
    with pytest.raises(ConfigError, match="cot_strength"):
        load_sectioned(path)
