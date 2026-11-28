"""MCP inputSchema mapping and the kernel's ``mcp`` namespace."""

import asyncio

import pytest
from pydantic import ValidationError

from xarness import mcp_schema
from xarness.mcp import McpToolMeta
from xarness.repl import ReplSession
from xarness.tools import (
    ToolResult,
    build_capabilities,
    build_repl_skills,
    mcp_tools,
)

SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "num_results": {"type": "integer", "default": 5},
        "tags": {"type": "array", "items": {"type": "string"}},
        "choice": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        "nested": {
            "type": "object",
            "properties": {"a": {"type": "boolean"}},
            "required": ["a"],
        },
        "enum": {"type": "string", "enum": ["a", "b"]},
    },
    "required": ["query"],
}


def _meta(name: str = "search", server: str = "exa") -> McpToolMeta:
    return McpToolMeta(
        server=server, name=name, description="Search the web",
        input_schema=SCHEMA, exposed_name=f"mcp__{server}__{name}",
    )


class FakeMcp:
    def __init__(self) -> None:
        self.calls = []

    def tool_specs(self):
        return [_meta()]

    def connected_server_names(self):
        return ["exa"]

    def server_tool_names(self, server):
        return ["search"]

    async def call(self, server, tool, arguments):
        self.calls.append((server, tool, arguments))
        if tool != "search":
            return ToolResult(status="error", content=f"no tool '{tool}'")
        return ToolResult(status="ok", content=f"{server}/{tool}: {arguments}")


def test_mapper_maps_required_defaults_enums_arrays_and_nested():
    derived = mcp_schema.build(SCHEMA, "search")
    assert derived.type_labels["query"] == "string"
    assert derived.type_labels["num_results"] == "integer"
    assert derived.type_labels["tags"] == "array of string"
    assert derived.type_labels["choice"] == "string or integer"
    assert "search_nested_args" in str(derived.model.model_json_schema())
    assert derived.defaults["num_results"] == 5
    params = {
        name: (required, label)
        for name, required, label, _default in derived.params
    }
    assert params["query"] == (True, "string")
    assert params["num_results"] == (False, "integer")


def test_mapper_degrades_one_of_and_a_missing_type_to_any():
    derived = mcp_schema.build({
        "type": "object",
        "properties": {"anything": {}, "many": {"oneOf": [
            {"type": "string"}, {"type": "integer"}]}},
    })
    assert derived.type_labels["anything"] == "any"
    assert derived.type_labels["many"] == "string or integer"
    valid = derived.model.model_validate({"many": {"anything": [1]}})
    assert valid.many == {"anything": [1]}


def test_nullable_fields_stay_optional_in_the_derived_model():
    """``type: ["string", "null"]`` must keep its null.

    Dropping it would make the args model tighter than the server: an
    explicit ``None`` would be refused here while the server accepts it.
    """
    derived = mcp_schema.build({
        "type": "object",
        "properties": {
            "note": {"type": ["string", "null"]},
            "limit": {"type": ["integer", "null"], "default": 3},
        },
    })
    assert derived.model.model_validate(
        {"note": None, "limit": None}).note is None
    assert derived.model.model_validate({"note": "x"}).note == "x"
    assert derived.type_labels["note"] == "string"


def test_typed_validation_error_names_the_parameter_and_type():
    derived = mcp_schema.build(SCHEMA)
    with pytest.raises(ValidationError) as caught:
        derived.model.model_validate({"num_results": "abc"})
    text = mcp_schema.render_validation(caught.value, derived)
    assert "query is required (string)" in text
    assert "num_results must be integer, got str (default 5)" in text


def test_mcp_native_tools_keep_the_server_schema_and_validate():
    tools = mcp_tools(FakeMcp())
    search = next(tool for tool in tools if tool.name == "mcp__exa__search")
    # The provider still gets the server's own schema (unchanged).
    assert search.schema["properties"]["query"] == {"type": "string"}
    result = asyncio.run(search.handler(
        search.args_model.model_validate({"query": "x", "unknown": 1})))
    # Extra keys survive (never tighter than the server).
    assert result.status == "ok"


def _manifest() -> dict:
    derived = mcp_schema.build(SCHEMA, "search")
    return {"exa": {"tools": {"search": {
        "description": "Search the web",
        "summary": mcp_schema.summary("search", "Search the web", derived),
        "params": [list(item) for item in derived.params],
    }}}}


def _kernel_skills() -> dict:
    from types import SimpleNamespace

    sandbox = SimpleNamespace(read_only=False, use_sandbox=False)
    capabilities = build_capabilities(
        sandbox, None, "write", mcp=FakeMcp(), interface="repl")
    return build_repl_skills(capabilities)


def test_namespace_call_dir_repr_and_fallback_are_equivalent():
    async def go():
        session = ReplSession(None, default_timeout=5)
        session.skills = {"mcp": _kernel_skills()["mcp"]}
        session.mcp_manifest = _manifest()
        try:
            called = await session.execute(
                "print(await mcp.exa.search(query='x'))")
            assert called.status == "ok"
            assert "exa/search: {'query': 'x'}" in called.text

            listed = await session.execute("print(dir(mcp.exa))")
            assert listed.text.strip() == "['search']"

            table = await session.execute("mcp.exa")
            assert "search — Search the web" in table.text
            assert "query*" in table.text

            fallback = await session.execute(
                "print(await mcp('exa', 'search', query='x'))")
            assert fallback.text.strip() == called.text.strip()

            unknown = await session.execute(
                "await mcp('exa', 'serch', query='x')")
            assert unknown.status == "error"
            assert "did you mean: search" in unknown.text
        finally:
            await session.close(force=True)

    asyncio.run(go())


def test_namespace_survives_a_kernel_restart_without_install():
    async def go():
        session = ReplSession(None, default_timeout=5)
        session.skills = {"mcp": _kernel_skills()["mcp"]}
        session.mcp_manifest = _manifest()
        try:
            first = await session.execute(
                "print(await mcp.exa.search(query='a'))")
            assert first.status == "ok"
            await session.close(force=True)
            second = await session.execute(
                "print(await mcp.exa.search(query='b'))")
            assert second.status == "ok"
            assert "query': 'b'" in second.text
        finally:
            await session.close(force=True)

    asyncio.run(go())
