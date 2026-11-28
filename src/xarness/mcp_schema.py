"""MCP ``inputSchema`` -> pydantic args model, for the kernel and the tools.

One model per MCP tool is the single source for the kernel's signature,
validation and the typed error text. The mapper is deliberately lenient: an
argument model must never be *tighter* than the server's own schema, so
``oneOf``/``anyOf``/``$ref`` and a missing ``type`` degrade to ``Any``, every
model allows extra keys, and a tool whose schema cannot be represented at all
is simply absent from the kernel namespace (it stays reachable through
``mcp(server, tool, **kwargs)``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

# A nested object model deeper than this degrades to dict[str, Any]; real
# tool schemas are shallow, and this bounds recursive $refs.
MAX_DEPTH = 4

_JSON_TYPES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "null": type(None),
}


@dataclass(slots=True)
class McpSchema:
    """The derived argument model plus the human labels used in errors."""

    model: type[BaseModel]
    type_labels: dict[str, str] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    # name -> (required, type label, default repr) for kernel signatures.
    params: list[tuple[str, bool, str, str | None]] = field(default_factory=list)
    summary: str = ""


def _deref(schema: Any, defs: dict[str, Any], depth: int) -> Any:
    """Follow a $ref / single-variant oneOf once (bounded)."""
    if not isinstance(schema, dict) or depth > 20:
        return schema
    if "$ref" in schema:
        name = str(schema["$ref"]).rsplit("/", 1)[-1]
        target = defs.get(name)
        if isinstance(target, dict):
            merged = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
            return _deref(merged, defs, depth + 1)
        return {}
    for key in ("oneOf", "anyOf"):
        variants = schema.get(key)
        if isinstance(variants, list):
            non_null = [
                v for v in variants
                if not (isinstance(v, dict) and v.get("type") == "null")
            ]
            if len(non_null) == 1:
                rest = {k: v for k, v in schema.items() if k != key}
                return _deref({**non_null[0], **rest}, defs, depth + 1)
            return {}  # several shapes: Any
    return schema


def _schema_types(schema: dict[str, Any]) -> list[str]:
    value = schema.get("type")
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str) and v != "null"]
    if "enum" in schema:
        return []
    return []


def type_label(schema: Any, defs: dict[str, Any], depth: int = 0) -> str:
    """The human label for one property (``integer``, ``array of string``…)."""
    raw = schema if isinstance(schema, dict) else {}
    for key in ("oneOf", "anyOf"):
        variants = raw.get(key)
        if isinstance(variants, list):
            labels = [
                type_label(v, defs, depth + 1)
                for v in variants
                if not (isinstance(v, dict) and v.get("type") == "null")
            ]
            return " or ".join(dict.fromkeys(labels)) or "any"
    schema = _deref(raw, defs, 0)
    if not isinstance(schema, dict) or not schema:
        return "any"
    if "enum" in schema:
        values = ", ".join(repr(v) for v in schema["enum"][:5])
        return f"one of {values}"
    types = _schema_types(schema)
    if not types:
        return "object" if "properties" in schema else "any"
    labels = []
    for kind in types:
        if kind == "array":
            items = schema.get("items")
            labels.append(
                f"array of {type_label(items, defs, depth + 1)}"
                if items is not None else "array")
        elif kind == "object":
            labels.append("object")
        else:
            labels.append(kind)
    return " or ".join(labels)


def _python_type(
    schema: Any, defs: dict[str, Any], name: str, depth: int,
) -> tuple[Any, str]:
    """The python annotation and human label for one property.

    ``type: ["string", "null"]`` keeps the ``null``: dropping it would make
    the model *tighter* than the server, so an explicit ``None`` for a
    nullable field would be refused here while the server would accept it.
    """
    raw = schema if isinstance(schema, dict) else {}
    nullable = isinstance(raw.get("type"), list) and "null" in raw["type"]
    python_type, label = _base_python_type(raw, defs, name, depth)
    if nullable and python_type is not Any and python_type is not type(None):
        return python_type | None, label
    return python_type, label


def _base_python_type(
    raw: dict[str, Any], defs: dict[str, Any], name: str, depth: int,
) -> tuple[Any, str]:
    schema = _deref(raw, defs, 0)
    if not isinstance(schema, dict) or not schema:
        return Any, "any"
    for key in ("oneOf", "anyOf"):
        if key in raw:
            return Any, type_label(raw, defs)
    if "enum" in schema:
        values = schema["enum"]
        if values and all(isinstance(v, (str, int)) for v in values):
            return Literal[tuple(values)], type_label(raw, defs)
        return Any, type_label(raw, defs)
    if "$ref" in raw:
        return Any, type_label(raw, defs)
    types = _schema_types(schema)
    if not types:
        if "properties" in schema:
            model = _object_model(schema, defs, name, depth + 1)
            return model, "object"
        return Any, "any"
    kind = types[0]
    if kind == "array":
        items = schema.get("items")
        inner, _label = _python_type(items, defs, f"{name}_item", depth + 1)
        return list[inner], type_label(raw, defs)  # type: ignore[valid-type]
    if kind == "object":
        if isinstance(schema.get("properties"), dict) and depth < MAX_DEPTH:
            return _object_model(schema, defs, name, depth + 1), "object"
        return dict[str, Any], "object"
    return _JSON_TYPES.get(kind, Any), type_label(raw, defs)


def _object_model(
    schema: dict[str, Any], defs: dict[str, Any], name: str, depth: int,
) -> type[BaseModel]:
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return create_model(
            _safe_name(name), __config__=ConfigDict(extra="allow"),
        )
    required = {
        item for item in (schema.get("required") or []) if isinstance(item, str)
    }
    fields: dict[str, Any] = {}
    for prop, raw in properties.items():
        if not isinstance(prop, str):
            continue
        python_type, label = _python_type(
            raw, defs, f"{name}_{prop}", depth + 1)
        raw_dict = raw if isinstance(raw, dict) else {}
        info: dict[str, Any] = {}
        if isinstance(raw_dict.get("description"), str):
            info["description"] = raw_dict["description"]
        if prop in required:
            default = ...
        elif "default" in raw_dict:
            default = raw_dict["default"]
        else:
            default = None
        fields[prop] = (python_type, Field(default, **info))
    return create_model(
        _safe_name(name), __config__=ConfigDict(extra="allow"), **fields,
    )


def _safe_name(value: str) -> str:
    cleaned = "".join(
        char if char.isalnum() or char == "_" else "_" for char in value)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"mcp_{cleaned}"
    return f"{cleaned}_args"


def build(input_schema: dict[str, Any] | None, tool_name: str = "tool") -> McpSchema:
    """Map one server-side ``inputSchema`` into a lenient args model."""
    schema = input_schema if isinstance(input_schema, dict) else {}
    defs = schema.get("$defs") or schema.get("definitions") or {}
    if not isinstance(defs, dict):
        defs = {}
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        properties = {}
    required = {
        item for item in (schema.get("required") or []) if isinstance(item, str)
    }
    model = _object_model(schema, defs, tool_name, 0)
    labels: dict[str, str] = {}
    defaults: dict[str, Any] = {}
    params: list[tuple[str, bool, str, str | None]] = []
    for prop, raw in properties.items():
        if not isinstance(prop, str):
            continue
        labels[prop] = type_label(raw, defs)
        raw_dict = raw if isinstance(raw, dict) else {}
        is_required = prop in required
        if "default" in raw_dict:
            defaults[prop] = raw_dict["default"]
        default_repr = None
        if not is_required:
            default = raw_dict.get("default", None)
            defaults.setdefault(prop, default)
            default_repr = repr(default)
        params.append((prop, is_required, labels[prop], default_repr))
    description = str(schema.get("description") or "").strip()
    return McpSchema(
        model=model, type_labels=labels, defaults=defaults, params=params,
        summary="",
    )


def summary(tool_name: str, description: str, derived: McpSchema) -> str:
    """The one-line table row a bare ``mcp.<server>`` prints."""
    first = (description or "").strip().splitlines()[0].strip() if description else ""
    args = ", ".join(
        f"{name}*" if required else f"{name}?"
        for name, required, _label, _default in derived.params
    )
    text = f"{tool_name} — {first or tool_name}"
    if args:
        text += f"; args: {args}"
    return text


_TYPE_WORDS = {
    "int_type": "integer",
    "int_parsing": "integer",
    "int_from_float": "integer",
    "float_type": "number",
    "float_parsing": "number",
    "bool_type": "boolean",
    "bool_parsing": "boolean",
    "string_type": "string",
    "list_type": "array",
    "dict_type": "object",
    "tuple_type": "array",
    "set_type": "array",
}


def _input_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    return type(value).__name__


def render_validation(
    exc: ValidationError, derived: McpSchema,
) -> str:
    """Rewrite pydantic's error text into parameter/type language.

    The model has no schema in front of it in the kernel, so "Input should be
    a valid integer" is useless: name the parameter, the expected type(s) and
    the default. ``exa.search: num_results must be integer, got str
    (default 5); query is required (string)``.
    """
    lines: list[str] = []
    for error in exc.errors():
        loc = ".".join(str(part) for part in error.get("loc", ()))
        label = derived.type_labels.get(loc.split(".")[0], "any")
        kind = error.get("type", "")
        default = derived.defaults.get(loc)
        suffix = f" (default {default!r})" if default is not None else ""
        if kind == "missing":
            lines.append(f"{loc} is required ({label})")
        elif kind in _TYPE_WORDS:
            lines.append(
                f"{loc} must be {_TYPE_WORDS[kind]}, got "
                f"{_input_name(error.get('input'))}{suffix}")
        elif kind in ("literal_error", "enum"):
            lines.append(f"{loc} must be {label}{suffix}")
        else:
            message = error.get("msg", "invalid value")
            lines.append(f"{loc}: {message}" if loc else message)
    return "; ".join(lines)
