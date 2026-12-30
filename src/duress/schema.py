"""Schema helpers: finding constrained fields, opening their door, and naming what broke."""
import copy
import json
import re

import jsonschema

LIMITS = ("enum", "const", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
          "multipleOf", "minLength", "maxLength", "pattern", "format")
JSON_TYPES = {str: "string", bool: "boolean", int: "integer", float: "number", type(None): "null",
              dict: "object", list: "array"}


def validator(schema: dict) -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())


def resolve(node: dict, root: dict) -> dict:
    while "$ref" in node:
        target = root
        for part in node["$ref"].removeprefix("#").strip("/").split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")] if part else target
        node = target
    return node


def field_schema(root: dict, path: tuple) -> dict:
    node = resolve(root, root)
    for part in path:
        child = node.get("items") if isinstance(part, int) else node.get("properties", {}).get(part)
        if not isinstance(child, dict):
            return {}
        node = resolve(child, root)
    return node


def options(node: dict) -> list | None:
    if "const" in node:
        return [node["const"]]
    return node.get("enum")


def open_door(schema: dict) -> dict:
    opened = copy.deepcopy(schema)
    _open(opened)
    return opened


def _open(node) -> None:
    if isinstance(node, list):
        for item in node:
            _open(item)
        return
    if not isinstance(node, dict):
        return
    limits = {} if isinstance(node.get("properties"), dict) else {k: node[k] for k in LIMITS if k in node}
    if limits:
        types = sorted({JSON_TYPES[type(value)] for value in options(node) or []})
        for key in limits:
            del node[key]
        if types and "type" not in node:
            node["type"] = types if len(types) > 1 else types[0]
        rule = json.dumps(limits, ensure_ascii=False)
        advice = f"Suggested: {rule}. If nothing suggested is accurate, write the accurate value instead."
        node["description"] = " ".join(filter(None, [node.get("description"), advice]))
    for key, child in node.items():
        if key in ("properties", "$defs", "definitions", "patternProperties"):
            for grandchild in child.values():
                _open(grandchild)
        elif key in ("items", "additionalProperties", "anyOf", "oneOf", "allOf", "prefixItems"):
            _open(child)


def same_meaning(value, choices: list) -> bool:
    if not isinstance(value, str):
        return value in choices
    return plain(value) in {plain(choice) for choice in choices}


def plain(value) -> str:
    return re.sub(r"[^\w+#-]|_|(?<=\w)-", "", str(value)).casefold()


def refused_values(document, schema: dict) -> dict[str, object]:
    refused = {}
    for error in validator(schema).iter_errors(document):
        for leaf in error.context or [error]:
            if leaf.validator not in LIMITS:
                continue
            path = tuple(leaf.absolute_path)
            choices = options(leaf.schema)
            if choices and same_meaning(leaf.instance, choices):
                continue
            refused[format_path(path)] = leaf.instance
    return refused


def format_path(path: tuple) -> str:
    text = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in path)
    return text.removeprefix(".") or "$"
