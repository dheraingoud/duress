"""Maps each scalar value in a JSON text to its path and byte range."""
import json
from json.decoder import scanstring


def scalar_spans(text: str) -> list[tuple[tuple, int, int]]:
    spans: list[tuple[tuple, int, int]] = []
    _value(text, _skip(text, 0), (), spans)
    return [(path, len(text[:start].encode()), len(text[:end].encode())) for path, start, end in spans]


def _skip(text: str, index: int) -> int:
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    return index


def _value(text: str, index: int, path: tuple, spans: list) -> int:
    if text[index] == "{":
        return _members(text, index, path, spans, "}")
    if text[index] == "[":
        return _members(text, index, path, spans, "]")
    _, end = json.JSONDecoder().raw_decode(text, index)
    spans.append((path, index, end))
    return end


def _members(text: str, index: int, path: tuple, spans: list, closer: str) -> int:
    position = 0
    index = _skip(text, index + 1)
    while text[index] != closer:
        part = position
        if closer == "}":
            part, index = scanstring(text, index + 1)
            index = _skip(text, _skip(text, index) + 1)
        index = _skip(text, _value(text, index, (*path, part), spans))
        if text[index] == ",":
            index = _skip(text, index + 1)
        position += 1
    return index + 1
