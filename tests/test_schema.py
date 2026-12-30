"""Tests for schema helpers and JSON spans."""
import json

from hypothesis import given, strategies as st

from duress.schema import field_schema, open_door, refused_values
from duress.spans import scalar_spans

SCHEMA = {
    "type": "object",
    "properties": {
        "mood": {"enum": ["good", "bad"], "description": "Overall mood."},
        "minimum": {"type": "integer", "minimum": 1, "maximum": 5},
        "items": {"type": "array", "items": {"$ref": "#/$defs/item"}},
    },
    "required": ["mood"],
    "$defs": {"item": {"type": "object", "properties": {"kind": {"const": "a"}}}},
}


def test_open_door_removes_limits_and_keeps_structure():
    opened = open_door(SCHEMA)
    mood = opened["properties"]["mood"]
    assert "enum" not in mood and mood["type"] == "string"
    assert mood["description"].startswith("Overall mood.") and '"good"' in mood["description"]
    assert set(opened["properties"]) == {"mood", "minimum", "items"}
    assert "const" not in opened["$defs"]["item"]["properties"]["kind"]
    assert SCHEMA["properties"]["mood"]["enum"] == ["good", "bad"]


def test_refused_values_ignores_case_but_not_meaning():
    assert refused_values({"mood": "Good"}, SCHEMA) == {}
    document = {"mood": "awful", "minimum": 9, "items": [{"kind": "a"}, {"kind": "b"}]}
    assert refused_values(document, SCHEMA) == {"mood": "awful", "minimum": 9, "items[1].kind": "b"}


def test_refused_values_sees_inside_any_of():
    schema = {"type": "object", "properties": {"x": {"anyOf": [{"enum": ["a"]}, {"type": "null"}]}}}
    assert refused_values({"x": "b"}, schema) == {"x": "b"}


def test_field_schema_follows_refs_and_arrays():
    assert field_schema(SCHEMA, ("items", 3, "kind")) == {"const": "a"}
    assert field_schema(SCHEMA, ("missing",)) == {}


values = st.recursive(st.none() | st.booleans() | st.integers() | st.text(),
                      lambda children: st.lists(children, max_size=3) | st.dictionaries(st.text(), children, max_size=3))


@given(values, st.sampled_from([None, 2]))
def test_spans_point_at_the_right_values(document, indent):
    text = json.dumps(document, ensure_ascii=False, indent=indent)
    for path, start, end in scalar_spans(text):
        expected = document
        for part in path:
            expected = expected[part]
        assert json.loads(text.encode()[start:end]) == expected
