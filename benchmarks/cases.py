"""Paired cases: the same text with the right answer allowed, and with it missing from the enum."""
import json
from pathlib import Path


def pairs():
    for line in (Path(__file__).parent / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        for present in (True, False):
            choices = [*case["others"], case["answer"]] if present else case["others"]
            field = case["field"]
            schema = {"type": "object", "properties": {field: {"enum": choices}}, "required": [field], "additionalProperties": False}
            question = f"Text: {case['text']}\n\nWhat is the {field.replace('_', ' ')} of this text?"
            yield case, present, schema, question
