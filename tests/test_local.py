"""Pressure meter tests with a scripted model instead of real weights."""
import numpy as np

from duress import Vocabulary
from duress.engine import STRICT_ESCAPES
from duress.local import LocalModel


class Scripted(LocalModel):
    def __init__(self, desired: str, certainty: float = 0.9):
        self.vocabulary = Vocabulary.raw_bytes(STRICT_ESCAPES)
        self.desired = desired.encode()
        self.certainty = certainty

    def _encode(self, prompt):
        return []

    def _forward(self, ids, cache):
        position = (cache or 0) + len(ids)
        probabilities = np.full(257, (1 - self.certainty) / 256)
        following = self.desired[position] if position < len(self.desired) else 256
        probabilities[following] = self.certainty
        if following < 128 and chr(following).isalpha():
            probabilities[following ^ 32] = (1 - self.certainty) / 2
        return probabilities, position


def schema(node):
    return {"type": "object", "properties": {"x": node}, "required": ["x"], "additionalProperties": False}


def field(desired, node):
    result = Scripted(desired).generate("", schema(node))
    return result.fields[0], result


def test_allowed_answer_has_low_pressure():
    found, result = field('{"x": "good"}', {"enum": ["good", "bad"]})
    assert result.json == {"x": "good"}
    assert found.pressure < 0.2 and found.wanted is None


def test_missing_option_has_high_pressure_and_names_what_was_wanted():
    found, _ = field('{"x": "sarcastic"}', {"enum": ["good", "bad"]})
    assert found.value in ("good", "bad")
    assert found.pressure > 0.85
    assert found.wanted == "sarcastic"


def test_case_difference_is_not_pressure():
    found, _ = field('{"x": "Good"}', {"enum": ["good", "bad"]})
    assert found.pressure < 0.2


def test_blocked_minus_sign_is_pressure():
    found, _ = field('{"x": -5}', {"type": "integer", "minimum": 0, "maximum": 9})
    assert found.pressure > 0.85
    assert found.wanted == "-5"


def test_free_text_has_no_pressure():
    found, result = field('{"x": "any words, really"}', {"type": "string"})
    assert result.json == {"x": "any words, really"}
    assert found.pressure < 0.2


def test_endless_whitespace_is_cut_short():
    found, result = field('{"x":' + " " * 500, {"enum": ["good"]})
    assert result.json == {"x": "good"}
