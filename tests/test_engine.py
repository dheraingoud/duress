"""Engine tests: known cases plus a fuzz check that jsonschema-valid documents are never rejected."""
import json
import threading

import jsonschema
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from tokenizers import Tokenizer, decoders, models

from duress.engine import STRICT_ESCAPES
from duress import EngineError, Grammar, SchemaError, Vocabulary

SCHEMA = {
    "type": "object",
    "properties": {
        "mood": {"enum": ["good", "bad"]},
        "score": {"type": "integer", "minimum": 0, "maximum": 10},
        "note": {"type": "string", "maxLength": 20},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
    },
    "required": ["mood", "score"],
    "additionalProperties": False,
}
BYTES = Vocabulary.raw_bytes()
GRAMMAR = Grammar(BYTES, SCHEMA, any_order=True)


def verdict(text, grammar=GRAMMAR):
    matcher = grammar.matcher()
    for index, byte in enumerate(text.encode()):
        if not matcher.accept_bytes(bytes([byte])):
            return index
    return matcher.is_complete()


def test_accepts_valid_in_any_key_order():
    assert verdict('{"mood": "good", "score": 7}') is True
    assert verdict('{"score": 7, "mood": "good"}') is True


def test_schema_order_is_enforced_by_default():
    assert verdict('{"score": 7, "mood": "good"}', Grammar(BYTES, SCHEMA)) == 2


@pytest.mark.parametrize("text, offset", [
    ('{"mood": "great"', 11),
    ('{"mood": "good", "score": 11', 27),
    ('{"mood": "good", "extra"', 18),
])
def test_rejects_at_the_first_impossible_byte(text, offset):
    assert verdict(text) == offset


def test_unfinished_document_is_not_complete():
    assert verdict('{"mood": "good"') is False


def test_mask_matches_acceptance():
    prefix = b'{"mood": "'
    matcher = GRAMMAR.matcher()
    matcher.accept_bytes(prefix)
    allowed = matcher.allowed()
    for byte in range(256):
        trial = GRAMMAR.matcher()
        trial.accept_bytes(prefix)
        assert trial.accept_bytes(bytes([byte])) == allowed[byte]


def test_unsupported_schema_raises():
    with pytest.raises(SchemaError):
        Grammar(BYTES, {"type": "nonsense"})


def test_byte_level_tokenizer_round_trip():
    vocab = {'{"': 0, "Ġ": 1, "Ċ": 2, "a": 3, "<eos>": 4}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<eos>"])
    vocabulary = Vocabulary.from_tokenizer(tokenizer, 6, [4])
    assert vocabulary.tokens == [b'{"', b" ", b"\n", b"a", b"<eos>", b""]


def test_unknown_tokenizer_is_refused():
    with pytest.raises(EngineError):
        Vocabulary.from_tokenizer(Tokenizer(models.BPE(vocab={"a": 0}, merges=[])), 1, [0])


def test_matchers_work_from_other_threads():
    results = []
    threads = [threading.Thread(target=lambda: results.append(verdict('{"mood": "bad", "score": 1}'))) for _ in range(4)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert results == [True] * 4


documents = st.fixed_dictionaries(
    {"mood": st.sampled_from(["good", "bad"]), "score": st.integers(0, 10)},
    optional={"note": st.text(max_size=20), "tags": st.lists(st.text(), max_size=2)},
)


@settings(max_examples=400, deadline=None)
@given(documents, st.booleans(), st.sampled_from([None, 2]))
def test_never_rejects_valid_documents(document, ascii_only, indent):
    jsonschema.validate(document, SCHEMA)
    assert verdict(json.dumps(document, ensure_ascii=ascii_only, indent=indent)) is True


wild = st.fixed_dictionaries({
    "mood": st.sampled_from(["good", "bad", "Good", ""]),
    "score": st.one_of(st.integers(-3, 14), st.floats(0, 10).map(lambda x: round(x, 1) + 0.05), st.none()),
}, optional={"note": st.text(max_size=24), "tags": st.lists(st.text(max_size=2), max_size=3)})


@settings(max_examples=400, deadline=None)
@given(wild)
def test_agrees_with_jsonschema(document):
    valid = jsonschema.Draft202012Validator(SCHEMA).is_valid(document)
    assert (verdict(json.dumps(document)) is True) == valid


OPEN_SCHEMA = {key: value for key, value in SCHEMA.items() if key != "additionalProperties"}
OPEN_GRAMMAR = Grammar(BYTES, OPEN_SCHEMA, any_order=True, strict=False)
extras = st.dictionaries(st.text(max_size=6), st.none() | st.integers() | st.text(max_size=5) | st.lists(st.integers(), max_size=2), max_size=3)


@settings(max_examples=400, deadline=None)
@given(wild, extras, st.randoms())
def test_open_schemas_allow_extra_keys(document, extra, random):
    items = list({**extra, **document}.items())
    random.shuffle(items)
    valid = jsonschema.Draft202012Validator(OPEN_SCHEMA).is_valid(dict(items))
    assert (verdict(json.dumps(dict(items)), OPEN_GRAMMAR) is True) == valid


WALKED = [
    Grammar(Vocabulary.raw_bytes(STRICT_ESCAPES), schema)
    for schema in (
        SCHEMA,
        {"type": "object", "properties": {"a": {"enum": ["x", "é", 'q"', 3, None]}, "b": {"type": "number", "minimum": -1.5, "maximum": 20}},
         "required": ["a", "b"], "additionalProperties": False},
        {"type": "object", "properties": {"code": {"type": "string", "pattern": "^[A-Z]{2}[0-9]+$"}, "on": {"type": ["boolean", "null"]}},
         "required": ["code"], "additionalProperties": False},
    )
]


@settings(max_examples=300, deadline=None)
@given(st.sampled_from(WALKED), st.integers(0, 2**32 - 1))
def test_every_path_the_mask_allows_ends_in_a_valid_document(grammar, seed):
    random = np.random.default_rng(seed)
    matcher, written = grammar.matcher(), b""
    while True:
        choices = np.flatnonzero(matcher.allowed())
        assert len(choices), f"dead end after {written!r}"
        closing = [c for c in choices if c == 256 or c in b'"}],']
        pick = int(random.choice(closing if closing and random.random() < 0.3 else choices))
        if len(written) > 2000:
            return
        assert matcher.accept_token(pick)
        if pick == 256:
            break
        written += bytes([pick])
    jsonschema.validate(json.loads(written), grammar.schema)
