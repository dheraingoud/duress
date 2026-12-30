"""Python bindings for the Blood grammar engine: vocabularies, compiled schemas and matchers."""
import ctypes as C
import json
import sys
import threading
from pathlib import Path

import numpy as np

STRICT_ESCAPES, RFC8259 = 1, 2
ANY_WHITESPACE, STRICT, ANY_ORDER = 1, 2, 8
INHERIT_DIALECT = -1
ERRORS = {
    -1: "invalid handle",
    -2: "vocabulary mismatch",
    -3: "invalid arguments",
    -4: "invalid schema",
    -5: "engine limit exceeded",
    -6: "unsupported schema feature",
    -9: "internal error",
}


class EngineError(RuntimeError):
    pass


class SchemaError(ValueError):
    pass


def _load():
    if sys.platform != "win32":
        raise EngineError("this release ships a Windows x86-64 engine only")
    lib = C.CDLL(str(Path(__file__).parent / "_native" / "blood_grammar.dll"))
    u64, u32, i32, size, ptr = C.c_uint64, C.c_uint32, C.c_int32, C.c_size_t, C.c_void_p
    signatures = {
        "blood_thread_enter": (i32, []),
        "blood_cdylib_last_trap": (i32, []),
        "bg_vocab_new_ex": (u64, [ptr, size, C.c_char_p, size, ptr, size, ptr, size, u32, u32, u32]),
        "bg_vocab_mask_words": (u32, [u64]),
        "bg_vocab_free": (None, [u64]),
        "bg_compile_json_schema_ex": (u64, [u64, C.c_char_p, size, u32, i32, ptr, size]),
        "bg_grammar_free": (None, [u64]),
        "bg_matcher_new": (u64, [u64]),
        "bg_matcher_free": (None, [u64]),
        "bg_matcher_accept_token": (i32, [u64, i32]),
        "bg_matcher_accept_bytes": (i32, [u64, C.c_char_p, size]),
        "bg_matcher_fill_bitmask": (i32, [u64, ptr, size]),
        "bg_matcher_is_complete": (i32, [u64]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib


_lib = _load()
_thread = threading.local()


def _native():
    if not getattr(_thread, "entered", False):
        _lib.blood_thread_enter()
        _thread.entered = True
    return _lib


def _checked(status: int) -> int:
    if status < 0:
        raise EngineError(ERRORS.get(status, f"engine error {status}"))
    return status


def _byte_level_alphabet() -> dict[str, int]:
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    return {chr(b): b for b in printable} | {chr(256 + i): b for i, b in enumerate(others)}


class Vocabulary:
    def __init__(self, tokens: list[bytes], stop_ids: list[int], special_ids: list[int] = (),
                 dialect: int = STRICT_ESCAPES):
        self.tokens = tokens
        self.stop_ids = list(stop_ids)
        offsets = np.zeros(len(tokens) + 1, np.uint32)
        offsets[1:] = np.cumsum([len(token) for token in tokens])
        data = b"".join(tokens)
        stops = np.array(self.stop_ids, np.uint32)
        specials = np.array(sorted(special_ids), np.uint32)
        lib = _native()
        self.handle = lib.bg_vocab_new_ex(
            offsets.ctypes.data, len(offsets), data, len(data),
            stops.ctypes.data, len(stops),
            specials.ctypes.data if len(specials) else None, len(specials),
            len(tokens), 0, dialect,
        )
        if not self.handle:
            raise EngineError("could not build the vocabulary")
        self.mask_words = lib.bg_vocab_mask_words(self.handle)

    @classmethod
    def raw_bytes(cls, dialect: int = RFC8259) -> "Vocabulary":
        return cls([bytes([b]) for b in range(256)] + [b"<eos>"], [256], dialect=dialect)

    @classmethod
    def from_tokenizer(cls, tokenizer, size: int, stop_ids: list[int]) -> "Vocabulary":
        added = tokenizer.get_added_tokens_decoder()
        decoder = json.dumps(json.loads(tokenizer.to_str()).get("decoder"))
        alphabet = _byte_level_alphabet()
        if "ByteLevel" in decoder:
            decode = lambda text: bytes(alphabet[char] for char in text)
        elif "ByteFallback" in decoder:
            decode = _decode_sentencepiece
        else:
            raise EngineError("unsupported tokenizer: expected a byte-level or byte-fallback decoder")
        tokens = [b""] * size
        for text, index in tokenizer.get_vocab(with_added_tokens=True).items():
            if index < size:
                tokens[index] = text.encode() if index in added else decode(text)
        return cls(tokens, stop_ids, [index for index in added if index < size])

    def __del__(self):
        if getattr(self, "handle", 0):
            _native().bg_vocab_free(self.handle)


def _decode_sentencepiece(text: str) -> bytes:
    if len(text) == 6 and text.startswith("<0x") and text.endswith(">"):
        return bytes([int(text[3:5], 16)])
    return text.replace("\u2581", " ").encode()


class Grammar:
    def __init__(self, vocabulary: Vocabulary, schema: dict, any_order: bool = False, strict: bool = True):
        self.vocabulary = vocabulary
        self.schema = schema
        encoded = json.dumps(schema).encode()
        error = np.zeros(1, np.int32)
        flags = ANY_WHITESPACE | (STRICT if strict else 0) | (ANY_ORDER if any_order else 0)
        self.handle = _native().bg_compile_json_schema_ex(
            vocabulary.handle, encoded, len(encoded), flags, INHERIT_DIALECT, error.ctypes.data, 1
        )
        if not self.handle:
            raise SchemaError(ERRORS.get(int(error[0]), f"engine error {int(error[0])}"))

    def matcher(self) -> "Matcher":
        return Matcher(self)

    def __del__(self):
        if getattr(self, "handle", 0):
            _native().bg_grammar_free(self.handle)


class Matcher:
    def __init__(self, grammar: Grammar):
        self.grammar = grammar
        self.handle = _native().bg_matcher_new(grammar.handle)
        if not self.handle:
            raise EngineError("could not create a matcher")

    def accept_token(self, token_id: int) -> bool:
        return self._accepted(_native().bg_matcher_accept_token(self.handle, token_id))

    def accept_bytes(self, data: bytes) -> bool:
        return self._accepted(_native().bg_matcher_accept_bytes(self.handle, data, len(data)))

    def _accepted(self, status: int) -> bool:
        if status == 0 and _native().blood_cdylib_last_trap():
            raise EngineError("engine trapped")
        return _checked(status) == 1

    def fill_bitmask(self, words: np.ndarray) -> None:
        _checked(_native().bg_matcher_fill_bitmask(self.handle, words.ctypes.data, len(words)))

    def allowed(self) -> np.ndarray:
        vocabulary = self.grammar.vocabulary
        words = np.zeros(vocabulary.mask_words, np.uint32)
        self.fill_bitmask(words)
        return np.unpackbits(words.view(np.uint8), bitorder="little")[: len(vocabulary.tokens)].astype(bool)

    def is_complete(self) -> bool:
        return _checked(_native().bg_matcher_is_complete(self.handle)) == 1

    def __del__(self):
        if getattr(self, "handle", 0):
            _native().bg_matcher_free(self.handle)
