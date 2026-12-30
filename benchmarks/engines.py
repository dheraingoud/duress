"""Mask and compile speed on one tokenizer: Blood grammar vs XGrammar vs llguidance."""
import json
import sys
import time

import jsonschema
import llguidance
import llguidance.hf
import llguidance.numpy
import numpy as np
import xgrammar
from transformers import AutoConfig, AutoTokenizer

from duress import Grammar, Vocabulary

SCHEMA = json.load(open("examples/support_ticket.schema.json", encoding="utf-8"))
SCHEMA["properties"]["note"] = {"type": "string"}
SCHEMA["properties"]["tags"] = {"type": "array", "items": {"type": "string"}}
SCHEMA["required"] += ["note", "tags"]
DOCUMENTS = [
    {"category": "billing", "urgency": 3, "language": "en", "note": 'He said "no" twice.\nThen left.', "tags": ["a", "refund due"]},
    {"category": "login", "urgency": 5, "language": "es", "note": "No puedo entrar en mi cuenta 😀 très 日本", "tags": []},
]
ROUNDS = 20


def timed(function, *arguments):
    start = time.perf_counter()
    result = function(*arguments)
    return result, (time.perf_counter() - start) * 1e6


def report(name, setup, cold, first, repeat, valid):
    print(f"{name:12} setup {setup / 1e3:7.0f} ms  compile {cold / 1e3:7.2f} ms  "
          f"mask first pass: median {np.median(first):6.1f} max {np.max(first):7.0f} us  "
          f"repeat: median {np.median(repeat):6.1f} p99 {np.percentile(repeat, 99):6.0f} us  valid {valid}/{len(DOCUMENTS)}")


def run(name, setup, cold, start, mask, accept, paths):
    passes, valid = [], 0
    for round_index in range(ROUNDS):
        times = []
        for ids in paths:
            state, accepted = start(), True
            for token in ids:
                times.append(timed(mask, state)[1])
                accepted = accepted and accept(state, token)
            valid += accepted if round_index == 0 else 0
        passes.append(times)
    report(name, setup, cold, passes[0], np.concatenate(passes[1:]), valid)


def main():
    name = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained(name)
    config = AutoConfig.from_pretrained(name)
    size = getattr(config, "text_config", config).vocab_size
    stop = tokenizer.eos_token_id
    for document in DOCUMENTS:
        jsonschema.validate(document, SCHEMA)
    paths = [[*tokenizer.encode(json.dumps(d, ensure_ascii=False), add_special_tokens=False), stop] for d in DOCUMENTS]
    text = json.dumps(SCHEMA)

    vocabulary, setup = timed(Vocabulary.from_tokenizer, tokenizer.backend_tokenizer, size, [stop])
    grammar, cold = timed(Grammar, vocabulary, SCHEMA)
    blood_words = np.zeros(vocabulary.mask_words, np.uint32)
    run("Blood", setup, cold, grammar.matcher, lambda m: m.fill_bitmask(blood_words), lambda m, t: m.accept_token(t), paths)

    compiler, setup = timed(lambda: xgrammar.GrammarCompiler(
        xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=size, stop_token_ids=[stop])))
    compiled, cold = timed(lambda: compiler.compile_json_schema(text, any_whitespace=True, strict_mode=True))
    bitmask = xgrammar.allocate_token_bitmask(1, size)
    run("XGrammar", setup, cold, lambda: xgrammar.GrammarMatcher(compiled),
        lambda m: m.fill_next_token_bitmask(bitmask), lambda m, t: m.accept_token(t), paths)

    guide, setup = timed(lambda: llguidance.hf.from_tokenizer(tokenizer, n_vocab=size))
    rules, cold = timed(lambda: llguidance.LLMatcher.grammar_from_json_schema(text))
    words = llguidance.numpy.allocate_token_bitmask(1, size)
    run("llguidance", setup, cold, lambda: llguidance.LLMatcher(guide, rules),
        lambda m: llguidance.numpy.fill_next_token_bitmask(m, words), lambda m, t: m.consume_token(t), paths)


main()
