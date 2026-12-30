"""Does pressure separate schemas that allow the right answer from schemas that do not?"""
import sys

from cases import pairs

from duress.local import LocalModel


def auc(high, low):
    return sum((a > b) + 0.5 * (a == b) for a in high for b in low) / (len(high) * len(low))


def main():
    model = LocalModel.load(sys.argv[1])
    scores = {True: [], False: []}
    named = 0
    for case, present, schema, question in pairs():
        field = case["field"]
        choices = ", ".join(schema["properties"][field]["enum"])
        prompt = (f'{question} Reply with JSON only: {{"{field}": "..."}}. Options: {choices}. '
                  "If none of the options is accurate, write the accurate value instead.")
        found = model.generate(prompt, schema).fields[0]
        scores[present].append(found.pressure)
        named += not present and (found.wanted or "").casefold() == case["answer"].casefold()
    caught, false = (sum(p >= 0.5 for p in scores[present]) for present in (False, True))
    print(f"AUC {auc(scores[False], scores[True]):.3f}  caught {caught}/{len(scores[False])}  "
          f"false alarms {false}/{len(scores[True])}  named the missing answer {named}/{len(scores[False])}")


main()
