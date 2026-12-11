"""Quick test of an LLM for Phase 2 of the agent (machine room), in French and English.

Two tests, both with JSON output constrained to a schema (Ollama's `format` parameter):
  1. Trait extraction: from the operator's sentence to the symptoms (color, state and speed
     of the light, gauge, zone). Compared with the expected traits.
  2. Decision and question: given the candidates filtered by the code, the LLM must choose
     (one candidate) or ask about a trait that really tells the candidates apart,
     speaking the operator's language.

The instructions to the LLM are in English; the trait values are English codes, the same
for every language; the text said to the operator is in the session language.

Usage:
    venv/bin/python scripts/llm_benchmark.py --model qwen3.5:9b              # French and English
    venv/bin/python scripts/llm_benchmark.py --model qwen3.5:9b --language fr
Full results go to logs/llm_benchmark/.
"""

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import ollama
from pydantic import BaseModel, ValidationError

# ---------------------------------------------------------------------------
# Scenario: machine structure and manual (reduced version of the machine room)
# ---------------------------------------------------------------------------

COLORS = ("red", "orange", "yellow", "green", "blue", "white")
STATES = ("fixed", "blinking")
SPEEDS = ("slow", "fast")
GAUGES = ("left", "center", "right")
ZONES = ("green", "yellow", "red")
FIELDS = ("light_color", "light_state", "blink_speed", "gauge", "zone")

LANGUAGES = {"fr": "French", "en": "English"}

STRUCTURE = """Machine structure (you know it, but you cannot see its current state):
- Left panel: 6 warning lights in a row, from left to right: red, orange, yellow, green, blue, white.
  Each light can be off, steadily on (fixed), blinking slowly or blinking fast.
- Right panel: 3 pressure gauges (left, center, right). The arc of each gauge is divided
  into three zones: green (low values, normal), yellow (intermediate values), red (high values, danger)."""


def fault(id_, color, speed, gauge, zone):
    return {"id": id_, "light_color": color, "light_state": "blinking", "blink_speed": speed,
            "gauge": gauge, "zone": zone}

MANUAL = [
    fault("G1", "red", "fast", "left", "red"),
    fault("G2", "red", "slow", "left", "red"),
    fault("G3", "orange", "slow", "left", "yellow"),
    fault("G4", "orange", "fast", "left", "yellow"),
    fault("G5", "orange", "slow", "right", "yellow"),
    fault("G6", "green", "slow", "right", "yellow"),
    fault("G7", "orange", "slow", "center", "yellow"),
    fault("G8", "blue", "fast", "center", "yellow"),
    fault("G9", "blue", "fast", "right", "yellow"),
    fault("G10", "green", "slow", "right", "red"),
    fault("G11", "yellow", "fast", "center", "red"),
    fault("G12", "white", "slow", "center", "red"),
]


def filter_faults(symptoms: dict) -> list[dict]:
    """Deterministic filter of the manual: fields not described (null) do not filter."""
    active = {field: value for field, value in symptoms.items() if value is not None}
    return [f for f in MANUAL if all(f[field] == value for field, value in active.items())]


def describe(f: dict) -> str:
    return (f"{f['id']}: {f['light_color']} light blinking {f['blink_speed']}, "
            f"{f['gauge']} gauge in the {f['zone']} zone")


# ---------------------------------------------------------------------------
# Output schemas
# ---------------------------------------------------------------------------

class Symptoms(BaseModel):
    light_color: Optional[Literal[COLORS]]
    light_state: Optional[Literal[STATES]]
    blink_speed: Optional[Literal[SPEEDS]]
    gauge: Optional[Literal[GAUGES]]
    zone: Optional[Literal[ZONES]]


class Decision(BaseModel):
    case: Literal["A", "C"]  # A = speak (ask), C = a single candidate, go to Phase 3
    traits_asked: list[Literal[FIELDS]]
    chosen_fault: Optional[str]
    text: str


# ---------------------------------------------------------------------------
# Test sentences: same content in both languages, same expected traits
# ---------------------------------------------------------------------------

def t(color=None, state=None, speed=None, gauge=None, zone=None):
    return {"light_color": color, "light_state": state, "blink_speed": speed,
            "gauge": gauge, "zone": zone}

EXPECTED = [
    t("orange", "blinking", None, None, "yellow"),
    t("red", "blinking", "fast"),
    t(gauge="left", zone="red"),
    t("blue", "blinking", "slow"),
    t(gauge="center", zone="yellow"),
    t("yellow", "fixed"),
    t("green", "blinking", "slow", "right", "red"),
    t(gauge="center", zone="green"),
    t("orange", "blinking", "fast", "left", "yellow"),
    t("white", "blinking"),
    t(gauge="left", zone="red"),
    t("orange", "blinking", "slow"),
    t(),
    t("blue", "blinking", "fast", "center", "yellow"),
    t("green", "blinking", None, "left", "red"),
    t(zone="yellow"),
    t(gauge="center", zone="yellow"),
    t("red", "fixed"),
    t("orange", "blinking", "slow"),
    t("yellow", "blinking", "fast", "right", "yellow"),
]

SENTENCES = {
    "fr": [
        "Il y a un voyant orange qui clignote et un manomètre est à moitié.",
        "Le voyant rouge clignote super vite.",
        "Le manomètre de gauche est dans le rouge.",
        "Je vois la lumière bleue qui clignote tout doucement.",
        "Le manomètre du milieu est dans la partie jaune.",
        "Le voyant jaune est allumé fixe, il ne clignote pas.",
        "Il y a le vert qui s'allume et s'éteint lentement et le manomètre à droite est presque au maximum.",
        "L'aiguille du manomètre central est revenue dans le vert.",
        "Alors... il y a un voyant, orange je crois, qui clignote vite, et le manomètre de gauche est à peu près à la moitié.",
        "Le blanc clignote.",
        "Le premier manomètre en partant de la gauche est dans la zone de danger.",
        "Une lumière orangée clignote assez lentement.",
        "Je ne sais pas, j'entends juste une alarme qui sonne.",
        "Le voyant bleu clignote très rapidement et le manomètre central est dans la zone jaune.",
        "Le manomètre de gauche est dans le rouge et la petite lumière verte clignote.",
        "Il y a un manomètre à moitié.",
        "Celui du milieu a un peu monté, maintenant il est dans le jaune.",
        "Voyant rouge fixe.",
        "Le voyant orange clignote lentement, genre une fois par seconde.",
        "Le jaune clignote, vite vite, et le manomètre de droite est à moitié.",
    ],
    "en": [
        "There's an orange light blinking and one gauge is halfway.",
        "The red light is blinking really fast.",
        "The left gauge has gone into the red.",
        "I see the blue light blinking very slowly.",
        "The gauge in the middle is in the yellow part.",
        "The yellow light is steady on, it's not blinking.",
        "The green one is going on and off slowly and the gauge on the right is almost maxed out.",
        "The needle of the center gauge is back in the green.",
        "So... there's a light, orange I think, blinking fast, and the left gauge is more or less halfway.",
        "The white one is blinking.",
        "The first gauge from the left is in the danger zone.",
        "An orangey light is blinking fairly slowly.",
        "I don't know, I just hear an alarm going off.",
        "The blue light is flashing very quickly and the center gauge is in the yellow zone.",
        "The left gauge is in the red and the little green light is flashing.",
        "There's a gauge at halfway.",
        "The middle one went up a bit, now it's in the yellow.",
        "Red light, steady.",
        "The orange light is blinking slowly, like once per second.",
        "The yellow one is blinking, really fast, and the right gauge is halfway.",
    ],
}

assert all(len(s) == len(EXPECTED) for s in SENTENCES.values())

# ---------------------------------------------------------------------------
# Prompts (instructions in English, text for the operator in their language)
# ---------------------------------------------------------------------------

EXTRACTION_PROMPT = f"""You are a remote technician helping an operator in a machine room with a failure.
{STRUCTURE}

Task: from the operator's sentence, extract the symptoms they describe, using only the allowed values.
The operator speaks {{language}}.
- light_color: the color of the described light.
- light_state: "fixed" if steadily on, "blinking" if it blinks or flashes.
- blink_speed: "slow" or "fast" only if the operator says how fast it blinks; otherwise null.
- gauge: "left", "center" or "right".
- zone: the zone of the gauge where the needle is.
If a field is not mentioned and cannot be inferred, set it to null. Do not invent anything.
Answer only with the JSON."""

DECISION_PROMPT = f"""You are a remote technician helping an operator in a machine room with a failure.
You talk by voice: short sentences (at most 2), no pleasantries.
The operator speaks {{language}}: write `text` in {{language}}.
{STRUCTURE}

You receive the operator's sentence, the extracted symptoms and the manual faults compatible with them.
- If exactly one fault is compatible: case "C", chosen_fault = its id, traits_asked = [].
  In this case text is empty (the system composes the sentence for the operator).
- If more than one: case "A", chosen_fault = null. In text write the question to ask the operator
  to tell the candidates apart, asking only about the traits in which they differ;
  list those traits in traits_asked.
- If none: case "A", chosen_fault = null. In text ask the operator to check again and describe
  what they see.
In case "A" text must not be empty: it is what the operator will hear.
The operator does not know the fault ids: never mention them in text.
Answer only with the JSON."""


# ---------------------------------------------------------------------------
# Calling the model
# ---------------------------------------------------------------------------

class Caller:
    def __init__(self, model: str, num_ctx: int, think: bool):
        self.client = ollama.Client()
        self.model = model
        self.options = {"temperature": 0, "num_ctx": num_ctx}
        self.think = think

    def call(self, system: str, user: str, schema: type[BaseModel]):
        start = time.perf_counter()
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            format=schema.model_json_schema(),
            options=self.options,
            think=self.think,
        )
        seconds = time.perf_counter() - start
        raw = response.message.content
        try:
            obj = schema.model_validate_json(raw)
            error = None
        except ValidationError as e:
            obj, error = None, str(e)
        metrics = {
            "seconds": round(seconds, 3),
            "input_tokens": response.prompt_eval_count,
            "output_tokens": response.eval_count,
            "tokens_per_second": round(response.eval_count / (response.eval_duration / 1e9), 1)
            if response.eval_duration else None,
        }
        return obj, raw, error, metrics


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def distinguishing(candidates: list[dict]) -> set[str]:
    return {field for field in FIELDS if len({f[field] for f in candidates}) > 1}


def test_extraction(caller: Caller, language: str) -> list[dict]:
    system = EXTRACTION_PROMPT.format(language=LANGUAGES[language])
    results = []
    for sentence, expected in zip(SENTENCES[language], EXPECTED):
        obj, raw, error, m = caller.call(system, sentence, Symptoms)
        got = obj.model_dump() if obj else None
        correct_fields = sum(1 for field in FIELDS if got and got[field] == expected[field])
        ok = correct_fields == len(FIELDS)
        results.append({"sentence": sentence, "expected": expected, "got": got, "raw": raw,
                        "json_error": error, "correct_fields": correct_fields, "ok": ok, **m})
        mark = "✓" if ok else "✗"
        print(f"  {mark} {m['seconds']:5.2f}s  {sentence[:70]}")
        if not ok:
            wrong = {field: (expected[field], got[field]) for field in FIELDS if got and got[field] != expected[field]}
            print(f"        (expected, got): {wrong or raw}")
    return results


def test_decision(caller: Caller, language: str) -> list[dict]:
    system = DECISION_PROMPT.format(language=LANGUAGES[language])
    results = []
    for sentence, symptoms in zip(SENTENCES[language], EXPECTED):
        candidates = filter_faults(symptoms)
        listing = "\n".join(describe(f) for f in candidates) or "(none)"
        user = (f"Operator's sentence: \"{sentence}\"\n"
                f"Extracted symptoms: {json.dumps({k: v for k, v in symptoms.items() if v})}\n"
                f"Compatible faults ({len(candidates)}):\n{listing}")
        obj, raw, error, m = caller.call(system, user, Decision)

        if obj is None:
            ok, reason = False, "invalid JSON"
        elif obj.case == "A" and not obj.text.strip():
            ok, reason = False, "case A with empty text: the agent would say nothing"
        elif len(candidates) == 1:
            ok = obj.case == "C" and obj.chosen_fault == candidates[0]["id"]
            reason = "" if ok else f"it should have chosen {candidates[0]['id']}"
        elif len(candidates) == 0:
            ok = obj.case == "A"
            reason = "" if ok else "no candidate: it should have asked"
        else:
            useful = distinguishing(candidates)
            asked = set(obj.traits_asked)
            ok = obj.case == "A" and bool(asked) and asked <= useful
            reason = "" if ok else f"useful traits {sorted(useful)}, asked {sorted(asked)}, case {obj.case}"

        results.append({"sentence": sentence, "candidates": [f["id"] for f in candidates],
                        "got": obj.model_dump() if obj else None, "raw": raw,
                        "json_error": error, "ok": ok, "reason": reason, **m})
        mark = "✓" if ok else "✗"
        text = obj.text if obj else raw
        print(f"  {mark} {m['seconds']:5.2f}s  [{len(candidates):2d} cand.] {text}")
        if not ok:
            print(f"        {reason}")
    return results


def summary(name: str, results: list[dict]) -> dict:
    seconds = [r["seconds"] for r in results]
    tps = [r["tokens_per_second"] for r in results if r["tokens_per_second"]]
    return {
        "test": name,
        "correct": f"{sum(r['ok'] for r in results)}/{len(results)}",
        "invalid_json": sum(1 for r in results if r["json_error"]),
        "mean_latency_s": round(statistics.mean(seconds), 2),
        "median_latency_s": round(statistics.median(seconds), 2),
        "max_latency_s": round(max(seconds), 2),
        "mean_tokens_per_second": round(statistics.mean(tps), 1) if tps else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model name in Ollama, e.g. qwen3.5:9b")
    parser.add_argument("--language", choices=sorted(LANGUAGES), help="fr or en (default: both)")
    parser.add_argument("--num-ctx", type=int, default=4096, help="context size (default 4096)")
    parser.add_argument("--think", action="store_true", help="enable reasoning (default off)")
    args = parser.parse_args()

    languages = [args.language] if args.language else ["fr", "en"]
    caller = Caller(args.model, args.num_ctx, args.think)

    print(f"Model: {args.model}  (num_ctx={args.num_ctx}, think={args.think})")
    print("Loading the model...")
    _, _, _, m = caller.call(EXTRACTION_PROMPT.format(language="English"), "The red light is blinking.", Symptoms)
    print(f"  first call (with loading): {m['seconds']:.1f}s")

    summaries, details = [], {}
    for language in languages:
        print(f"\n=== {LANGUAGES[language].upper()} ===")
        print("TEST 1: trait extraction")
        r1 = test_extraction(caller, language)
        print("\nTEST 2: decision and disambiguation question")
        r2 = test_decision(caller, language)
        summaries += [{"language": language, **summary("extraction", r1)},
                      {"language": language, **summary("decision", r2)}]
        details[language] = {"extraction": r1, "decision": r2}

    print("\nSUMMARY")
    for s in summaries:
        print(f"  {s['language']}  {s['test']:10s}  correct {s['correct']:>5s}  invalid JSON {s['invalid_json']}  "
              f"mean latency {s['mean_latency_s']}s (max {s['max_latency_s']}s)  "
              f"{s['mean_tokens_per_second']} tokens/s")

    folder = Path(__file__).resolve().parent.parent / "logs" / "llm_benchmark"
    folder.mkdir(parents=True, exist_ok=True)
    file_name = (f"{args.model.replace(':', '_').replace('/', '_')}_{'-'.join(languages)}_"
                 f"{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(folder / file_name, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "num_ctx": args.num_ctx, "think": args.think,
                   "summary": summaries, "details": details}, f, ensure_ascii=False, indent=2)
    print(f"\nFull results: {folder / file_name}")


if __name__ == "__main__":
    main()
