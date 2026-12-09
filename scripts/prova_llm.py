"""Prova veloce di un LLM per la Fase 2 dell'agente (Sala macchine), in francese e inglese.

Due test, entrambi con uscita JSON vincolata a uno schema (parametro `format` di Ollama):
  1. Estrazione dei tratti: dalla frase dell'utente ai sintomi (colore, stato e velocità
     della spia, manometro, zona). Si confronta con i tratti attesi.
  2. Decisione e domanda: dati i candidati filtrati dal codice, l'LLM deve scegliere
     (un candidato) oppure chiedere un tratto che distingue davvero i candidati,
     parlando nella lingua del partecipante.

Le istruzioni all'LLM sono in inglese; i valori dei tratti sono codici inglesi uguali
per tutte le lingue; il testo detto all'utente è nella lingua della sessione.

Uso:
    venv/bin/python scripts/prova_llm.py --modello qwen3.5:9b            # francese e inglese
    venv/bin/python scripts/prova_llm.py --modello qwen3.5:9b --lingua fr
I risultati completi vanno in logs/prova_llm/.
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
# Scenario: struttura della macchina e manuale (versione ridotta della Sala macchine)
# ---------------------------------------------------------------------------

COLORI = ("red", "orange", "yellow", "green", "blue", "white")
STATI = ("fixed", "blinking")
VELOCITA = ("slow", "fast")
MANOMETRI = ("left", "center", "right")
ZONE = ("green", "yellow", "red")
CAMPI = ("light_color", "light_state", "blink_speed", "gauge", "zone")

LINGUE = {"fr": "French", "en": "English"}

STRUTTURA = """Machine structure (you know it, but you cannot see its current state):
- Left panel: 6 warning lights in a row, from left to right: red, orange, yellow, green, blue, white.
  Each light can be off, steadily on (fixed), blinking slowly or blinking fast.
- Right panel: 3 pressure gauges (left, center, right). The arc of each gauge is divided
  into three zones: green (low values, normal), yellow (intermediate values), red (high values, danger)."""


def guasto(id_, colore, velocita, manometro, zona):
    return {"id": id_, "light_color": colore, "light_state": "blinking", "blink_speed": velocita,
            "gauge": manometro, "zone": zona}

MANUALE = [
    guasto("G1", "red", "fast", "left", "red"),
    guasto("G2", "red", "slow", "left", "red"),
    guasto("G3", "orange", "slow", "left", "yellow"),
    guasto("G4", "orange", "fast", "left", "yellow"),
    guasto("G5", "orange", "slow", "right", "yellow"),
    guasto("G6", "green", "slow", "right", "yellow"),
    guasto("G7", "orange", "slow", "center", "yellow"),
    guasto("G8", "blue", "fast", "center", "yellow"),
    guasto("G9", "blue", "fast", "right", "yellow"),
    guasto("G10", "green", "slow", "right", "red"),
    guasto("G11", "yellow", "fast", "center", "red"),
    guasto("G12", "white", "slow", "center", "red"),
]


def filtra_guasti(sintomi: dict) -> list[dict]:
    """Filtro deterministico del manuale: i campi non detti (null) non filtrano."""
    attivi = {c: v for c, v in sintomi.items() if v is not None}
    return [g for g in MANUALE if all(g[c] == v for c, v in attivi.items())]


def descrivi(g: dict) -> str:
    return (f"{g['id']}: {g['light_color']} light blinking {g['blink_speed']}, "
            f"{g['gauge']} gauge in the {g['zone']} zone")


# ---------------------------------------------------------------------------
# Schemi di uscita
# ---------------------------------------------------------------------------

class Sintomi(BaseModel):
    light_color: Optional[Literal[COLORI]]
    light_state: Optional[Literal[STATI]]
    blink_speed: Optional[Literal[VELOCITA]]
    gauge: Optional[Literal[MANOMETRI]]
    zone: Optional[Literal[ZONE]]


class Decisione(BaseModel):
    caso: Literal["A", "C"]  # A = parla (chiede), C = un solo candidato, si passa alla Fase 3
    tratti_chiesti: list[Literal[CAMPI]]
    guasto_scelto: Optional[str]
    testo: str


# ---------------------------------------------------------------------------
# Frasi di prova: stesso contenuto nelle due lingue, stessi tratti attesi
# ---------------------------------------------------------------------------

def t(colore=None, stato=None, velocita=None, manometro=None, zona=None):
    return {"light_color": colore, "light_state": stato, "blink_speed": velocita,
            "gauge": manometro, "zone": zona}

ATTESI = [
    t("orange", "blinking", None, None, "yellow"),
    t("red", "blinking", "fast"),
    t(manometro="left", zona="red"),
    t("blue", "blinking", "slow"),
    t(manometro="center", zona="yellow"),
    t("yellow", "fixed"),
    t("green", "blinking", "slow", "right", "red"),
    t(manometro="center", zona="green"),
    t("orange", "blinking", "fast", "left", "yellow"),
    t("white", "blinking"),
    t(manometro="left", zona="red"),
    t("orange", "blinking", "slow"),
    t(),
    t("blue", "blinking", "fast", "center", "yellow"),
    t("green", "blinking", None, "left", "red"),
    t(zona="yellow"),
    t(manometro="center", zona="yellow"),
    t("red", "fixed"),
    t("orange", "blinking", "slow"),
    t("yellow", "blinking", "fast", "right", "yellow"),
]

FRASI = {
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

assert all(len(f) == len(ATTESI) for f in FRASI.values())

# ---------------------------------------------------------------------------
# Prompt (istruzioni in inglese, testo per l'utente nella sua lingua)
# ---------------------------------------------------------------------------

PROMPT_ESTRAZIONE = f"""You are a remote technician helping an operator in a machine room with a failure.
{STRUTTURA}

Task: from the operator's sentence, extract the symptoms they describe, using only the allowed values.
The operator speaks {{lingua}}.
- light_color: the color of the described light.
- light_state: "fixed" if steadily on, "blinking" if it blinks or flashes.
- blink_speed: "slow" or "fast" only if the operator says how fast it blinks; otherwise null.
- gauge: "left", "center" or "right".
- zone: the zone of the gauge where the needle is.
If a field is not mentioned and cannot be inferred, set it to null. Do not invent anything.
Answer only with the JSON."""

PROMPT_DECISIONE = f"""You are a remote technician helping an operator in a machine room with a failure.
You talk by voice: short sentences (at most 2), no pleasantries.
The operator speaks {{lingua}}: write `testo` in {{lingua}}.
{STRUTTURA}

You receive the operator's sentence, the extracted symptoms and the manual faults compatible with them.
- If exactly one fault is compatible: caso "C", guasto_scelto = its id, tratti_chiesti = [].
  In this case testo is empty (the system composes the sentence for the operator).
- If more than one: caso "A", guasto_scelto = null. In testo write the question to ask the operator
  to tell the candidates apart, asking only about the traits in which they differ;
  list those traits in tratti_chiesti.
- If none: caso "A", guasto_scelto = null. In testo ask the operator to check again and describe
  what they see.
In caso "A" testo must not be empty: it is what the operator will hear.
The operator does not know the fault ids: never mention them in testo.
Answer only with the JSON."""


# ---------------------------------------------------------------------------
# Chiamata al modello
# ---------------------------------------------------------------------------

class Chiamante:
    def __init__(self, modello: str, num_ctx: int, think: bool):
        self.client = ollama.Client()
        self.modello = modello
        self.opzioni = {"temperature": 0, "num_ctx": num_ctx}
        self.think = think

    def chiama(self, system: str, utente: str, schema: type[BaseModel]):
        inizio = time.perf_counter()
        risposta = self.client.chat(
            model=self.modello,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": utente}],
            format=schema.model_json_schema(),
            options=self.opzioni,
            think=self.think,
        )
        secondi = time.perf_counter() - inizio
        testo = risposta.message.content
        try:
            oggetto = schema.model_validate_json(testo)
            errore = None
        except ValidationError as e:
            oggetto, errore = None, str(e)
        metriche = {
            "secondi": round(secondi, 3),
            "token_prompt": risposta.prompt_eval_count,
            "token_uscita": risposta.eval_count,
            "token_al_secondo": round(risposta.eval_count / (risposta.eval_duration / 1e9), 1)
            if risposta.eval_duration else None,
        }
        return oggetto, testo, errore, metriche


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def distinguenti(candidati: list[dict]) -> set[str]:
    return {c for c in CAMPI if len({g[c] for g in candidati}) > 1}


def test_estrazione(ch: Chiamante, lingua: str) -> list[dict]:
    system = PROMPT_ESTRAZIONE.format(lingua=LINGUE[lingua])
    risultati = []
    for frase, atteso in zip(FRASI[lingua], ATTESI):
        oggetto, grezzo, errore, m = ch.chiama(system, frase, Sintomi)
        ottenuto = oggetto.model_dump() if oggetto else None
        campi_ok = sum(1 for c in CAMPI if ottenuto and ottenuto[c] == atteso[c])
        ok = campi_ok == len(CAMPI)
        risultati.append({"frase": frase, "atteso": atteso, "ottenuto": ottenuto, "grezzo": grezzo,
                          "errore_json": errore, "campi_corretti": campi_ok, "ok": ok, **m})
        segno = "✓" if ok else "✗"
        print(f"  {segno} {m['secondi']:5.2f}s  {frase[:70]}")
        if not ok:
            sbagliati = {c: (atteso[c], ottenuto[c]) for c in CAMPI if ottenuto and ottenuto[c] != atteso[c]}
            print(f"        (atteso, ottenuto): {sbagliati or grezzo}")
    return risultati


def test_decisione(ch: Chiamante, lingua: str) -> list[dict]:
    system = PROMPT_DECISIONE.format(lingua=LINGUE[lingua])
    risultati = []
    for frase, sintomi in zip(FRASI[lingua], ATTESI):
        candidati = filtra_guasti(sintomi)
        elenco = "\n".join(descrivi(g) for g in candidati) or "(none)"
        utente = (f"Operator's sentence: \"{frase}\"\n"
                  f"Extracted symptoms: {json.dumps({k: v for k, v in sintomi.items() if v})}\n"
                  f"Compatible faults ({len(candidati)}):\n{elenco}")
        oggetto, grezzo, errore, m = ch.chiama(system, utente, Decisione)

        if oggetto is None:
            ok, motivo = False, "JSON non valido"
        elif oggetto.caso == "A" and not oggetto.testo.strip():
            ok, motivo = False, "caso A con testo vuoto: l'agente non direbbe niente"
        elif len(candidati) == 1:
            ok = oggetto.caso == "C" and oggetto.guasto_scelto == candidati[0]["id"]
            motivo = "" if ok else f"doveva scegliere {candidati[0]['id']}"
        elif len(candidati) == 0:
            ok = oggetto.caso == "A"
            motivo = "" if ok else "nessun candidato: doveva chiedere"
        else:
            utili = distinguenti(candidati)
            chiesti = set(oggetto.tratti_chiesti)
            ok = oggetto.caso == "A" and bool(chiesti) and chiesti <= utili
            motivo = "" if ok else f"tratti utili {sorted(utili)}, chiesti {sorted(chiesti)}, caso {oggetto.caso}"

        risultati.append({"frase": frase, "candidati": [g["id"] for g in candidati],
                          "ottenuto": oggetto.model_dump() if oggetto else None, "grezzo": grezzo,
                          "errore_json": errore, "ok": ok, "motivo": motivo, **m})
        segno = "✓" if ok else "✗"
        testo = oggetto.testo if oggetto else grezzo
        print(f"  {segno} {m['secondi']:5.2f}s  [{len(candidati):2d} cand.] {testo}")
        if not ok:
            print(f"        {motivo}")
    return risultati


def riassunto(nome: str, risultati: list[dict]) -> dict:
    secondi = [r["secondi"] for r in risultati]
    tps = [r["token_al_secondo"] for r in risultati if r["token_al_secondo"]]
    return {
        "test": nome,
        "corretti": f"{sum(r['ok'] for r in risultati)}/{len(risultati)}",
        "json_non_validi": sum(1 for r in risultati if r["errore_json"]),
        "latenza_media_s": round(statistics.mean(secondi), 2),
        "latenza_mediana_s": round(statistics.median(secondi), 2),
        "latenza_max_s": round(max(secondi), 2),
        "token_al_secondo_medi": round(statistics.mean(tps), 1) if tps else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modello", required=True, help="nome del modello in Ollama, es. qwen3.5:9b")
    parser.add_argument("--lingua", choices=sorted(LINGUE), help="fr o en (default: entrambe)")
    parser.add_argument("--num-ctx", type=int, default=4096, help="contesto (default 4096)")
    parser.add_argument("--think", action="store_true", help="attiva il ragionamento (default spento)")
    args = parser.parse_args()

    lingue = [args.lingua] if args.lingua else ["fr", "en"]
    ch = Chiamante(args.modello, args.num_ctx, args.think)

    print(f"Modello: {args.modello}  (num_ctx={args.num_ctx}, think={args.think})")
    print("Caricamento del modello...")
    _, _, _, m = ch.chiama(PROMPT_ESTRAZIONE.format(lingua="English"), "The red light is blinking.", Sintomi)
    print(f"  prima chiamata (con caricamento): {m['secondi']:.1f}s")

    sintesi, dettagli = [], {}
    for lingua in lingue:
        print(f"\n=== {LINGUE[lingua].upper()} ===")
        print("TEST 1: estrazione dei tratti")
        r1 = test_estrazione(ch, lingua)
        print("\nTEST 2: decisione e domanda di disambiguazione")
        r2 = test_decisione(ch, lingua)
        sintesi += [{"lingua": lingua, **riassunto("estrazione", r1)},
                    {"lingua": lingua, **riassunto("decisione", r2)}]
        dettagli[lingua] = {"estrazione": r1, "decisione": r2}

    print("\nRIASSUNTO")
    for s in sintesi:
        print(f"  {s['lingua']}  {s['test']:10s}  corretti {s['corretti']:>5s}  JSON non validi {s['json_non_validi']}  "
              f"latenza media {s['latenza_media_s']}s (max {s['latenza_max_s']}s)  "
              f"{s['token_al_secondo_medi']} token/s")

    cartella = Path(__file__).resolve().parent.parent / "logs" / "prova_llm"
    cartella.mkdir(parents=True, exist_ok=True)
    nome_file = (f"{args.modello.replace(':', '_').replace('/', '_')}_{'-'.join(lingue)}_"
                 f"{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(cartella / nome_file, "w", encoding="utf-8") as f:
        json.dump({"modello": args.modello, "num_ctx": args.num_ctx, "think": args.think,
                   "riassunto": sintesi, "dettagli": dettagli}, f, ensure_ascii=False, indent=2)
    print(f"\nRisultati completi: {cartella / nome_file}")


if __name__ == "__main__":
    main()
