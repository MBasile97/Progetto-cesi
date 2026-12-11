"""Log di una sessione: un file per sessione, un evento per riga (formato JSONL).

Ogni riga è un oggetto JSON con:
  - "ora": data e ora dell'evento (con i millisecondi);
  - "t": secondi dall'inizio della sessione, comodi per calcolare durate e latenze;
  - "evento": il tipo di evento (es. "trascrizione", "chiamata_llm");
  - gli altri dati dell'evento.
La prima riga ("inizio_sessione") contiene le informazioni sulla sessione (agente, stanza, modello...).

Uso:
    with LoggerSessione({"agente": "base", "modello": "qwen3.5:9b"}) as log:
        log.scrivi("trascrizione", testo="The orange light is blinking.")

Prova veloce:  venv/bin/python -m agente.logger
"""

import json
import threading
import time
from datetime import datetime
from pathlib import Path

CARTELLA_LOG = Path(__file__).resolve().parent.parent / "logs" / "sessioni"


class LoggerSessione:
    def __init__(self, info_sessione: dict, cartella: Path = CARTELLA_LOG):
        cartella.mkdir(parents=True, exist_ok=True)
        self.percorso = cartella / f"sessione_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
        self._file = open(self.percorso, "w", encoding="utf-8")
        self._inizio = time.monotonic()
        # Più parti del programma potranno scrivere nello stesso momento: il lucchetto
        # evita che due righe si mescolino.
        self._lucchetto = threading.Lock()
        self.scrivi("inizio_sessione", **info_sessione)

    def scrivi(self, evento: str, **dati) -> None:
        riga = {
            "ora": datetime.now().isoformat(timespec="milliseconds"),
            "t": round(time.monotonic() - self._inizio, 3),
            "evento": evento,
            **dati,
        }
        with self._lucchetto:
            self._file.write(json.dumps(riga, ensure_ascii=False) + "\n")
            self._file.flush()  # scritto subito su disco: se il programma si blocca, il log resta

    def chiudi(self) -> None:
        if not self._file.closed:
            self.scrivi("fine_sessione")
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *errore):
        self.chiudi()


if __name__ == "__main__":
    # Crea un log di prova con qualche evento finto e lo stampa.
    with LoggerSessione({"agente": "base", "stanza": "sala_macchine", "versione": "A",
                         "modello": "qwen3.5:9b", "prova": True}) as log:
        log.scrivi("trascrizione", testo="There's an orange light blinking.")
        time.sleep(0.2)
        log.scrivi("chiamata_llm", secondi=1.31, token_ingresso=850, token_uscita=42)
        log.scrivi("risultato_filtro", candidati=["G3", "G4", "G7"])
    print(f"Log scritto in {log.percorso}\n")
    print(log.percorso.read_text(encoding="utf-8"))
