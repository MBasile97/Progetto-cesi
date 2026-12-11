"""Session log: one file per session, one event per line (JSONL format).

Each line is a JSON object with:
  - "time": date and time of the event (with milliseconds);
  - "t": seconds since the start of the session, handy for durations and latencies;
  - "event": the type of event (e.g. "transcription", "llm_call");
  - the other data of the event.
The first line ("session_start") describes the session (agent, room, model...).

Usage:
    with SessionLogger({"agent": "base", "model": "qwen3.5:9b"}) as log:
        log.write("transcription", text="The orange light is blinking.")

Quick test:  venv/bin/python -m brainstorming_agent.logger
"""

import json
import threading
import time
from datetime import datetime
from pathlib import Path

LOG_FOLDER = Path(__file__).resolve().parent.parent / "logs" / "sessions"


class SessionLogger:
    def __init__(self, session_info: dict, folder: Path = LOG_FOLDER, show: set[str] = frozenset()):
        """show: names of the events that are also printed on the screen (e.g. in the text simulator)."""
        self.show = show
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"session_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
        self._file = open(self.path, "w", encoding="utf-8")
        self._start = time.monotonic()
        # Several parts of the program may write at the same time: the lock keeps lines from mixing.
        self._lock = threading.Lock()
        self.write("session_start", **session_info)

    def write(self, event: str, **data) -> None:
        line = {
            "time": datetime.now().isoformat(timespec="milliseconds"),
            "t": round(time.monotonic() - self._start, 3),
            "event": event,
            **data,
        }
        with self._lock:
            self._file.write(json.dumps(line, ensure_ascii=False) + "\n")
            self._file.flush()  # written to disk at once: if the program crashes, the log is kept
        if event in self.show:
            details = json.dumps(data, ensure_ascii=False)
            print(f"   [{event}] {details[:160]}{'...' if len(details) > 160 else ''}")

    def close(self) -> None:
        if not self._file.closed:
            self.write("session_end")
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()


if __name__ == "__main__":
    # Writes a test log with a few fake events and prints it.
    with SessionLogger({"agent": "base", "room": "machine_room", "version": "A",
                        "model": "qwen3.5:9b", "test": True}) as log:
        log.write("transcription", text="There's an orange light blinking.")
        time.sleep(0.2)
        log.write("llm_call", seconds=1.31, input_tokens=850, output_tokens=42)
        log.write("tool_call", tool="filter_faults", candidates=["G3", "G4", "G7"])
    print(f"Log written to {log.path}\n")
    print(log.path.read_text(encoding="utf-8"))
