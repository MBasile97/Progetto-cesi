"""Text simulator: the session driven from the keyboard, without voice and without Unity.

Every line you type is what the operator says (button pressed and released at once).
The agent "speaks" by printing its sentence and waiting as long as it would take to say it,
so you can also try to speak while it is speaking. Commands:
    /procedure ok      the operator carries out the procedure correctly (or: /procedure wrong)
    /lever <what>      the operator moves a lever, e.g. /lever red down
    /quit              end of the session

Usage:
    venv/bin/python -m brainstorming_agent.text_interface
    venv/bin/python -m brainstorming_agent.text_interface --silence 10 --faults G4,G7,G11
"""

import argparse
import asyncio

from brainstorming_agent.graph import build_graph
from brainstorming_agent.llm import LLMClient
from brainstorming_agent.logger import SessionLogger
from brainstorming_agent.machine_room.fake_room import FakeRoom
from brainstorming_agent.machine_room.tools import connect_room
from brainstorming_agent.session import Session

# Events shown on the screen while you type (all events go to the log anyway).
SHOWN_EVENTS = {"trigger", "tool_call", "action_proposed", "pending_action_reply", "action_executed",
                "task_event", "interruption_attempt", "decision_corrected", "fallback_sentence"}


class TextSpeaker:
    """Stands in for the TTS: prints the sentence and waits as long as saying it would take."""
    WORDS_PER_SECOND = 2.5  # about 150 words per minute

    async def speak(self, text: str) -> None:
        seconds = max(1.0, len(text.split()) / self.WORDS_PER_SECOND)
        print(f"\nAgent> {text}\n       (speaking for {seconds:.1f} s...)")
        await asyncio.sleep(seconds)
        print("       (finished speaking)\n")


async def read_keyboard(session: Session, room: FakeRoom) -> None:
    while True:
        line = (await asyncio.to_thread(input)).strip()
        if not line:
            continue
        if line == "/quit":
            return
        if line.startswith("/procedure"):
            result = room.carry_out_procedure(correct=line.endswith("ok"))
            session.task_event("procedure", **result)
        elif line.startswith("/lever"):
            session.task_event("lever", moved=line.removeprefix("/lever").strip())
        else:
            session.ptt_pressed()
            session.ptt_released(line)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--host", default=None, help="Ollama server, e.g. http://127.0.0.1:11435 (default: 11434)")
    parser.add_argument("--silence", type=float, default=20, help="seconds of silence before the agent speaks")
    parser.add_argument("--faults", default="G4,G7,G11", help="sequence of faults of the session")
    args = parser.parse_args()
    faults = args.faults.split(",")

    with SessionLogger({"agent": "base", "room": "machine_room", "version": "A", "condition": "L5",
                        "model": args.model, "ollama_host": args.host, "silence_seconds": args.silence, "interface": "text"},
                       show=SHOWN_EVENTS) as log:
        room = FakeRoom(faults, log=log)
        connect_room(room)
        agent = build_graph(LLMClient(args.model, log, host=args.host), log)
        session = Session(agent, room, TextSpeaker(), log, silence_seconds=args.silence)

        print(__doc__.split("Usage:")[0])
        print(f"Faults of the session (ground truth, the agent does not know them): {faults}\n")
        session_task = asyncio.create_task(session.run())
        await read_keyboard(session, room)
        session_task.cancel()
    print(f"\nLog: {log.path}")


if __name__ == "__main__":
    asyncio.run(main())
