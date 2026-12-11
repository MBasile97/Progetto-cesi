"""Session of the base agent: decides WHEN the graph runs.

The graph decides what the agent does once activated; the session decides when to activate it.
It receives what happens, in the order it happens, from an interface (the keyboard today,
Unity later, a recorded session for the offline replay) and follows the rules of the base agent:

  - the operator releases the push-to-talk button: the graph runs (end of the operator's turn);
  - 20 s of silence: the graph runs with "the operator has been silent for 20 seconds".
    The counter starts at the end of the last speech (button released, or end of the agent's
    sentence) and counts only while nobody speaks and the agent is not processing. After it
    fires, it starts again;
  - no barge-in: if the operator speaks while the agent is speaking, the agent finishes its
    sentence; what the operator said waits in the queue and is processed right after.
    The attempt to interrupt is logged;
  - one activation at a time: the activations wait in a queue;
  - task events (new fault, lever, procedure): they go into the task state, without
    activating the graph. The base agent sees them at its next activation.

The interface gives the session a "speaker": an object with `async speak(text)` that returns
when the sentence has been said (text printed slowly today, the TTS in Unity later).
"""

import asyncio
import time
import traceback
from typing import Protocol

from brainstorming_agent.logger import SessionLogger


class Speaker(Protocol):
    async def speak(self, text: str) -> None:
        """Says the sentence and returns when it is over."""


class Session:
    def __init__(self, agent, room, speaker: Speaker, log: SessionLogger,
                 silence_seconds: float = 20, session_id: str = "session"):
        self.agent = agent              # the compiled graph
        self.room = room                # FakeRoom today, the Unity connection later
        self.speaker = speaker
        self.log = log
        self.silence_seconds = silence_seconds
        self.graph_config = {"configurable": {"thread_id": session_id}}

        self.activations: asyncio.Queue = asyncio.Queue()  # (trigger, time it arrived)
        self.events: list[dict] = []    # task events, given to the agent in the task state
        self.start = time.monotonic()
        self.last_speech_end = self.start
        self.operator_speaking = False  # push-to-talk button held down
        self.agent_busy = False         # the agent is processing or speaking
        self.agent_speaking = False

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    # ------------------------------------------------------------------
    # Inputs, called by the interface
    # ------------------------------------------------------------------

    def ptt_pressed(self) -> None:
        self.operator_speaking = True
        self.log.write("ptt_press", agent_speaking=self.agent_speaking)
        if self.agent_speaking:
            # No barge-in: the agent finishes its sentence. The attempt is logged.
            self.log.write("interruption_attempt", tts_stopped=False)

    def ptt_released(self, transcription: str) -> None:
        self.operator_speaking = False
        self.last_speech_end = time.monotonic()
        self.log.write("ptt_release")
        self.log.write("transcription", text=transcription)
        self._activate({"type": "user_turn", "text": transcription})

    def task_event(self, name: str, **data) -> None:
        """Something happened in the room. The base agent does not react: it sees it in the state."""
        self.events.append({"t": round(self.elapsed()), "name": name, **data})
        self.log.write("task_event", name=name, **data)

    # ------------------------------------------------------------------
    # The two loops that run during the session
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Runs until it is cancelled (at the end of the session)."""
        await asyncio.gather(self._process_activations(), self._watch_silence())

    def _activate(self, trigger: dict) -> None:
        self.activations.put_nowait((trigger, time.monotonic()))

    async def _process_activations(self) -> None:
        while True:
            trigger, arrived = await self.activations.get()
            self.agent_busy = True
            try:
                task_state = {**self.room.agent_view(), "elapsed_s": round(self.elapsed()),
                              "events": list(self.events)}
                # The graph calls the LLM and waits for it: it runs in a separate thread,
                # so that in the meantime the session keeps receiving inputs.
                result = await asyncio.to_thread(
                    self.agent.invoke, {"trigger": trigger, "task_state": task_state}, self.graph_config)
                if result["utterance"]:
                    self.agent_speaking = True
                    # Latency: from the operator's release of the button (or the silence) to the answer.
                    self.log.write("tts_start", text=result["utterance"],
                                   latency_s=round(time.monotonic() - arrived, 3))
                    await self.speaker.speak(result["utterance"])
                    self.log.write("tts_end")
            except Exception:
                # An error in one activation must not stop the session: it is logged and shown.
                self.log.write("error", traceback=traceback.format_exc())
                traceback.print_exc()
            finally:
                self.agent_speaking = False
                self.agent_busy = False
                self.last_speech_end = time.monotonic()

    async def _watch_silence(self) -> None:
        while True:
            await asyncio.sleep(0.2)
            nobody_active = not (self.operator_speaking or self.agent_busy or not self.activations.empty())
            if nobody_active and time.monotonic() - self.last_speech_end >= self.silence_seconds:
                self.last_speech_end = time.monotonic()  # the counter starts again
                self._activate({"type": "silence", "seconds": self.silence_seconds})
