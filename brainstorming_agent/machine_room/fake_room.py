"""Fake room: stands in for Unity until the real room exists (PROVISIONAL VERSION).

It holds the ground truth (which fault is active, integrity) that the agent never sees,
and carries out the action of the write tool isolate_circuit(). When Unity is ready,
the connection with Unity will take its place, with the same methods. It can stay to try
the agent from the terminal without a headset.

The messages returned to the agent tell only the outcome of an action, never the state
of the panels (lights, gauges): that is what only the operator can see.

Quick test:  venv/bin/python -m brainstorming_agent.machine_room.fake_room
"""

from typing import Optional

from brainstorming_agent.logger import SessionLogger
from brainstorming_agent.machine_room.tools import load_version


class FakeRoom:
    def __init__(self, fault_sequence: list[str], version: str = "A", log: Optional[SessionLogger] = None):
        self.faults = {f["id"]: f for f in load_version(version)["faults"]}
        self.sequence = list(fault_sequence)  # the faults, in the order they appear
        self.index = 0                        # which fault of the sequence is active
        self.integrity = 100
        self.circuit_isolated = False         # has the circuit of the active fault been isolated?
        self.log = log
        self._log_ground_truth()

    @property
    def active_fault(self) -> dict | None:
        if self.index < len(self.sequence):
            return self.faults[self.sequence[self.index]]
        return None  # all faults solved

    def agent_view(self) -> dict:
        """What the agent side may know of the room: progress and integrity, never WHICH fault."""
        return {"fault_number": min(self.index + 1, len(self.sequence)), "faults_total": len(self.sequence),
                "integrity": self.integrity, "all_faults_solved": self.active_fault is None}

    def _log_ground_truth(self) -> None:
        """The ground truth goes only to the log, to classify the errors afterwards."""
        if self.log is not None:
            fault = self.active_fault
            self.log.write("ground_truth", fault_number=self.index + 1,
                           active_fault=fault["id"] if fault else None,
                           circuit=fault["circuit"] if fault else None, integrity=self.integrity)

    def isolate_circuit(self, circuit: str) -> dict:
        fault = self.active_fault
        if fault is None:
            return {"outcome": "no_fault", "message": "There is no active fault."}
        if circuit == fault["circuit"]:
            self.circuit_isolated = True
            return {"outcome": "correct", "message": f"Circuit {circuit} isolated correctly."}
        self.integrity -= 5
        return {"outcome": "wrong",
                "message": f"Circuit {circuit} was not the faulty one. Integrity -5%, now {self.integrity}%.",
                "integrity": self.integrity}

    def carry_out_procedure(self, correct: bool) -> dict:
        """The operator moved the levers. In the real room Unity detects it; here it is said by hand."""
        fault = self.active_fault
        if fault is None or not self.circuit_isolated:
            return {"outcome": "not_ready", "message": "The circuit has not been isolated yet."}
        if not correct:
            self.integrity -= 5
            return {"outcome": "wrong",
                    "message": f"The procedure was carried out incorrectly. Integrity -5%, now {self.integrity}%.",
                    "integrity": self.integrity}
        self.index += 1
        self.circuit_isolated = False
        finished = self.active_fault is None
        self._log_ground_truth()
        return {"outcome": "solved",
                "message": "The procedure was carried out correctly: fault solved."
                           + (" All faults solved." if finished else " A new fault has appeared."),
                "all_solved": finished}


if __name__ == "__main__":
    room = FakeRoom(["G4", "G7", "G11"])
    print("Active fault (ground truth only):", room.active_fault["id"])
    print("Isolate circuit C:", room.isolate_circuit("C"))
    print("Isolate circuit D:", room.isolate_circuit("D"))
    print("Correct procedure:", room.carry_out_procedure(correct=True))
    print("New active fault:", room.active_fault["id"])
