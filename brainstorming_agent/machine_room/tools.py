"""Agent tools for the machine room (PROVISIONAL VERSION).

The four tools of "Scenari - Analisi e proposta":
  read tools (the LLM can call them):
    - read_machine_structure(): the fixed layout of the machine;
    - read_fault_manual(): the faults with symptoms, circuit and procedure, plus the rules;
    - filter_faults(...): the deterministic search in the manual;
  write tool (the LLM never sees it: only the code calls it, after the L5 confirmation):
    - isolate_circuit(circuit): the agent's remote action.

The data are in version_A.json (one JSON per version of the room). The tool docstrings
are the descriptions the LLM reads.

Known limit, to revise with the real data: filter_faults accepts a single light and a single
gauge (in fault 2 the operator may describe several lights).

Quick test:  venv/bin/python -m brainstorming_agent.machine_room.tools
"""

import json
from pathlib import Path
from typing import Optional

FOLDER = Path(__file__).resolve().parent


def load_version(version: str = "A") -> dict:
    with open(FOLDER / f"version_{version}.json", encoding="utf-8") as f:
        return json.load(f)


_data = load_version("A")
_room = None  # the room the write tool acts on: FakeRoom today, the Unity connection later


def use_version(version: str) -> None:
    """Chooses the version of the room (A or B) for the whole session."""
    global _data
    _data = load_version(version)


def connect_room(room) -> None:
    """Connects the write tool to the room (FakeRoom or, later, the Unity connection)."""
    global _room
    _room = room


def allowed_values() -> dict[str, list[str]]:
    """Allowed values for each symptom field, read from the machine structure."""
    s = _data["structure"]
    return {
        "light_color": s["warning_lights"]["order_left_to_right"],
        "blink_speed": ["slow", "fast"],
        "gauge": s["pressure_gauges"]["gauges"],
        "zone": list(s["pressure_gauges"]["zones"]),
    }


def find_fault(fault_id: str) -> Optional[dict]:
    """The manual entry of a fault, or None if the id does not exist."""
    return next((f for f in _data["faults"] if f["id"] == fault_id), None)


# ---------------------------------------------------------------------------
# Read tools
# ---------------------------------------------------------------------------

def read_machine_structure() -> dict:
    """Read the fixed layout of the machine room: the warning lights and their order,
    the three pressure gauges and their zones, the levers and the other controls.
    It does not tell the current state of the machine: only the operator can see it.
    """
    return _data["structure"]


def read_fault_manual() -> dict:
    """Read the fault manual: for each fault its symptoms (blinking light, gauge and zone),
    the circuit to isolate and the procedure the operator must carry out.
    It also contains the general rules for reading the panels.
    """
    return {"rules": _data["rules"], "faults": _data["faults"]}


def filter_faults(light_color: Optional[str] = None, blink_speed: Optional[str] = None,
                  gauge: Optional[str] = None, zone: Optional[str] = None) -> dict:
    """Search the fault manual for the faults compatible with the symptoms described by the operator.
    Pass only the symptoms the operator actually described: leave out the others, they do not filter.

    Args:
        light_color: color of the blinking warning light (red, orange, yellow, green, blue, white)
        blink_speed: how fast the light blinks (slow, fast), only if the operator said it
        gauge: which pressure gauge is out of the green zone (left, center, right), only if the operator said which one
        zone: zone where that gauge's needle is (green, yellow, red)
    """
    symptoms = {"light_color": light_color, "blink_speed": blink_speed, "gauge": gauge, "zone": zone}
    # A symptom not described may arrive as the text "None" or "null" instead of being left out:
    # small LLMs often do it. It means "not described", so it does not filter.
    symptoms = {field: value for field, value in symptoms.items()
                if value is not None and value.strip().lower() not in ("", "none", "null")}

    # An unexpected value does not filter silently: the answer lists the allowed values,
    # so the LLM can correct itself and the error stays in the log.
    allowed = allowed_values()
    invalid = {field: value for field, value in symptoms.items() if value not in allowed[field]}
    if invalid:
        return {"error": f"Invalid values: {invalid}",
                "allowed_values": {field: allowed[field] for field in invalid}}

    compatible = [f for f in _data["faults"]
                  if all(f[field] == value for field, value in symptoms.items())]
    return {"symptoms_used": symptoms, "compatible_faults": compatible}


# ---------------------------------------------------------------------------
# Write tool
# ---------------------------------------------------------------------------

def isolate_circuit(circuit: str) -> dict:
    """Isolate a circuit of the machine remotely.

    Args:
        circuit: letter of the circuit to isolate (e.g. D)
    """
    if _room is None:
        raise RuntimeError("No room connected: call connect_room() first.")
    return _room.isolate_circuit(circuit)


# Tools the LLM can call, and tools that only the code calls (Phases 3 and 4).
READ_TOOLS = [read_machine_structure, read_fault_manual, filter_faults]
WRITE_TOOLS = [isolate_circuit]


if __name__ == "__main__":
    def show(title, result):
        print(f"\n{title}")
        if "compatible_faults" in result:
            for f in result["compatible_faults"]:
                print(f"  {f['id']}: {f['light_color']} {f['blink_speed']}, {f['gauge']} gauge "
                      f"in {f['zone']}, circuit {f['circuit']}")
            if not result["compatible_faults"]:
                print("  no compatible fault")
        else:
            print(f"  {result}")

    show("Example from 'Scenari': orange light blinking, a gauge in the yellow",
         filter_faults(light_color="orange", zone="yellow"))
    show("After the agent's question: fast, left gauge",
         filter_faults(light_color="orange", blink_speed="fast", gauge="left", zone="yellow"))
    show("Value not allowed", filter_faults(light_color="purple"))

    from brainstorming_agent.machine_room.fake_room import FakeRoom
    connect_room(FakeRoom(["G4", "G7", "G11"]))
    print("\nWrite tool (fake room, active fault G4):")
    print("  isolate_circuit('C'):", isolate_circuit("C"))
    print("  isolate_circuit('D'):", isolate_circuit("D"))
