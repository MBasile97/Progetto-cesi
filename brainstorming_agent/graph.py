"""The base agent as a LangGraph graph, with its four phases.

    START -> phase1_acquisition -> phase2_analysis -> phase3_decision -> phase4_implementation -> END
                    ^                                                            |
                    +------------- if an action was executed --------------------+

The graph runs once per activation (the operator spoke, or 20 s of silence).
The checkpointer keeps the state between activations, so the conversation history
grows during the session.

  Phase 1 (Python, no LLM): builds the LLM input with the WHOLE agent-side task state
          and the WHOLE history.
  Phase 2 (LLM + read tools): the LLM calls the tools it wants, then answers with a JSON
          decision (Decision).
  Phase 3 (Python, no LLM): decides what happens to the action. Condition L5: the agent
          proposes the action with a template sentence and waits for the operator's confirmation.
  Phase 4 (Python, no LLM): executes the confirmed action with the write tool and says the
          sentence. After an action, the graph goes back to Phase 1 so that the LLM can tell
          the operator the result (procedure, or what went wrong).

Try it from the terminal with the text simulator:  venv/bin/python -m brainstorming_agent.text_interface
"""

import hashlib
import json
import operator
from functools import partial
from pathlib import Path
from typing import Annotated, Literal, Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

from brainstorming_agent.llm import LLMClient
from brainstorming_agent.logger import SessionLogger
from brainstorming_agent.machine_room.templates import proposal_sentence
from brainstorming_agent.machine_room.tools import READ_TOOLS, find_fault, isolate_circuit

PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "base_prompt.md"
BASE_PROMPT = PROMPT_FILE.read_text(encoding="utf-8")
# Fingerprint of the prompt, written in the log: it tells which version of the prompt a session used.
PROMPT_VERSION = hashlib.sha256(BASE_PROMPT.encode("utf-8")).hexdigest()[:12]
MAX_TOOL_ROUNDS = 4  # at most 4 rounds of tool calls per activation, then the LLM must answer
# Reasoning in the call where the LLM chooses the tools: without it the LLM often answers
# "I'll check the manual" without calling the tool. Not in the JSON decision call: there the
# reasoning can get very long.
THINK_WHEN_USING_TOOLS = True

# Said when Phase 3 has nothing usable to say (empty sentence, or a fault not in the manual).
FALLBACK_SENTENCE = "Sorry, can you describe again what you see on the panels?"


# ---------------------------------------------------------------------------
# Output of Phase 2
# ---------------------------------------------------------------------------

class Symptoms(BaseModel):
    light_color: Optional[str] = None
    blink_speed: Optional[str] = None
    gauge: Optional[str] = None
    zone: Optional[str] = None


class Decision(BaseModel):
    symptoms: Symptoms                 # symptoms described so far (the extracted traits)
    case: Literal["A", "C"]            # A: speak to the operator; C: one fault left, propose it
    say: str                           # what the agent says (empty in case C: Phase 3 uses a template)
    candidate_fault: Optional[str] = None
    reply_to_pending_action: Optional[Literal["confirm", "reject", "other"]] = None


class SpokenDecision(Decision):
    """A Decision whose "say" cannot be empty: Ollama then cannot generate an empty sentence."""
    say: str = Field(min_length=1)


# ---------------------------------------------------------------------------
# State of the graph
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    # Given by the caller at every activation:
    trigger: dict                    # what activated the agent, e.g. {"type": "user_turn", "text": "..."}
    task_state: dict                 # agent-side task state from the room (never the ground truth)
    # Kept between activations. "operator.add": the new items are appended to the old ones.
    history: Annotated[list[dict], operator.add]   # the whole conversation
    actions: Annotated[list[dict], operator.add]   # the actions executed, with their outcome
    pending_action: Optional[dict]   # action waiting for the operator's confirmation (L5)
    # Produced by the phases during one activation:
    llm_input: list[dict]            # Phase 1 -> Phase 2
    decision: Optional[dict]         # Phase 2 -> Phase 3
    approved_action: Optional[dict]  # Phase 3 -> Phase 4: action confirmed, to execute
    utterance: str                   # Phase 3 -> Phase 4: what the agent says
    action_executed: bool            # Phase 4: an action was executed, go back to Phase 1


def describe_trigger(trigger: dict) -> str:
    if trigger["type"] == "user_turn":
        return f'The operator said: "{trigger["text"]}"'
    if trigger["type"] == "silence":
        return f"The operator has been silent for {trigger['seconds']} seconds."
    if trigger["type"] == "action_result":
        action, result = trigger["action"], trigger["result"]
        return (f"The operator confirmed and the system executed {action['tool']}({action['circuit']}). "
                f"Result: {result['outcome']}. {result['message']}")
    raise ValueError(f"Unknown trigger: {trigger}")


# ---------------------------------------------------------------------------
# Phase 1: acquisition (Python, no LLM)
# ---------------------------------------------------------------------------

def phase1_acquisition(state: AgentState, log: SessionLogger) -> dict:
    log.write("trigger", **state["trigger"])
    task_state = {**state["task_state"], "actions": state.get("actions", [])}
    current_message = {
        "role": "user",
        "content": (f"[Task state] {json.dumps(task_state)}\n"
                    f"[Pending action] {json.dumps(state.get('pending_action'))}\n"
                    f"[Trigger] {describe_trigger(state['trigger'])}"),
    }
    llm_input = [{"role": "system", "content": BASE_PROMPT}, *state.get("history", []), current_message]
    return {"llm_input": llm_input}


# ---------------------------------------------------------------------------
# Phase 2: analysis (LLM + read tools)
# ---------------------------------------------------------------------------

def run_read_tool(name: str, arguments: dict, log: SessionLogger) -> dict:
    tool = next((t for t in READ_TOOLS if t.__name__ == name), None)
    if tool is None:
        result = {"error": f"Unknown tool: {name}"}
    else:
        try:
            result = tool(**arguments)
        except TypeError as error:  # wrong arguments
            result = {"error": str(error)}
    log.write("tool_call", tool=name, arguments=arguments, result=result)
    return result


def parse_decision(text: str) -> Optional[Decision]:
    """The final answer of the LLM as a Decision, or None if it is not valid JSON for the schema."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return Decision.model_validate_json(text)
    except ValidationError:
        return None


def last_filter_candidates(messages: list[dict]) -> Optional[list[str]]:
    """The faults returned by the most recent filter_faults call, or None if the filter was never used."""
    for message in reversed(messages):
        if message.get("role") == "tool" and message.get("tool_name") == "filter_faults":
            result = json.loads(message["content"])
            if "compatible_faults" in result:  # a call that ended in an error does not count
                return [f["id"] for f in result["compatible_faults"]]
    return None


def decision_problem(decision: Decision, pending: Optional[dict], candidates: Optional[list[str]]) -> Optional[str]:
    """What makes a decision unusable by Phase 3, explained to the LLM; None if it is fine."""
    confirming = pending is not None and decision.reply_to_pending_action == "confirm"
    if confirming:
        return None  # the action will be executed: nothing else is needed
    if decision.case == "A" and not decision.say.strip():
        return 'In case "A" the field "say" cannot be empty: write what you say to the operator.'
    # "No invented candidate": the code filters, the LLM interprets. A proposed fault must come
    # from the manual search, otherwise its origin could not be traced in the log.
    if decision.case == "C" and candidates is None:
        return ('In case "C" the fault must come from the manual search: '
                'call filter_faults with the symptoms the operator described.')
    if decision.case == "C" and decision.candidate_fault not in candidates:
        return (f'In case "C" the fault must be one of those returned by your last filter_faults call '
                f'({", ".join(candidates) or "none"}). If the operator described other symptoms, '
                'call filter_faults again.')
    return None


def use_tools(messages: list[dict], new_history: list[dict], llm: LLMClient, log: SessionLogger):
    """The LLM may call the read tools (several in the same round).

    With tools available the answer cannot be forced to be JSON: the prompt asks for JSON and
    it is checked afterwards. After a round of tools the LLM goes straight to the decision,
    unless a tool answered with an error (e.g. a value not allowed): then it gets another round
    to correct itself. Returns the LLM's answer if it answered without using tools, otherwise None.
    """
    for _ in range(MAX_TOOL_ROUNDS):
        reply = llm.chat(messages, purpose="analysis", tools=READ_TOOLS, think=THINK_WHEN_USING_TOOLS)
        if not reply.tool_calls:
            return reply
        assistant_message = reply.model_dump(exclude_none=True)
        assistant_message.pop("thinking", None)  # the reasoning stays in the log, not in the history
        messages.append(assistant_message)
        new_history.append(assistant_message)
        tool_error = False
        for call in reply.tool_calls:
            result = run_read_tool(call.function.name, call.function.arguments, log)
            tool_error = tool_error or "error" in result
            tool_message = {"role": "tool", "tool_name": call.function.name, "content": json.dumps(result)}
            messages.append(tool_message)
            new_history.append(tool_message)
        if not tool_error:
            return None  # tools done: the decision must be asked
    return None


def phase2_analysis(state: AgentState, llm: LLMClient, log: SessionLogger) -> dict:
    messages = list(state["llm_input"])
    # In the history the trigger is kept without the task state: the state is given fresh every time.
    new_history = [{"role": "user", "content": describe_trigger(state["trigger"])}]

    # 1. The LLM uses the read tools it wants.
    reply = use_tools(messages, new_history, llm, log)

    # 2. The decision. If the LLM has not answered yet (it used tools) or its answer is not
    #    valid JSON, one call without tools, with the answer forced to the Decision schema.
    decision = None
    if reply is not None:
        decision = parse_decision(reply.content)
        if decision is None:
            log.write("answer_not_valid_json", raw=reply.content)
    if decision is None:
        reply = llm.chat(messages, purpose="decision", schema=Decision)
        decision = Decision.model_validate_json(reply.content)

    # 3. A decision Phase 3 could not use: the LLM is told what is wrong and answers again, once.
    #    The correction is logged, not kept in the history (the tool calls of the retry are).
    problem = decision_problem(decision, state.get("pending_action"), last_filter_candidates(messages))
    if problem:
        log.write("decision_corrected", problem=problem, wrong_decision=decision.model_dump())
        messages += [{"role": "assistant", "content": decision.model_dump_json()},
                     {"role": "user", "content": f"[System] {problem}"}]
        if decision.case == "C":
            use_tools(messages, new_history, llm, log)  # it may search the manual (again)
            schema = Decision
        else:
            schema = SpokenDecision  # the problem is an empty sentence: the schema forbids it this time
        reply = llm.chat(messages, purpose="decision_retry", schema=schema)
        decision = Decision.model_validate_json(reply.content)

    log.write("decision", **decision.model_dump())
    # The decision enters the history in Phase 3, with the sentence actually said.
    return {"history": new_history, "decision": decision.model_dump()}


# ---------------------------------------------------------------------------
# Phase 3: decision (Python, no LLM)
# ---------------------------------------------------------------------------

def phase3_decision(state: AgentState, log: SessionLogger) -> dict:
    decision = state["decision"]
    pending = state.get("pending_action")
    approved = None
    utterance = decision["say"]

    # 1. Is there an action waiting for confirmation? Phase 2 has classified the operator's reply.
    reply = decision["reply_to_pending_action"]
    if pending is not None and reply is not None:
        log.write("pending_action_reply", action=pending, reply=reply)
        if reply == "confirm":
            # The action goes to Phase 4. What the LLM wanted to say is not said:
            # after the execution the LLM will tell the operator the result.
            approved, pending, utterance = pending, None, ""
        elif reply == "reject":
            # Rejection or correction: the action is cancelled and the diagnosis goes on
            # with the new information, already in this decision.
            pending = None
        # "other" (e.g. a question): the action stays pending and the agent answers normally.

    # 2. Case C: a single fault left. L5: the action is proposed with the template sentence
    #    and waits for the operator's confirmation.
    invalid_proposal = False
    if approved is None and decision["case"] == "C":
        fault = find_fault(decision["candidate_fault"] or "")
        # Checked again here: only a fault returned by the last manual search can be proposed.
        invalid_proposal = fault is None or fault["id"] not in (last_filter_candidates(state["history"]) or [])
        if not invalid_proposal:
            pending = {"tool": "isolate_circuit", "circuit": fault["circuit"], "fault": fault["id"]}
            # Only the template sentence is said. The LLM's "say" is dropped (it tends to copy
            # the proposals it finds in the history, and they would be said twice).
            utterance = proposal_sentence(fault)
            log.write("action_proposed", action=pending, condition="L5", dropped_say=decision["say"])

    # 3. Nothing usable to say (Phase 2 already asked the LLM to correct itself, once).
    if approved is None and (invalid_proposal or not utterance.strip()):
        log.write("fallback_sentence", decision=decision)
        utterance = FALLBACK_SENTENCE

    # The decision enters the history with the sentence actually said.
    said = {**decision, "say": utterance}
    return {"history": [{"role": "assistant", "content": json.dumps(said)}],
            "pending_action": pending, "approved_action": approved, "utterance": utterance}


# ---------------------------------------------------------------------------
# Phase 4: implementation (Python, no LLM)
# ---------------------------------------------------------------------------

def phase4_implementation(state: AgentState, log: SessionLogger) -> dict:
    action = state.get("approved_action")
    if action is not None:
        # Execution with the write tool. The room checks the action against the ground truth.
        result = isolate_circuit(action["circuit"])
        log.write("action_executed", action=action, authorized_by="operator", result=result)
        # The task state changes at once (e.g. integrity after a wrong action), so that in the
        # next round the LLM does not read the old values next to the result.
        task_state = {**state["task_state"],
                      **({"integrity": result["integrity"]} if "integrity" in result else {})}
        # Back to Phase 1: the result becomes the trigger, so the LLM can tell it to the operator.
        return {"actions": [{**action, "outcome": result["outcome"]}],
                "task_state": task_state,
                "approved_action": None,
                "action_executed": True,
                "trigger": {"type": "action_result", "action": action, "result": result}}

    if state["utterance"]:
        log.write("agent_says", text=state["utterance"])  # the TTS will go here
    return {"action_executed": False}


def after_phase4(state: AgentState) -> str:
    return "phase1_acquisition" if state["action_executed"] else END


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------

def build_graph(llm: LLMClient, log: SessionLogger):
    log.write("agent_config", prompt_file=PROMPT_FILE.name, prompt_version=PROMPT_VERSION,
              model=llm.model, llm_options=llm.options, max_tool_rounds=MAX_TOOL_ROUNDS)
    graph = StateGraph(AgentState)
    graph.add_node("phase1_acquisition", partial(phase1_acquisition, log=log))
    graph.add_node("phase2_analysis", partial(phase2_analysis, llm=llm, log=log))
    graph.add_node("phase3_decision", partial(phase3_decision, log=log))
    graph.add_node("phase4_implementation", partial(phase4_implementation, log=log))
    graph.add_edge(START, "phase1_acquisition")
    graph.add_edge("phase1_acquisition", "phase2_analysis")
    graph.add_edge("phase2_analysis", "phase3_decision")
    graph.add_edge("phase3_decision", "phase4_implementation")
    graph.add_conditional_edges("phase4_implementation", after_phase4, ["phase1_acquisition", END])
    return graph.compile(checkpointer=InMemorySaver())

