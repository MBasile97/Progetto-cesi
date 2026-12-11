"""Critical sentences of the machine room, composed by Python and never by the LLM (Phase 3).

The proposal repeats the traits of the candidate fault, so that the operator can compare
them with what they see instead of confirming blindly.
"""


def proposal_sentence(fault: dict) -> str:
    """L5: propose the action and ask for confirmation.

    e.g. "Orange light blinking fast, left gauge in the yellow: I will isolate circuit D, do you confirm?"
    """
    return (f"{fault['light_color'].capitalize()} light blinking {fault['blink_speed']}, "
            f"{fault['gauge']} gauge in the {fault['zone']}: "
            f"I will isolate circuit {fault['circuit']}, do you confirm?")
