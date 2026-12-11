"""Client for the LLM, served by Ollama on this machine.

Every call is written to the session log with its latency and its size in tokens.
"""

import time
from typing import Optional

import ollama
from pydantic import BaseModel

from brainstorming_agent.logger import SessionLogger


class LLMClient:
    def __init__(self, model: str, log: SessionLogger, num_ctx: int = 32768, temperature: float = 0.0,
                 host: Optional[str] = None):
        # host: address of the Ollama server, e.g. "http://127.0.0.1:11435".
        # None means the default one (127.0.0.1:11434).
        self.client = ollama.Client(host=host)
        self.model = model
        self.log = log
        # num_ctx is the maximum size of the input. If a conversation gets longer, Ollama
        # cuts its beginning WITHOUT any error: the agent would lose memory for a technical
        # reason. It is kept large, and a warning is logged when the input gets close to it.
        self.num_ctx = num_ctx
        # Temperature 0: the same input gives (almost always) the same answer, so a session
        # can be replayed offline.
        self.options = {"temperature": temperature, "num_ctx": num_ctx}

    def chat(self, messages: list[dict], purpose: str, tools: Optional[list] = None,
             schema: Optional[type[BaseModel]] = None, think: bool = False) -> ollama.Message:
        """One call to the LLM.

        tools:  functions the LLM may ask to call (their docstrings describe them to the LLM).
        schema: if given, the answer is forced to be JSON valid for this schema.
                With a schema the LLM cannot call tools: the two are never used together.
        think:  the LLM reasons before answering. Its reasoning is logged, never said to the operator.
        """
        start = time.perf_counter()
        response = self.client.chat(
            model=self.model,
            messages=messages,
            tools=tools,
            format=schema.model_json_schema() if schema else None,
            think=think,
            options=self.options,
        )
        seconds = time.perf_counter() - start

        self.log.write(
            "llm_call",
            purpose=purpose,
            seconds=round(seconds, 3),
            input_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            tool_calls=[call.function.name for call in (response.message.tool_calls or [])],
            thinking_words=len(response.message.thinking.split()) if response.message.thinking else 0,
            thinking=response.message.thinking or None,
        )
        if response.prompt_eval_count and response.prompt_eval_count > 0.8 * self.num_ctx:
            self.log.write("context_warning", input_tokens=response.prompt_eval_count, num_ctx=self.num_ctx)
        return response.message
