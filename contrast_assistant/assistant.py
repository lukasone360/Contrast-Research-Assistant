"""Stateful multi-turn ResearchAssistant orchestrating the system prompt, LLM, and ContrastDB tools."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .llm import LLMClient
from .prompts import build_system_prompt
from .query import ContrastDB
from .tools import TOOL_DEFINITIONS, ToolDispatcher


@dataclass
class ToolTrace:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    is_error: bool


@dataclass
class AssistantTurn:
    user_message: str
    answer: str
    tool_traces: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    usage: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_message": self.user_message,
            "answer": self.answer,
            "rounds": self.rounds,
            "tool_traces": [
                {
                    "name": t.name,
                    "arguments": t.arguments,
                    "is_error": t.is_error,
                    "result": t.result,
                }
                for t in self.tool_traces
            ],
            "usage": self.usage,
        }


class ResearchAssistant:
    """Wraps any LLMClient with the ConTraSt system prompt and validated read-only database tools."""

    def __init__(
        self,
        db: ContrastDB,
        llm: LLMClient,
        *,
        max_tool_rounds: int = 8,
        system_prompt: str | None = None,
    ):
        self.db = db
        self.llm = llm
        self.max_tool_rounds = max_tool_rounds
        self.dispatcher = ToolDispatcher(db)
        self.system_prompt = system_prompt or build_system_prompt(db)
        self.messages: list[dict[str, Any]] = []
        self.turns: list[AssistantTurn] = []
        self.reset()

    def reset(self) -> None:
        """Start a fresh conversation with the system prompt anchored at index 0."""
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.turns = []

    def ask(
        self,
        user_message: str,
        *,
        on_tool_call: Callable[[ToolTrace], None] | None = None,
    ) -> AssistantTurn:
        """Process one user turn: send [system + history + user], run tool calls until final answer."""
        self.messages.append({"role": "user", "content": user_message})
        traces: list[ToolTrace] = []
        usages: list[dict[str, Any]] = []
        rounds = 0

        for _ in range(self.max_tool_rounds):
            rounds += 1
            resp = self.llm.complete(self.messages, TOOL_DEFINITIONS)
            if resp.usage:
                usages.append(resp.usage)

            if not resp.tool_calls:
                answer = (resp.content or "").strip()
                self.messages.append({"role": "assistant", "content": answer})
                turn = AssistantTurn(
                    user_message=user_message,
                    answer=answer,
                    tool_traces=traces,
                    rounds=rounds,
                    usage=usages,
                )
                self.turns.append(turn)
                return turn

            # Record assistant tool-call message
            self.messages.append(
                {
                    "role": "assistant",
                    "content": resp.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in resp.tool_calls
                    ],
                }
            )

            # Execute each tool call deterministically against ContrastDB
            for tc in resp.tool_calls:
                result, is_error = self.dispatcher.execute(tc.name, tc.arguments)
                trace = ToolTrace(
                    name=tc.name,
                    arguments=tc.arguments,
                    result=result,
                    is_error=is_error,
                )
                traces.append(trace)
                if on_tool_call is not None:
                    on_tool_call(trace)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(result),
                    }
                )

        # Safety fallback if max_tool_rounds is reached
        fallback = "Reached maximum tool-calling rounds without a final response."
        self.messages.append({"role": "assistant", "content": fallback})
        turn = AssistantTurn(
            user_message=user_message,
            answer=fallback,
            tool_traces=traces,
            rounds=rounds,
            usage=usages,
        )
        self.turns.append(turn)
        return turn

    def save_transcript(self, path: Path | str) -> None:
        out = {
            "model": self.llm.model,
            "snapshot": self.db.get_snapshot_info(),
            "turns": [t.to_dict() for t in self.turns],
        }
        Path(path).write_text(json.dumps(out, indent=2), encoding="utf-8")
