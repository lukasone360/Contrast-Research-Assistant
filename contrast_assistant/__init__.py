"""ConTraSt Research Assistant — deterministic snapshot sync, query engine, and LLM wrapper."""

from .assistant import AssistantTurn, ResearchAssistant, ToolTrace
from .llm import LLMClient, LLMResponse, MockLLMClient, OllamaClient, ToolCall, create_client
from .prompts import build_system_prompt
from .query import ContrastDB, ValidationError
from .sync import sync_snapshot
from .tools import TOOL_DEFINITIONS, ToolDispatcher

__all__ = [
    "AssistantTurn",
    "ContrastDB",
    "LLMClient",
    "LLMResponse",
    "MockLLMClient",
    "OllamaClient",
    "ResearchAssistant",
    "TOOL_DEFINITIONS",
    "ToolCall",
    "ToolDispatcher",
    "ToolTrace",
    "ValidationError",
    "build_system_prompt",
    "create_client",
    "sync_snapshot",
]
