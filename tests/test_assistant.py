"""Offline unit tests for the Phase 2 LLM wrapper, system prompt anchoring, validation retry, and smoke suite."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock as unittest_mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contrast_assistant import (
    ContrastDB,
    LLMResponse,
    MockLLMClient,
    OllamaClient,
    ResearchAssistant,
    ToolCall,
    ToolDispatcher,
    build_system_prompt,
)
from eval.smoke_test import _make_mock_client_for_case, run_smoke_suite


class TestResearchAssistantLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.db = ContrastDB()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.db.close()

    def test_system_prompt_is_always_anchored_first(self) -> None:
        prompt = build_system_prompt(self.db)
        self.assertIn("518", prompt)
        self.assertIn("464", prompt)
        self.assertIn("include_both_in_reporting=False", prompt)

        mock = MockLLMClient(
            [
                LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"is_reporting": "no_report"})]),
                LLMResponse(content="223 no-report experiments."),
                LLMResponse(tool_calls=[ToolCall("c2", "find_experiments", {"is_reporting": "no_report", "technique": "fMRI"})]),
                LLMResponse(content="Narrowed to fMRI no-report."),
            ]
        )
        assistant = ResearchAssistant(self.db, mock)
        t1 = assistant.ask("How many no-report experiments?")
        t2 = assistant.ask("Now only fMRI.")

        # Every single LLM call received the system prompt at index 0
        self.assertEqual(len(mock.received_messages), 4)
        for sent in mock.received_messages:
            self.assertEqual(sent[0]["role"], "system")
            self.assertEqual(sent[0]["content"], prompt)

        # Turn 2 received Turn 1's conversation history
        self.assertGreater(len(mock.received_messages[2]), len(mock.received_messages[0]))
        self.assertEqual(t1.tool_traces[0].result["experiment_count"], 223)
        self.assertFalse(t2.tool_traces[0].is_error)

    def test_validation_error_feeds_back_for_self_correction(self) -> None:
        mock = MockLLMClient(
            [
                # Round 1: model guesses a typo 'Insulla'
                LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"atlas_tag": "Insulla"})]),
                # Round 2: model reads validation_error suggestion 'Insula' and retries
                LLMResponse(tool_calls=[ToolCall("c2", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only"})]),
                # Round 3: final answer
                LLMResponse(content="Found 21 experiments across 20 papers."),
            ]
        )
        assistant = ResearchAssistant(self.db, mock)
        turn = assistant.ask("Find Insula NCC fMRI experiments.")

        self.assertEqual(turn.rounds, 3)
        self.assertEqual(len(turn.tool_traces), 2)
        self.assertTrue(turn.tool_traces[0].is_error)
        self.assertEqual(turn.tool_traces[0].result["error"], "validation_error")
        self.assertIn("Insula", turn.tool_traces[0].result["suggestions"])
        self.assertFalse(turn.tool_traces[1].is_error)
        self.assertEqual(turn.tool_traces[1].result["experiment_count"], 21)

    def test_offline_smoke_suite_all_pass(self) -> None:
        results = run_smoke_suite(self.db, _make_mock_client_for_case)
        self.assertEqual(len(results), 8)
        for r in results:
            self.assertTrue(r["passed"], f"{r['case_id']} failed: {r['detail']}")

    def test_nonpositive_limit_uses_default_and_preview_note_added(self) -> None:
        bd = self.db.summarize_breakdown("theory_interpretation", limit=0)
        self.assertGreater(len(bd["buckets"]), 0)

        vocab = self.db.list_vocabulary("atlas_tags", search="cingulate", limit=0)
        self.assertEqual(vocab["returned"], 2)

        disp = ToolDispatcher(self.db)
        res, is_err = disp.execute("find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only", "limit": 0})
        self.assertFalse(is_err)
        self.assertEqual(res["experiment_count"], 21)
        self.assertEqual(len(res["experiments_preview"]), 10)
        self.assertTrue(res["preview_truncated"])
        self.assertIn("preview_note", res)

    def test_ollama_client_formats_native_chat_with_num_ctx(self) -> None:
        client = OllamaClient(model="ministral-3:8b", base_url="http://localhost:11434/v1", num_ctx=16384)
        self.assertEqual(client.base_url, "http://localhost:11434")

        captured: dict[str, object] = {}

        def fake_post(url, headers, payload, timeout=120):
            captured["url"] = url
            captured["payload"] = payload
            return {
                "message": {"role": "assistant", "content": "ok"},
                "prompt_eval_count": 100,
                "eval_count": 10,
            }

        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "find_experiments", "arguments": '{"atlas_tag": "Insula"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "find_experiments", "content": '{"experiment_count": 21}'},
        ]
        with unittest_mock.patch("contrast_assistant.llm._post_json", side_effect=fake_post):
            resp = client.complete(messages, [])

        self.assertEqual(captured["url"], "http://localhost:11434/api/chat")
        payload = captured["payload"]
        self.assertEqual(payload["options"]["num_ctx"], 16384)
        # Assistant tool_call arguments should be deserialized dicts for Ollama /api/chat
        self.assertEqual(payload["messages"][2]["tool_calls"][0]["function"]["arguments"], {"atlas_tag": "Insula"})
        self.assertEqual(payload["messages"][3]["tool_name"], "find_experiments")
        self.assertEqual(resp.content, "ok")
        self.assertEqual(resp.usage["total_tokens"], 110)


if __name__ == "__main__":
    unittest.main()
