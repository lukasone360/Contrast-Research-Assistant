"""Offline unit tests for the Phase 2 LLM wrapper, system prompt anchoring, validation retry, and smoke suite."""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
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
from contrast_assistant.charts import build_visual_payload
from contrast_assistant.web import WebAppState, make_handler
from eval.benchmark import _check_prose_faithfulness, _make_mock_client, run_benchmark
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
        self.assertEqual(len(res["experiments_preview"]), 5)
        self.assertTrue(res["preview_truncated"])
        self.assertIn("preview_note", res)

        # Misusing driven_by_theory + interpretation_relation should return a guiding validation error
        err_res, is_err2 = disp.execute("find_experiments", {"driven_by_theory": "GNW", "interpretation_relation": "pro"})
        self.assertTrue(is_err2)
        self.assertEqual(err_res["error"], "validation_error")
        self.assertIn("theory_interpretation", err_res["suggestions"][0])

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

    def test_20_case_benchmark_offline_and_faithfulness_catcher(self) -> None:
        snap = self.db.snapshot_date
        report = run_benchmark(self.db, lambda cid: _make_mock_client(cid, snap), label="mock")
        self.assertEqual(report["total_cases"], 26)
        self.assertEqual(report["overall_passed"], 26)

        # Verify visual payload builders for all new department chart types
        disp = ToolDispatcher(self.db)
        from contrast_assistant import ToolTrace
        for tool_name, targs, expected_type in [
            ("compare_theories_by_parameter", {"parameter": "is_reporting"}, "theory_matrix"),
            ("get_trends_over_time", {"series_by": "theory_interpretation", "cumulative": True}, "multi_line"),
            ("get_timings", {"group_by": "theory_interpretation", "is_ncc": True}, "interval_range"),
            ("get_frequencies", {"group_by": "finding_type"}, "interval_range"),
            ("summarize_breakdown", {"group_by": "country"}, "world_map"),
            ("summarize_breakdown", {"group_by": "is_reporting", "chart_style": "pie"}, "bar"),
        ]:
            res, err = disp.execute(tool_name, targs)
            self.assertFalse(err)
            vis = build_visual_payload(self.db, [ToolTrace(tool_name, targs, res, err)])
            self.assertIsNotNone(vis["hero"])
            self.assertEqual(vis["chart"]["type"], expected_type)

        # Verify prose_faithfulness catches fabricated subgroup split from truncated preview
        bad_mock = MockLLMClient(
            [
                LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only"})]),
                LLMResponse(content=f"As of {snap}, there are 21 experiments across 20 papers (11 report, 10 no-report)."),
            ]
        )
        asst = ResearchAssistant(self.db, bad_mock)
        turn = asst.ask("How many fMRI insula NCC experiments?")
        ok, msg = _check_prose_faithfulness([turn], snap)
        self.assertFalse(ok)
        self.assertIn("11 report", msg)

    def test_web_ui_endpoints_and_sse_chat(self) -> None:
        mock = MockLLMClient(
            [
                LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only"})]),
                LLMResponse(content=f"As of {self.db.snapshot_date}, 21 experiments across 20 papers."),
            ]
        )
        state = WebAppState(self.db, mock, provider="mock")
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
                self.assertEqual(r.status, 200)
                body = r.read()
                self.assertIn(b"Contra", body)
                self.assertIn(b"IBM Plex Sans", body)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info") as r:
                info = json.loads(r.read().decode("utf-8"))
                self.assertEqual(info["snapshot"]["experiment_count"], 518)
                self.assertEqual(info["provider"], "mock")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps({"session_id": "t1", "message": "Insula NCC?"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                sse = r.read().decode("utf-8")
                self.assertIn("event: tool", sse)
                self.assertIn("event: answer", sse)
                self.assertIn('"hero":', sse)
                self.assertIn('"chart":', sse)
                self.assertIn("21 experiments", sse)

            # Verify chart builder produces both clean (8) and website-toggle (9) bars for Faces+Content+No-Report
            disp = ToolDispatcher(self.db)
            args = {"stimulus_category": "Faces", "type_of_consciousness": "content", "is_reporting": "no_report"}
            res, err = disp.execute("find_experiments", args)
            from contrast_assistant import ToolTrace
            vis = build_visual_payload(self.db, [ToolTrace("find_experiments", args, res, err)])
            self.assertEqual(vis["hero"]["experiment_count"], 8)
            self.assertTrue(vis["chart"]["has_website_toggle"])
            hl_clean = [i for i in vis["chart"]["items"] if i["highlighted"]][0]
            hl_web = [i for i in vis["chart"]["website_items"] if i["highlighted"]][0]
            self.assertEqual(hl_clean["experiments"], 8)
            self.assertEqual(hl_web["experiments"], 9)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/transcript?session_id=t1") as r:
                tr = json.loads(r.read().decode("utf-8"))
                self.assertEqual(len(tr["turns"]), 1)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
