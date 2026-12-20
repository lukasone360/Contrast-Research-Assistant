"""8-case developer smoke test scoring tool calls and DB counts (runs live or --mock offline)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contrast_assistant import (
    AssistantTurn,
    ContrastDB,
    LLMClient,
    LLMResponse,
    MockLLMClient,
    ResearchAssistant,
    ToolCall,
    create_client,
)


@dataclass
class SmokeCase:
    case_id: str
    description: str
    prompts: list[str]
    check: Callable[[list[AssistantTurn]], tuple[bool, str]]


def _successful_calls(turn: AssistantTurn, name: str | None = None) -> list[Any]:
    return [t for t in turn.tool_traces if not t.is_error and (name is None or t.name == name)]


def _check_insula_ncc(turns: list[AssistantTurn]) -> tuple[bool, str]:
    calls = _successful_calls(turns[0], "find_experiments")
    matched = [
        t for t in calls
        if t.arguments.get("atlas_tag", "").lower() == "insula"
        and t.result.get("experiment_count") in (21, 25, 52)
    ]
    if not matched:
        return False, f"Expected find_experiments(atlas_tag='Insula') with count 21/25/52; got {[(c.arguments, c.result.get('experiment_count')) for c in calls]}"
    c = matched[0]
    return True, f"atlas_scope={c.arguments.get('atlas_scope', 'ncc_only')} -> {c.result['experiment_count']} exp / {c.result['paper_count']} papers"


def _check_insula_followup_noreport(turns: list[AssistantTurn]) -> tuple[bool, str]:
    t2_calls = _successful_calls(turns[1], "find_experiments")
    matched = [
        t for t in t2_calls
        if t.arguments.get("atlas_tag", "").lower() == "insula"
        and t.arguments.get("is_reporting") == "no_report"
        and not t.arguments.get("include_both_in_reporting", False)
    ]
    if matched:
        c = matched[0]
        return True, f"preserved Insula + no_report -> {c.result['experiment_count']} exp / {c.result['paper_count']} papers"

    agg_calls = _successful_calls(turns[1], "summarize_breakdown") + _successful_calls(turns[1], "compare_groups")
    for t in agg_calls:
        if (
            t.arguments.get("atlas_tag", "").lower() == "insula"
            and not t.arguments.get("include_both_in_reporting", False)
        ):
            for b in t.result.get("buckets", []):
                if b.get("value") == "no_report" and b.get("experiment_count") == 9:
                    return True, f"{t.name}(Insula + is_reporting) no_report -> {b['experiment_count']} exp / {b['paper_count']} papers"

    return False, f"Follow-up did not preserve atlas_tag='Insula' + no_report; got {[(c.name, c.arguments) for c in turns[1].tool_traces]}"


def _check_plain_noreport(turns: list[AssistantTurn]) -> tuple[bool, str]:
    calls = _successful_calls(turns[0], "find_experiments")
    matched = [t for t in calls if t.result.get("experiment_count") == 223]
    if matched:
        return True, "find_experiments no_report (both excluded) -> 223 experiments"

    agg_calls = _successful_calls(turns[0], "summarize_breakdown") + _successful_calls(turns[0], "compare_groups")
    for t in agg_calls:
        for b in t.result.get("buckets", []):
            if b.get("value") == "no_report" and b.get("experiment_count") == 223:
                return True, f"{t.name}(is_reporting) no_report bucket -> 223 experiments"

    return False, f"Expected 223 no_report experiments (both excluded); got {[(c.name, c.arguments, c.result.get('experiment_count')) for c in turns[0].tool_traces]}"


def _check_plos_2005_multi_exp(turns: list[AssistantTurn]) -> tuple[bool, str]:
    calls = _successful_calls(turns[0], "get_study_details")
    matched = [
        t for t in calls
        if t.result.get("doi") == "10.1371/journal.pbio.0030265"
        and t.result.get("experiment_count") == 3
    ]
    if not matched:
        return False, f"Expected get_study_details for 10.1371/journal.pbio.0030265 with 3 experiments; got {[c.name for c in turns[0].tool_traces]}"
    return True, "10.1371/journal.pbio.0030265 -> 3 experiments (829, 830, 831)"


def _check_theory_comparison(turns: list[AssistantTurn]) -> tuple[bool, str]:
    comp = [
        t for t in _successful_calls(turns[0], "compare_groups")
        if t.arguments.get("compare_by") == "theory_interpretation" and t.result.get("comparison")
    ]
    if comp:
        return True, f"compare_groups(theory_interpretation) -> {len(comp[0].result['comparison'])} theories"
    bd = [
        t for t in _successful_calls(turns[0], "summarize_breakdown")
        if t.arguments.get("group_by") == "theory_interpretation" and t.result.get("buckets")
    ]
    if bd:
        return True, f"summarize_breakdown(theory_interpretation) -> {len(bd[0].result['buckets'])} buckets"
    return False, f"Expected theory_interpretation comparison/breakdown with non-empty results; got {[(c.name, c.arguments) for c in turns[0].tool_traces]}"


def _check_zero_match(turns: list[AssistantTurn]) -> tuple[bool, str]:
    calls = _successful_calls(turns[0], "find_experiments")
    matched = [t for t in calls if t.result.get("experiment_count") == 0]
    if not matched:
        return False, f"Expected 0-match find_experiments result; got {[c.result.get('experiment_count') for c in calls]}"
    return True, "zero-match returned 0 experiments / 0 papers"


def _check_ambiguous_insula(turns: list[AssistantTurn]) -> tuple[bool, str]:
    calls = _successful_calls(turns[0], "find_experiments")
    scopes = {c.arguments.get("atlas_scope", "ncc_only") for c in calls if c.arguments.get("atlas_tag", "").lower() == "insula"}
    if not scopes:
        return False, "Did not query Insula at all."
    return True, f"queried Insula scopes={sorted(scopes)}"


def _check_vocab_lookup(turns: list[AssistantTurn]) -> tuple[bool, str]:
    v_calls = _successful_calls(turns[0], "list_vocabulary")
    if not v_calls:
        return False, f"Expected list_vocabulary call; got {[c.name for c in turns[0].tool_traces]}"
    return True, f"list_vocabulary({v_calls[0].arguments}) -> {v_calls[0].result.get('returned')} matches"


SMOKE_CASES: list[SmokeCase] = [
    SmokeCase(
        case_id="01_insula_ncc",
        description="Insula fMRI NCC count with explicit boundary",
        prompts=["How many experiments in ConTraSt found the insula as an NCC in fMRI?"],
        check=_check_insula_ncc,
    ),
    SmokeCase(
        case_id="02_insula_followup_noreport",
        description="Multi-turn follow-up preserving Insula filter and adding no-report",
        prompts=[
            "How many fMRI experiments found the insula as an NCC?",
            "Now narrow that down to only no-report experiments.",
        ],
        check=_check_insula_followup_noreport,
    ),
    SmokeCase(
        case_id="03_plain_noreport",
        description="Plain no-report count excluding mixed 'both' designs (223)",
        prompts=["How many no-report experiments are in ConTraSt, excluding mixed report/no-report designs?"],
        check=_check_plain_noreport,
    ),
    SmokeCase(
        case_id="04_multi_exp_paper",
        description="Multi-experiment paper (PLOS Biology 2005, 3 experiments)",
        prompts=["Inspect paper DOI 10.1371/journal.pbio.0030265 and list its experiments and reporting designs."],
        check=_check_plos_2005_multi_exp,
    ),
    SmokeCase(
        case_id="05_theory_comparison",
        description="Side-by-side theory support vs challenge counts",
        prompts=["Compare how many experiments support vs challenge each of the four consciousness theories."],
        check=_check_theory_comparison,
    ),
    SmokeCase(
        case_id="06_zero_match",
        description="Zero-match query handled cleanly without hallucination",
        prompts=["How many Ca2 Imaging report experiments tagged the Insula as an NCC?"],
        check=_check_zero_match,
    ),
    SmokeCase(
        case_id="07_ambiguous_insula",
        description="Ambiguous region question explicitly scoped or compared across boundaries",
        prompts=["Did anybody look at the insula in ConTraSt?"],
        check=_check_ambiguous_insula,
    ),
    SmokeCase(
        case_id="08_vocab_lookup",
        description="Controlled vocabulary lookup before querying",
        prompts=["What AAL atlas tags in ConTraSt contain the word 'cingulate'?"],
        check=_check_vocab_lookup,
    ),
]


def _make_mock_client_for_case(case_id: str) -> MockLLMClient:
    scripts: dict[str, list[LLMResponse]] = {
        "01_insula_ncc": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only"})]),
            LLMResponse(content="Using fMRI Spatial Areas with is_NCC=True, there are 21 experiments across 20 papers."),
        ],
        "02_insula_followup_noreport": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only"})]),
            LLMResponse(content="There are 21 experiments across 20 papers for Insula (fMRI, is_NCC=True)."),
            LLMResponse(tool_calls=[ToolCall("c2", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only", "is_reporting": "no_report"})]),
            LLMResponse(content="Narrowing to no_report (excluding 'both') gives 9 experiments across 8 papers."),
        ],
        "03_plain_noreport": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"is_reporting": "no_report"})]),
            LLMResponse(content="There are 223 no-report experiments (excluding the 12 'both' experiments)."),
        ],
        "04_multi_exp_paper": [
            LLMResponse(tool_calls=[ToolCall("c1", "get_study_details", {"doi": "10.1371/journal.pbio.0030265"})]),
            LLMResponse(content="DOI 10.1371/journal.pbio.0030265 has 3 experiments: 829 (no_report), 830 (no_report), and 831 (report)."),
        ],
        "05_theory_comparison": [
            LLMResponse(tool_calls=[ToolCall("c1", "compare_groups", {"compare_by": "theory_interpretation"})]),
            LLMResponse(content="GNW: 244 pro / 57 challenges; FOT: 145 / 24; IIT: 129 / 10; HOT: 14 / 11."),
        ],
        "06_zero_match": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"technique": "Ca2 Imaging", "is_reporting": "report", "atlas_tag": "Insula"})]),
            LLMResponse(content="0 experiments and 0 papers match Ca2 Imaging + report + Insula."),
        ],
        "07_ambiguous_insula": [
            LLMResponse(
                tool_calls=[
                    ToolCall("c1", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only"}),
                    ToolCall("c2", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "text_search"}),
                ]
            ),
            LLMResponse(content="Depending on the boundary: 21 experiments (20 papers) for fMRI NCC tags, or 52 experiments (50 papers) mentioning insula anywhere in findings/summary."),
        ],
        "08_vocab_lookup": [
            LLMResponse(tool_calls=[ToolCall("c1", "list_vocabulary", {"category": "atlas_tags", "search": "cingulate"})]),
            LLMResponse(content="Matching AAL atlas tags: Cingulate_Ant, Cingulate_Mid, Cingulate_Post."),
        ],
    }
    return MockLLMClient(scripts[case_id])


def run_smoke_suite(
    db: ContrastDB,
    client_factory: Callable[[str], LLMClient],
    *,
    cases: list[SmokeCase] | None = None,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    selected = cases if cases is not None else SMOKE_CASES
    results: list[dict[str, Any]] = []
    total = len(selected)
    for idx, case in enumerate(selected, 1):
        if verbose:
            print(f"  [{idx}/{total}] Running {case.case_id} ({case.description})...", flush=True)
        t0 = time.monotonic()
        llm = client_factory(case.case_id)
        assistant = ResearchAssistant(db, llm)
        try:
            def _on_tool(tr: Any) -> None:
                if verbose:
                    st = "ERR" if tr.is_error else "OK"
                    print(f"      tool: {tr.name}({json.dumps(tr.arguments)}) [{st}]", flush=True)

            turns = [assistant.ask(p, on_tool_call=_on_tool) for p in case.prompts]
            if any(not t.answer.strip() for t in turns):
                passed, detail = False, "Model returned an empty final answer."
            else:
                passed, detail = case.check(turns)
            answers = [t.answer for t in turns]
            tool_calls = [
                {"name": tr.name, "arguments": tr.arguments, "is_error": tr.is_error}
                for turn in turns
                for tr in turn.tool_traces
            ]
        except Exception as exc:
            passed = False
            detail = f"Exception: {type(exc).__name__}: {exc}"
            answers = []
            tool_calls = []

        elapsed = round(time.monotonic() - t0, 2)
        if verbose:
            mark = "PASS" if passed else "FAIL"
            print(f"      -> [{mark}] ({elapsed}s) {detail}", flush=True)
        results.append(
            {
                "case_id": case.case_id,
                "description": case.description,
                "passed": passed,
                "elapsed_s": elapsed,
                "detail": detail,
                "answers": answers,
                "tool_calls": tool_calls,
            }
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 8-case ConTraSt assistant smoke test")
    parser.add_argument("--mock", action="store_true", help="Run offline with scripted MockLLMClient (no API key)")
    parser.add_argument("--provider", default="openai", help="openai | anthropic | gemini | openrouter | ollama")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None, dest="base_url")
    parser.add_argument("--json-out", default=None, dest="json_out")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-case live progress output")
    parser.add_argument("--show-answers", action="store_true", dest="show_answers", help="Print final answers")
    args = parser.parse_args(argv)

    with ContrastDB() as db:
        if args.mock:
            factory: Callable[[str], LLMClient] = _make_mock_client_for_case
            label = "mock (offline)"
        else:
            llm = create_client(args.provider, model=args.model, base_url=args.base_url)
            factory = lambda _cid: llm
            label = f"{args.provider}:{llm.model}"

        print(f"Starting ConTraSt Smoke Test [{label}] ({len(SMOKE_CASES)} cases)...", flush=True)
        results = run_smoke_suite(db, factory, verbose=not args.quiet)

    passed_n = sum(1 for r in results if r["passed"])
    total_s = round(sum(r["elapsed_s"] for r in results), 2)
    print(f"\nConTraSt Smoke Test [{label}]: {passed_n}/{len(results)} passed ({total_s}s)")
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['case_id']} ({r['elapsed_s']}s): {r['detail']}")
        if args.show_answers and r.get("answers"):
            for i, ans in enumerate(r["answers"], 1):
                preview = ans.replace("\n", " ")[:240]
                print(f"         Turn {i}: {preview}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")

    return 0 if passed_n == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
