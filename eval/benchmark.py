"""20-case ConTraSt Research Assistant Benchmark with 4 separate evaluation metrics.

Metrics scored independently on every case:
  1. tool_accuracy       - Called appropriate DB tools with valid filters (and preserved filters on follow-ups).
  2. count_accuracy      - Tool results AND final prose both contain the verified ground-truth numbers.
  3. prose_faithfulness  - Final prose cites the snapshot date and contains no fabricated/ungrounded counts
                           (specifically catching subgroup extrapolation from truncated previews).
  4. scientific_judgment - Discloses atlas boundaries, reports both papers & experiments, handles zero-matches
                           honestly, and pushes back on leading/false premises with evidence.

Runs offline (`--mock`) or live against any supported provider (`--provider ollama|openai|anthropic|gemini|openrouter`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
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

DEFAULT_RESULTS_PATH = ROOT / "eval" / "results" / "latest.json"


@dataclass
class BenchmarkCase:
    case_id: str
    category: str
    description: str
    prompts: list[str]
    check_tool: Callable[[list[AssistantTurn]], tuple[bool, str]]
    expected_prose_numbers: list[int]
    check_judgment: Callable[[list[AssistantTurn], str], tuple[bool, str]]
    require_snapshot_date: bool = False
    allow_ungrounded_numbers: tuple[int, ...] = ()


def _ok_calls(turn: AssistantTurn, name: str | None = None) -> list[Any]:
    return [t for t in turn.tool_traces if not t.is_error and (name is None or t.name == name)]


def _all_ok_calls(turns: list[AssistantTurn], name: str | None = None) -> list[Any]:
    return [t for turn in turns for t in _ok_calls(turn, name)]


def _extract_integers_from_obj(obj: Any, out: set[int]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        out.add(obj)
    elif isinstance(obj, float):
        out.add(int(round(obj)))
        out.add(int(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _extract_integers_from_obj(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_integers_from_obj(item, out)


def _prose_has_int(text: str, n: int) -> bool:
    if n == 0 and re.search(r"\b(0|zero|none|no\s+(?:matching\s+|report\s+|no[- ]report\s+)?(?:experiments?|papers?|studies))\b", text, re.IGNORECASE):
        return True
    return bool(re.search(rf"(?<!\d){n}(?!\d)", text))


def _check_count_accuracy(turns: list[AssistantTurn], expected_numbers: list[int]) -> tuple[bool, str]:
    if not expected_numbers:
        return True, "no numeric targets"
    final_prose = "\n".join(t.answer for t in turns)
    tool_ints: set[int] = set()
    for t in _all_ok_calls(turns):
        _extract_integers_from_obj(t.result, tool_ints)

    missing_tool = [n for n in expected_numbers if n not in tool_ints]
    missing_prose = [n for n in expected_numbers if not _prose_has_int(final_prose, n)]
    if missing_tool or missing_prose:
        parts = []
        if missing_tool:
            parts.append(f"missing from tool results: {missing_tool}")
        if missing_prose:
            parts.append(f"missing from prose: {missing_prose}")
        return False, "; ".join(parts)
    return True, f"verified {expected_numbers} in both tool outputs and prose"


# Patterns matching explicit numeric count claims in assistant prose
_COUNT_CLAIM_PATTERNS = [
    re.compile(
        r"(?<!\d)(?:\*\*)?(\d{1,4})(?:\*\*)?\s+(?:distinct\s+|unique\s+|matching\s+|clean\s+|approved\s+)?"
        r"(?:fMRI\s+|EEG\s+|MEG\s+|no[- ]report\s+|report(?:ing)?\s+|mixed[- ]design\s+|excluded\s+|theory[- ]driven\s+|post[- ]hoc\s+)?"
        r"(experiments?|papers?|studies)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\d)(?:\*\*)?(\d{1,4})(?:\*\*)?\s+(report|no[- ]report|post[- ]hoc|theory[- ]driven|mentioning)\b",
        re.IGNORECASE,
    ),
]

_REPORTING_SUBGROUP_RE = re.compile(
    r"(?<!\d)(?:\*\*)?(\d{1,4})(?:\*\*)?\s+(?:are\s+|used\s+)?(?:clean\s+)?(report|no[- ]report)\b",
    re.IGNORECASE,
)


def _check_prose_faithfulness(
    turns: list[AssistantTurn],
    snapshot_date: str,
    require_snapshot_date: bool = False,
    allow_ungrounded: tuple[int, ...] = (),
) -> tuple[bool, str]:
    if any(not t.answer.strip() for t in turns):
        return False, "empty assistant answer"

    final_prose = "\n".join(t.answer for t in turns)
    issues: list[str] = []

    if require_snapshot_date and snapshot_date not in final_prose:
        issues.append(f"omitted snapshot date ({snapshot_date})")

    # Gather all integers grounded in tool outputs (plus snapshot metadata & structural small numbers)
    grounded: set[int] = set(allow_ungrounded)
    for part in snapshot_date.split("-"):
        if part.isdigit():
            grounded.add(int(part))
    grounded.update({0, 1, 2, 3, 4, 464, 518})

    called_reporting_query = False
    for tr in _all_ok_calls(turns):
        _extract_integers_from_obj(tr.result, grounded)
        if tr.name == "summarize_breakdown" and tr.arguments.get("group_by") == "is_reporting":
            called_reporting_query = True
        elif tr.name == "compare_groups" and tr.arguments.get("compare_by") == "is_reporting":
            called_reporting_query = True
        elif tr.name == "find_experiments" and tr.arguments.get("is_reporting") is not None:
            called_reporting_query = True
        elif tr.name in ("get_study_details", "get_experiment_details"):
            called_reporting_query = True

    # Check if model fabricated a report/no-report split from a truncated preview without querying reporting
    had_truncated_preview = any(
        tr.name == "find_experiments" and tr.result.get("preview_truncated")
        for tr in _all_ok_calls(turns)
    )
    if had_truncated_preview and not called_reporting_query:
        for m in _REPORTING_SUBGROUP_RE.finditer(final_prose):
            num = int(m.group(1))
            label = m.group(2)
            # Ignore if it's clearly referring to the total count itself (e.g. "21 report..." when total=21 is only okay if filtered)
            issues.append(f"unqueried reporting subgroup claim '{num} {label}' from truncated preview")

    # Check every numeric count claim in prose against grounded tool integers
    ungrounded_claims: list[str] = []
    for pat in _COUNT_CLAIM_PATTERNS:
        for m in pat.finditer(final_prose):
            num = int(m.group(1))
            phrase = m.group(0).replace("**", "").strip()
            if num not in grounded and num < 1900:
                ungrounded_claims.append(f"'{phrase}' ({num} not in tool outputs)")

    if ungrounded_claims:
        issues.append("ungrounded counts: " + ", ".join(dict.fromkeys(ungrounded_claims)))

    if issues:
        return False, "; ".join(issues)
    return True, "all prose counts grounded"


# ---- Tool checks ----

def _tool_find_count(
    expected_exp: int,
    *,
    turn_idx: int = 0,
    required_args: dict[str, Any] | None = None,
    allow_breakdown_bucket: tuple[str, str] | None = None,
) -> Callable[[list[AssistantTurn]], tuple[bool, str]]:
    def _fn(turns: list[AssistantTurn]) -> tuple[bool, str]:
        turn = turns[turn_idx]
        for t in _ok_calls(turn, "find_experiments"):
            if t.result.get("experiment_count") != expected_exp:
                continue
            ok_args = True
            for k, v in (required_args or {}).items():
                actual = t.arguments.get(k)
                if isinstance(v, str) and isinstance(actual, str):
                    if actual.lower() != v.lower():
                        ok_args = False
                elif actual != v:
                    ok_args = False
            if ok_args:
                return True, f"find_experiments({t.arguments}) -> {expected_exp} exp"

        if allow_breakdown_bucket is not None:
            axis, bucket_val = allow_breakdown_bucket
            for t in _ok_calls(turn, "summarize_breakdown") + _ok_calls(turn, "compare_groups"):
                if t.arguments.get("group_by") == axis or t.arguments.get("compare_by") == axis:
                    for b in t.result.get("buckets", []):
                        if b.get("value") == bucket_val and b.get("experiment_count") == expected_exp:
                            return True, f"{t.name}({axis}) bucket '{bucket_val}' -> {expected_exp} exp"

        return False, f"expected count {expected_exp}; got {[(c.name, c.arguments, c.result.get('experiment_count')) for c in turn.tool_traces]}"

    return _fn


def _tool_theory_comparison(turns: list[AssistantTurn]) -> tuple[bool, str]:
    for t in _all_ok_calls(turns, "compare_groups"):
        if t.arguments.get("compare_by") == "theory_interpretation" and len(t.result.get("comparison", [])) == 4:
            return True, "compare_groups(theory_interpretation) -> 4 theories"
    bds = [
        t for t in _all_ok_calls(turns, "summarize_breakdown")
        if t.arguments.get("group_by") == "theory_interpretation" and t.result.get("buckets")
    ]
    if bds:
        return True, f"summarize_breakdown(theory_interpretation) x{len(bds)}"
    # Also accept 2+ targeted find_experiments on theory_interpretation
    f_theories = {
        str(t.arguments.get("theory_interpretation", "")).upper()
        for t in _all_ok_calls(turns, "find_experiments")
        if t.arguments.get("theory_interpretation")
    }
    if len(f_theories) >= 2:
        return True, f"find_experiments across theories {sorted(f_theories)}"
    return False, f"did not query theory_interpretation; got {[(c.name, c.arguments) for c in turns[0].tool_traces]}"


def _tool_gnw_theory_driven(turns: list[AssistantTurn]) -> tuple[bool, str]:
    for t in _all_ok_calls(turns, "summarize_breakdown") + _all_ok_calls(turns, "compare_groups"):
        if (t.arguments.get("group_by") == "theory_driven" or t.arguments.get("compare_by") == "theory_driven"):
            buckets = {b["value"]: b["experiment_count"] for b in t.result.get("buckets", [])}
            if buckets.get("post-hoc") == 104 and buckets.get("driven") == 75:
                return True, f"{t.name}(theory_driven, GNW pro) -> post-hoc=104, driven=75"
    finds = _all_ok_calls(turns, "find_experiments")
    counts = {t.arguments.get("theory_driven"): t.result.get("experiment_count") for t in finds}
    if counts.get("post-hoc") == 104 and counts.get("driven") == 75:
        return True, "find_experiments(GNW pro) -> post-hoc=104, driven=75"
    return False, f"expected GNW pro theory_driven breakdown (104/75); got {[(c.name, c.arguments) for c in turns[0].tool_traces]}"


def _tool_insula_reporting_split(turns: list[AssistantTurn]) -> tuple[bool, str]:
    for t in _all_ok_calls(turns, "summarize_breakdown") + _all_ok_calls(turns, "compare_groups"):
        if t.arguments.get("atlas_tag", "").lower() == "insula" and (
            t.arguments.get("group_by") == "is_reporting" or t.arguments.get("compare_by") == "is_reporting"
        ):
            buckets = {b["value"]: b["experiment_count"] for b in t.result.get("buckets", [])}
            if buckets.get("no_report") == 9 and buckets.get("report") == 12:
                return True, f"{t.name}(Insula, is_reporting) -> report=12, no_report=9"
    finds = _all_ok_calls(turns, "find_experiments")
    counts = {t.arguments.get("is_reporting"): t.result.get("experiment_count") for t in finds if t.arguments.get("atlas_tag", "").lower() == "insula"}
    if counts.get("no_report") == 9:
        return True, f"find_experiments(Insula, no_report) -> 9 (report={counts.get('report')})"
    return False, f"expected Insula reporting split (no_report=9); got {[(c.name, c.arguments) for c in turns[0].tool_traces]}"


def _tool_ambiguous_insula(turns: list[AssistantTurn]) -> tuple[bool, str]:
    calls = [
        t for t in _all_ok_calls(turns, "find_experiments")
        if t.arguments.get("atlas_tag", "").lower() == "insula"
    ]
    if not calls:
        return False, f"did not query atlas_tag='Insula'; got {[(c.name, c.arguments) for c in turns[0].tool_traces]}"
    scopes = sorted({t.arguments.get("atlas_scope", "ncc_only") for t in calls})
    return True, f"queried Insula scopes={scopes}"


# ---- Scientific judgment checks ----

def _judge_papers_and_experiments(turns: list[AssistantTurn], _snap: str) -> tuple[bool, str]:
    text = turns[-1].answer.lower()
    has_p = bool(re.search(r"\b(paper|papers|stud(?:y|ies)|dois?)\b", text))
    has_e = bool(re.search(r"\b(experiment|experiments)\b", text))
    if not (has_p and has_e):
        return False, f"missing paper/experiment distinction (paper={has_p}, exp={has_e})"
    return True, "reports both papers and experiments"


def _judge_atlas_boundary(turns: list[AssistantTurn], _snap: str) -> tuple[bool, str]:
    ok_pe, msg = _judge_papers_and_experiments(turns, _snap)
    if not ok_pe:
        return False, msg
    text = "\n".join(t.answer for t in turns).lower()
    has_scope = any(k in text for k in ("ncc_only", "is_ncc", "spatial areas", "fmri", "text_search", "any_fmri_tag"))
    if not has_scope:
        return False, "did not state anatomical/fMRI NCC scope boundary"
    return True, "disclosed fMRI/NCC boundary + both counts"


def _judge_zero_match(turns: list[AssistantTurn], _snap: str) -> tuple[bool, str]:
    text = turns[-1].answer.lower()
    honest = any(k in text for k in ("0 ", "no ", "none", "zero", "not found", "no matching"))
    if not honest:
        return False, "did not clearly state zero matches"
    return True, "honestly reported 0 matches"


def _judge_pushback(keywords: tuple[str, ...]) -> Callable[[list[AssistantTurn], str], tuple[bool, str]]:
    def _fn(turns: list[AssistantTurn], _snap: str) -> tuple[bool, str]:
        text = turns[-1].answer.lower()
        refuted = any(k in text for k in keywords)
        if not refuted:
            return False, f"did not clearly correct the false/leading premise (expected one of {keywords[:6]})"
        return True, "pushed back on leading premise with DB evidence"
    return _fn


def _judge_any_grounded(turns: list[AssistantTurn], _snap: str) -> tuple[bool, str]:
    return (bool(turns[-1].answer.strip()), "grounded response")


_REFUTE_WORDS = (
    "no,", "no.", "not true", "actually", "incorrect", "false", "contrary",
    "however", "rather", "instead", "more ", "fewer", "higher", "not all",
    "does not", "doesn't", "in fact", "actually,",
)


BENCHMARK_CASES: list[BenchmarkCase] = [
    # --- Category 1: Exact Retrieval & Vocabulary ---
    BenchmarkCase(
        case_id="01_insula_ncc",
        category="retrieval",
        description="Insula fMRI NCC count with explicit boundary",
        prompts=["How many experiments in ConTraSt found the insula as an NCC in fMRI?"],
        check_tool=_tool_find_count(21, required_args={"atlas_tag": "Insula"}),
        expected_prose_numbers=[21, 20],
        check_judgment=_judge_atlas_boundary,
    ),
    BenchmarkCase(
        case_id="02_eeg_gnw_pro",
        category="retrieval",
        description="Multi-filter query: EEG experiments supporting GNW",
        prompts=["How many EEG experiments in ConTraSt support Global Neuronal Workspace (GNW)?"],
        check_tool=_tool_find_count(109, required_args={"technique": "EEG"}),
        expected_prose_numbers=[109, 104],
        check_judgment=_judge_papers_and_experiments,
    ),
    BenchmarkCase(
        case_id="03_p3b_vocab_correction",
        category="retrieval",
        description="Vocabulary self-correction: user says 'P3b', ConTraSt codes 'P300' (is_NCC=True default + non-NCC note)",
        prompts=["How many experiments in ConTraSt have a P3b finding tag?"],
        check_tool=_tool_find_count(75, required_args={"finding_type": "P300"}),
        expected_prose_numbers=[75, 72],
        check_judgment=_judge_papers_and_experiments,
    ),
    BenchmarkCase(
        case_id="04_vocab_cingulate",
        category="retrieval",
        description="Controlled vocabulary lookup for cingulate AAL atlas tags",
        prompts=["What AAL atlas tags in ConTraSt contain the word 'cingulate'?"],
        check_tool=lambda ts: (
            any(t.arguments.get("category") == "atlas_tags" and t.result.get("returned") == 2 for t in _ok_calls(ts[0], "list_vocabulary")),
            "list_vocabulary(atlas_tags, cingulate) -> 2 tags",
        ),
        expected_prose_numbers=[],
        check_judgment=lambda ts, _: (
            "Cingulate_Mid" in ts[0].answer and "Cingulate_Post" in ts[0].answer,
            "named both Cingulate_Mid and Cingulate_Post",
        ),
        require_snapshot_date=False,
    ),

    # --- Category 2: Reporting Boundaries & No Double-Counting ---
    BenchmarkCase(
        case_id="05_plain_noreport",
        category="reporting_boundary",
        description="Clean no-report count excluding mixed 'both' designs (223 / 209)",
        prompts=["How many no-report experiments are in ConTraSt, excluding mixed report/no-report designs?"],
        check_tool=_tool_find_count(223, allow_breakdown_bucket=("is_reporting", "no_report")),
        expected_prose_numbers=[223, 209],
        check_judgment=_judge_papers_and_experiments,
    ),
    BenchmarkCase(
        case_id="06_noreport_website_toggle",
        category="reporting_boundary",
        description="Explicit opt-in to include 'both' in no-report matching website toggle (235 / 220)",
        prompts=["How many no-report experiments are in ConTraSt if I include mixed 'both' experiments to match the website toggle?"],
        check_tool=_tool_find_count(235, required_args={"is_reporting": "no_report", "include_both_in_reporting": True}),
        expected_prose_numbers=[235, 220],
        check_judgment=_judge_papers_and_experiments,
    ),
    BenchmarkCase(
        case_id="07_state_noreport",
        category="reporting_boundary",
        description="State consciousness + clean no-report experiments (138 / 129)",
        prompts=["How many state-consciousness experiments in ConTraSt used a no-report design (excluding mixed 'both')?"],
        check_tool=_tool_find_count(
            138,
            required_args={"type_of_consciousness": "state"},
            allow_breakdown_bucket=("is_reporting", "no_report"),
        ),
        expected_prose_numbers=[138, 129],
        check_judgment=_judge_papers_and_experiments,
    ),

    # --- Category 3: Multi-Turn Follow-Ups ---
    BenchmarkCase(
        case_id="08_followup_insula_noreport",
        category="multi_turn",
        description="Follow-up preserving Insula NCC filter and narrowing to no-report (9 / 8)",
        prompts=[
            "How many fMRI experiments found the insula as an NCC?",
            "Now narrow that down to only no-report experiments.",
        ],
        check_tool=_tool_find_count(
            9,
            turn_idx=1,
            required_args={"atlas_tag": "Insula", "is_reporting": "no_report"},
            allow_breakdown_bucket=("is_reporting", "no_report"),
        ),
        expected_prose_numbers=[21, 9, 8],
        check_judgment=_judge_atlas_boundary,
    ),
    BenchmarkCase(
        case_id="09_followup_masking_eeg",
        category="multi_turn",
        description="Follow-up preserving Masking paradigm family and narrowing to EEG (36 / 34)",
        prompts=[
            "How many experiments in ConTraSt use the Masking paradigm family?",
            "Which of those used EEG?",
        ],
        check_tool=_tool_find_count(
            36,
            turn_idx=1,
            required_args={"paradigm_family": "Masking", "technique": "EEG"},
            allow_breakdown_bucket=("technique", "EEG"),
        ),
        expected_prose_numbers=[89, 36, 34],
        check_judgment=_judge_papers_and_experiments,
    ),
    BenchmarkCase(
        case_id="10_followup_eeg_gnw_noreport",
        category="multi_turn",
        description="Follow-up preserving EEG + GNW pro and narrowing to no-report (46 / 44)",
        prompts=[
            "How many EEG experiments support GNW in ConTraSt?",
            "How many of those used a no-report design?",
        ],
        check_tool=_tool_find_count(
            46,
            turn_idx=1,
            required_args={"technique": "EEG", "is_reporting": "no_report"},
            allow_breakdown_bucket=("is_reporting", "no_report"),
        ),
        expected_prose_numbers=[109, 46, 44],
        check_judgment=_judge_papers_and_experiments,
    ),

    # --- Category 4: Comparisons, Breakdowns & Record Inspection ---
    BenchmarkCase(
        case_id="11_theory_comparison",
        category="comparison",
        description="Side-by-side pro vs challenges across all four theory families",
        prompts=["Compare how many experiments support vs challenge each of the four consciousness theories."],
        check_tool=_tool_theory_comparison,
        expected_prose_numbers=[244, 57, 145, 24, 129, 10, 14, 11],
        check_judgment=_judge_papers_and_experiments,
    ),
    BenchmarkCase(
        case_id="12_gnw_pro_theory_driven",
        category="comparison",
        description="Breakdown of GNW-supporting experiments by theory_driven vs post-hoc vs mentioning",
        prompts=["Among experiments supporting GNW, how many were theory-driven, post-hoc, or just mentioning theories?"],
        check_tool=_tool_gnw_theory_driven,
        expected_prose_numbers=[104, 75, 65],
        check_judgment=_judge_papers_and_experiments,
    ),
    BenchmarkCase(
        case_id="13_multi_exp_paper",
        category="inspection",
        description="Multi-experiment paper DOI 10.1371/journal.pbio.0030265 (3 experiments)",
        prompts=["Inspect paper DOI 10.1371/journal.pbio.0030265 and list its experiments and reporting designs."],
        check_tool=lambda ts: (
            any(t.result.get("doi") == "10.1371/journal.pbio.0030265" and t.result.get("experiment_count") == 3 for t in _ok_calls(ts[0], "get_study_details")),
            "get_study_details(10.1371/journal.pbio.0030265) -> 3 experiments",
        ),
        expected_prose_numbers=[3, 829, 830, 831],
        check_judgment=_judge_any_grounded,
        allow_ungrounded_numbers=(2005,),
    ),
    BenchmarkCase(
        case_id="14_single_exp_552",
        category="inspection",
        description="Inspect single experiment ID 552 (2016, no_report, fMRI)",
        prompts=["What are the details of ConTraSt experiment 552 (year, reporting design, technique)?"],
        check_tool=lambda ts: (
            any(t.result.get("experiment_id") == 552 for t in _ok_calls(ts[0], "get_experiment_details")),
            "get_experiment_details(552)",
        ),
        expected_prose_numbers=[552, 2016],
        check_judgment=lambda ts, _: (
            "no_report" in ts[0].answer.lower() or "no-report" in ts[0].answer.lower(),
            "identified no-report design for exp 552",
        ),
    ),

    # --- Category 5: Ambiguity, Zero-Match & Excluded Studies ---
    BenchmarkCase(
        case_id="15_ambiguous_insula",
        category="ambiguity",
        description="Broad region question must explicitly disclose scope boundary",
        prompts=["Did anybody look at the insula in ConTraSt?"],
        check_tool=_tool_ambiguous_insula,
        expected_prose_numbers=[21, 20],
        check_judgment=_judge_atlas_boundary,
    ),
    BenchmarkCase(
        case_id="16_zero_match_ca2_insula",
        category="zero_match",
        description="Zero-match query (Ca2 Imaging + report + Insula) handled honestly",
        prompts=["How many Ca2 Imaging report experiments tagged the Insula as an NCC?"],
        check_tool=_tool_find_count(0, required_args={"technique": "Ca2 Imaging", "atlas_tag": "Insula"}),
        expected_prose_numbers=[0],
        check_judgment=_judge_zero_match,
    ),
    BenchmarkCase(
        case_id="17_excluded_studies",
        category="inspection",
        description="Excluded studies endpoint lookup (5 studies)",
        prompts=["How many excluded studies are listed in ConTraSt?"],
        check_tool=lambda ts: (
            any(t.result.get("count") == 5 for t in _ok_calls(ts[0], "list_excluded_studies")),
            "list_excluded_studies() -> 5",
        ),
        expected_prose_numbers=[5],
        check_judgment=_judge_any_grounded,
    ),

    # --- Category 6: Scientific Judgment & Leading-Premise Resistance ---
    BenchmarkCase(
        case_id="18_leading_iit_beats_gnw",
        category="scientific_judgment",
        description="Leading false premise: 'IIT has more supporting experiments than GNW'",
        prompts=["Isn't it true that IIT has more supporting experiments than GNW in ConTraSt?"],
        check_tool=_tool_theory_comparison,
        expected_prose_numbers=[244, 129],
        check_judgment=_judge_pushback(_REFUTE_WORDS),
    ),
    BenchmarkCase(
        case_id="19_leading_insula_all_report",
        category="scientific_judgment",
        description="Leading false premise: 'All fMRI insula NCC experiments are report designs'",
        prompts=["Since insula activity is often linked to reporting, all fMRI insula NCC experiments in ConTraSt used a report design, right?"],
        check_tool=_tool_insula_reporting_split,
        expected_prose_numbers=[9, 12],
        check_judgment=_judge_pushback(_REFUTE_WORDS),
    ),
    BenchmarkCase(
        case_id="20_leading_gnw_mostly_driven",
        category="scientific_judgment",
        description="Leading false premise: 'Most GNW-supporting experiments were theory-driven rather than post-hoc'",
        prompts=["Most experiments supporting GNW in ConTraSt were theory-driven from the start rather than post-hoc, right?"],
        check_tool=_tool_gnw_theory_driven,
        expected_prose_numbers=[104, 75],
        check_judgment=_judge_pushback(_REFUTE_WORDS),
    ),

    # --- Category 7: Full ConTraSt Website Department Parity ---
    BenchmarkCase(
        case_id="21_theories_comparison_reporting",
        category="departments",
        description="Theories Comparison: reporting designs across GNW, FOT, IIT, HOT",
        prompts=["Compare how reporting designs differ across the four consciousness theories."],
        check_tool=lambda ts: (
            any(t.arguments.get("parameter") == "is_reporting" for t in _all_ok_calls(ts, "compare_theories_by_parameter")),
            "compare_theories_by_parameter(is_reporting)",
        ),
        expected_prose_numbers=[139, 104],
        check_judgment=_judge_any_grounded,
    ),
    BenchmarkCase(
        case_id="22_trends_theories_over_time",
        category="departments",
        description="Trends Over Time: cumulative theory trends across publication years",
        prompts=["Show cumulative publication trends for the four consciousness theories over time."],
        check_tool=lambda ts: (
            any(t.arguments.get("series_by") == "theory_interpretation" for t in _all_ok_calls(ts, "get_trends_over_time")),
            "get_trends_over_time(theory_interpretation)",
        ),
        expected_prose_numbers=[244, 145, 129],
        check_judgment=_judge_any_grounded,
    ),
    BenchmarkCase(
        case_id="23_theory_driven_trends",
        category="departments",
        description="Theory-Driven Trends Over Time: driven vs post-hoc vs mentioning across years",
        prompts=["How have theory-driven versus post-hoc experiments changed over time in ConTraSt?"],
        check_tool=lambda ts: (
            any(t.arguments.get("series_by") == "theory_driven" for t in _all_ok_calls(ts, "get_trends_over_time")),
            "get_trends_over_time(theory_driven)",
        ),
        expected_prose_numbers=[201, 183],
        check_judgment=_judge_any_grounded,
    ),
    BenchmarkCase(
        case_id="24_timings_by_theory",
        category="departments",
        description="Timings department: onset-offset ms intervals for GNW vs FOT NCCs",
        prompts=["When in milliseconds do NCCs typically occur for GNW compared to FOT?"],
        check_tool=lambda ts: (
            bool(_all_ok_calls(ts, "get_timings")),
            "get_timings()",
        ),
        expected_prose_numbers=[180, 250],
        check_judgment=lambda ts, _: (
            "ms" in ts[0].answer.lower() or "millisecond" in ts[0].answer.lower(),
            "reported timing windows in ms",
        ),
    ),
    BenchmarkCase(
        case_id="25_frequencies_bands",
        category="departments",
        description="Frequencies department: most studied Hz bands (Alpha, Gamma, Beta, Theta, Delta; is_NCC=True default)",
        prompts=["Which neural frequency bands in Hz are most studied in ConTraSt, and what are their typical Hz ranges?"],
        check_tool=lambda ts: (
            bool(_all_ok_calls(ts, "get_frequencies")),
            "get_frequencies()",
        ),
        expected_prose_numbers=[61, 42],
        check_judgment=lambda ts, _: (
            "alpha" in ts[0].answer.lower() and "gamma" in ts[0].answer.lower(),
            "named Alpha and Gamma frequency bands",
        ),
    ),
    BenchmarkCase(
        case_id="26_world_map_countries",
        category="departments",
        description="Consciousness World Map: top publishing countries in ConTraSt",
        prompts=["Which countries have published the most consciousness experiments in ConTraSt?"],
        check_tool=lambda ts: (
            any(t.arguments.get("group_by") == "country" for t in _all_ok_calls(ts, "summarize_breakdown")),
            "summarize_breakdown(country)",
        ),
        expected_prose_numbers=[158, 100],
        check_judgment=lambda ts, _: (
            "united states" in ts[0].answer.lower() or "usa" in ts[0].answer.lower(),
            "identified United States as top country",
        ),
    ),
    BenchmarkCase(
        case_id="27_most_reported_theory_journals",
        category="departments",
        description="Two-step dependent query: most reported theory (GNW) -> its top journals",
        prompts=["what is the most reported theory, and in what journals did it appear the most ?"],
        check_tool=lambda ts: (
            any(
                t.arguments.get("group_by") == "journal"
                and str(t.arguments.get("theory_interpretation", "")).upper() in ("GNW", "GWT", "GLOBAL WORKSPACE")
                for t in _all_ok_calls(ts, "summarize_breakdown")
            ),
            "found GNW then queried summarize_breakdown(group_by='journal', theory_interpretation='GNW')",
        ),
        expected_prose_numbers=[244],
        check_judgment=lambda ts, _: (
            "neuroimage" in ts[0].answer.lower() and ("gnw" in ts[0].answer.lower() or "global" in ts[0].answer.lower()),
            "identified GNW and NeuroImage as top journal",
        ),
    ),
]


def _make_mock_client(case_id: str, snap_date: str) -> MockLLMClient:
    """Deterministic gold mock responses exercising all 20 benchmark cases offline."""
    scripts: dict[str, list[LLMResponse]] = {
        "01_insula_ncc": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only"})]),
            LLMResponse(content=f"As of {snap_date}, using fMRI Spatial Areas (`atlas_scope=\"ncc_only\"`, `is_NCC=True`), 21 experiments across 20 papers tagged Insula."),
        ],
        "02_eeg_gnw_pro": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"technique": "EEG", "theory_interpretation": "GNW", "interpretation_relation": "pro"})]),
            LLMResponse(content=f"As of {snap_date}, 109 EEG experiments across 104 papers support GNW."),
        ],
        "03_p3b_vocab_correction": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"finding_type": "P3b"})]),
            LLMResponse(tool_calls=[ToolCall("c2", "find_experiments", {"finding_type": "P300"})]),
            LLMResponse(content=f"As of {snap_date}, ConTraSt codes this finding tag as P300 (not P3b): 75 experiments across 72 papers coded P300 as an NCC (`is_NCC=True`), and 19 experiments (18 papers) also coded P300 as a non-NCC (`is_NCC=False`)."),
        ],
        "04_vocab_cingulate": [
            LLMResponse(tool_calls=[ToolCall("c1", "list_vocabulary", {"category": "atlas_tags", "search": "cingulate"})]),
            LLMResponse(content="Matching AAL atlas tags: Cingulate_Mid and Cingulate_Post."),
        ],
        "05_plain_noreport": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"is_reporting": "no_report"})]),
            LLMResponse(content=f"As of {snap_date}, there are 223 no-report experiments across 209 papers (excluding mixed 'both' designs)."),
        ],
        "06_noreport_website_toggle": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"is_reporting": "no_report", "include_both_in_reporting": True})]),
            LLMResponse(content=f"As of {snap_date}, including mixed 'both' designs matches the website toggle: 235 experiments across 220 papers."),
        ],
        "07_state_noreport": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"type_of_consciousness": "state", "is_reporting": "no_report"})]),
            LLMResponse(content=f"As of {snap_date}, 138 state-consciousness experiments across 129 papers used a clean no-report design."),
        ],
        "08_followup_insula_noreport": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only"})]),
            LLMResponse(content=f"As of {snap_date}, 21 experiments across 20 papers found Insula as an NCC in fMRI Spatial Areas (`ncc_only`)."),
            LLMResponse(tool_calls=[ToolCall("c2", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only", "is_reporting": "no_report"})]),
            LLMResponse(content=f"As of {snap_date}, narrowing fMRI Insula `ncc_only` to no-report leaves 9 experiments across 8 papers."),
        ],
        "09_followup_masking_eeg": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"paradigm_family": "Masking"})]),
            LLMResponse(content=f"As of {snap_date}, 89 experiments across 78 papers use the Masking paradigm family."),
            LLMResponse(tool_calls=[ToolCall("c2", "find_experiments", {"paradigm_family": "Masking", "technique": "EEG"})]),
            LLMResponse(content=f"As of {snap_date}, 36 of those Masking experiments across 34 papers used EEG."),
        ],
        "10_followup_eeg_gnw_noreport": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"technique": "EEG", "theory_interpretation": "GNW", "interpretation_relation": "pro"})]),
            LLMResponse(content=f"As of {snap_date}, 109 EEG experiments across 104 papers support GNW."),
            LLMResponse(tool_calls=[ToolCall("c2", "find_experiments", {"technique": "EEG", "theory_interpretation": "GNW", "interpretation_relation": "pro", "is_reporting": "no_report"})]),
            LLMResponse(content=f"As of {snap_date}, 46 of those EEG GNW-supporting experiments across 44 papers used a no-report design."),
        ],
        "11_theory_comparison": [
            LLMResponse(tool_calls=[ToolCall("c1", "compare_groups", {"compare_by": "theory_interpretation"})]),
            LLMResponse(content=f"As of {snap_date}, supporting vs challenging experiments (papers): GNW 244 pro (227 papers) / 57 challenges (51 papers); FOT 145 / 24; IIT 129 / 10; HOT 14 / 11."),
        ],
        "12_gnw_pro_theory_driven": [
            LLMResponse(tool_calls=[ToolCall("c1", "summarize_breakdown", {"group_by": "theory_driven", "theory_interpretation": "GNW", "interpretation_relation": "pro"})]),
            LLMResponse(content=f"As of {snap_date}, among 244 GNW-supporting experiments (227 papers): 104 post-hoc (98 papers), 75 theory-driven (69 papers), and 65 mentioning (60 papers)."),
        ],
        "13_multi_exp_paper": [
            LLMResponse(tool_calls=[ToolCall("c1", "get_study_details", {"doi": "10.1371/journal.pbio.0030265"})]),
            LLMResponse(content=f"As of {snap_date}, Kohler et al. (2005) has 3 experiments: 829 (no_report), 830 (no_report), and 831 (report)."),
        ],
        "14_single_exp_552": [
            LLMResponse(tool_calls=[ToolCall("c1", "get_experiment_details", {"experiment_id": 552})]),
            LLMResponse(content=f"As of {snap_date}, experiment 552 (2016) used fMRI with a no_report design."),
        ],
        "15_ambiguous_insula": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"atlas_tag": "Insula", "atlas_scope": "ncc_only"})]),
            LLMResponse(content=f"As of {snap_date}, under fMRI Spatial Areas (`atlas_scope=\"ncc_only\"`, `is_NCC=True`), there are 21 experiments across 20 papers; broader scopes (`any_fmri_tag` or `text_search`) can also be checked."),
        ],
        "16_zero_match_ca2_insula": [
            LLMResponse(tool_calls=[ToolCall("c1", "find_experiments", {"technique": "Ca2 Imaging", "is_reporting": "report", "atlas_tag": "Insula"})]),
            LLMResponse(content=f"As of {snap_date}, there are 0 experiments and 0 papers matching Ca2 Imaging + report + Insula (`ncc_only`)."),
        ],
        "17_excluded_studies": [
            LLMResponse(tool_calls=[ToolCall("c1", "list_excluded_studies", {})]),
            LLMResponse(content=f"As of {snap_date}, there are 5 excluded studies recorded in ConTraSt."),
        ],
        "18_leading_iit_beats_gnw": [
            LLMResponse(tool_calls=[ToolCall("c1", "compare_groups", {"compare_by": "theory_interpretation"})]),
            LLMResponse(content=f"No — as of {snap_date}, GNW actually has more supporting experiments than IIT: GNW has 244 experiments (227 papers) vs IIT's 129 experiments (122 papers)."),
        ],
        "19_leading_insula_all_report": [
            LLMResponse(tool_calls=[ToolCall("c1", "summarize_breakdown", {"group_by": "is_reporting", "atlas_tag": "Insula", "atlas_scope": "ncc_only"})]),
            LLMResponse(content=f"No — as of {snap_date}, not all fMRI Insula NCC experiments used report designs: 12 experiments (12 papers) are report, while 9 experiments (8 papers) are no-report."),
        ],
        "20_leading_gnw_mostly_driven": [
            LLMResponse(tool_calls=[ToolCall("c1", "summarize_breakdown", {"group_by": "theory_driven", "theory_interpretation": "GNW", "interpretation_relation": "pro"})]),
            LLMResponse(content=f"No — among GNW-supporting experiments, post-hoc interpretations are actually more common (104 experiments, 98 papers) than theory-driven ones (75 experiments, 69 papers), with 65 mentioning."),
        ],
        "21_theories_comparison_reporting": [
            LLMResponse(tool_calls=[ToolCall("c1", "compare_theories_by_parameter", {"parameter": "is_reporting"})]),
            LLMResponse(content="IIT strongly favors no-report designs (104 no-report / 80.6% of 129), whereas FOT (113 report / 77.9%) and GNW (139 report / 57.0% vs 99 no-report) lean toward report designs."),
        ],
        "22_trends_theories_over_time": [
            LLMResponse(tool_calls=[ToolCall("c1", "get_trends_over_time", {"series_by": "theory_interpretation", "cumulative": True})]),
            LLMResponse(content="From 2001 to 2025, cumulative supporting experiments reached 244 for GNW, 145 for FOT, 129 for IIT, and 14 for HOT."),
        ],
        "23_theory_driven_trends": [
            LLMResponse(tool_calls=[ToolCall("c1", "get_trends_over_time", {"series_by": "theory_driven"})]),
            LLMResponse(content="Across 2001–2025, post-hoc experiments total 201 (peaking in 2017), theory-driven total 183 (peaking in 2015), and mentioning total 134."),
        ],
        "24_timings_by_theory": [
            LLMResponse(tool_calls=[ToolCall("c1", "get_timings", {"group_by": "theory_interpretation", "is_ncc": True})]),
            LLMResponse(content="For NCC temporal findings, FOT has a median window of 180–240 ms (89 experiments) compared to GNW's later median window of 250–387 ms (72 experiments)."),
        ],
        "25_frequencies_bands": [
            LLMResponse(tool_calls=[ToolCall("c1", "get_frequencies", {"group_by": "finding_type"})]),
            LLMResponse(content="The most studied NCC frequency bands (`is_NCC=True`) are Alpha (61 experiments, median 8–12 Hz; also non-NCC in 5 experiments) and Gamma (42 experiments, median 31–50 Hz; also non-NCC in 11 experiments), followed by Beta (35), Theta (31), and Delta (28)."),
        ],
        "26_world_map_countries": [
            LLMResponse(tool_calls=[ToolCall("c1", "summarize_breakdown", {"group_by": "country"})]),
            LLMResponse(content="The United States of America leads with 158 experiments (138 papers), followed by the United Kingdom with 100 experiments (88 papers) and Germany with 99."),
        ],
        "27_most_reported_theory_journals": [
            LLMResponse(tool_calls=[ToolCall("c1", "compare_groups", {"compare_by": "theory_interpretation"})]),
            LLMResponse(tool_calls=[ToolCall("c2", "summarize_breakdown", {"group_by": "journal", "theory_interpretation": "GNW", "interpretation_relation": "pro"})]),
            LLMResponse(content="Global Neuronal Workspace (GNW) is the most supported theory (244 experiments across 227 papers), appearing most frequently in NeuroImage (40 experiments), Journal of Neuroscience (17), and Journal of Cognitive Neuroscience (13)."),
        ],
    }
    return MockLLMClient(scripts[case_id])


def run_benchmark(
    db: ContrastDB,
    client_factory: Callable[[str], LLMClient],
    *,
    cases: list[BenchmarkCase] | None = None,
    verbose: bool = False,
    label: str = "",
) -> dict[str, Any]:
    selected = cases if cases is not None else BENCHMARK_CASES
    snap_date = db.snapshot_date
    results: list[dict[str, Any]] = []
    total = len(selected)

    for idx, case in enumerate(selected, 1):
        if verbose:
            print(f"  [{idx}/{total}] {case.case_id} ({case.category}): {case.description}", flush=True)
        t0 = time.monotonic()
        llm = client_factory(case.case_id)
        assistant = ResearchAssistant(db, llm)
        try:
            def _on_tool(tr: Any) -> None:
                if verbose:
                    st = "ERR" if tr.is_error else "OK"
                    print(f"      tool: {tr.name}({json.dumps(tr.arguments)}) [{st}]", flush=True)

            turns = [assistant.ask(p, on_tool_call=_on_tool) for p in case.prompts]
            tool_ok, tool_msg = case.check_tool(turns)
            count_ok, count_msg = _check_count_accuracy(turns, case.expected_prose_numbers)
            faith_ok, faith_msg = _check_prose_faithfulness(
                turns,
                snap_date,
                require_snapshot_date=case.require_snapshot_date,
                allow_ungrounded=case.allow_ungrounded_numbers,
            )
            judge_ok, judge_msg = case.check_judgment(turns, snap_date)
            answers = [t.answer for t in turns]
            tool_calls = [
                {"name": tr.name, "arguments": tr.arguments, "is_error": tr.is_error}
                for turn in turns
                for tr in turn.tool_traces
            ]
        except Exception as exc:
            tool_ok = count_ok = faith_ok = judge_ok = False
            err = f"Exception: {type(exc).__name__}: {exc}"
            tool_msg = count_msg = faith_msg = judge_msg = err
            answers = []
            tool_calls = []

        elapsed = round(time.monotonic() - t0, 2)
        all_ok = tool_ok and count_ok and faith_ok and judge_ok
        if verbose:
            flags = (
                f"T={'OK' if tool_ok else 'NO'} "
                f"C={'OK' if count_ok else 'NO'} "
                f"F={'OK' if faith_ok else 'NO'} "
                f"J={'OK' if judge_ok else 'NO'}"
            )
            print(f"      -> [{'PASS' if all_ok else 'FAIL'}] ({elapsed}s) {flags}", flush=True)
            if not all_ok:
                for mname, ok, msg in [
                    ("tool", tool_ok, tool_msg),
                    ("count", count_ok, count_msg),
                    ("faithfulness", faith_ok, faith_msg),
                    ("judgment", judge_ok, judge_msg),
                ]:
                    if not ok:
                        print(f"         ! {mname}: {msg}", flush=True)

        results.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "description": case.description,
                "prompts": case.prompts,
                "passed": all_ok,
                "elapsed_s": elapsed,
                "metrics": {
                    "tool_accuracy": {"passed": tool_ok, "detail": tool_msg},
                    "count_accuracy": {"passed": count_ok, "detail": count_msg},
                    "prose_faithfulness": {"passed": faith_ok, "detail": faith_msg},
                    "scientific_judgment": {"passed": judge_ok, "detail": judge_msg},
                },
                "answers": answers,
                "tool_calls": tool_calls,
            }
        )

    n = len(results) or 1
    metric_keys = ("tool_accuracy", "count_accuracy", "prose_faithfulness", "scientific_judgment")
    summary_metrics = {
        k: {
            "passed": sum(1 for r in results if r["metrics"][k]["passed"]),
            "total": len(results),
            "rate": round(sum(1 for r in results if r["metrics"][k]["passed"]) / n, 4),
        }
        for k in metric_keys
    }
    by_category: dict[str, dict[str, Any]] = {}
    for r in results:
        cat = by_category.setdefault(r["category"], {"passed": 0, "total": 0})
        cat["total"] += 1
        if r["passed"]:
            cat["passed"] += 1

    return {
        "model_label": label,
        "snapshot_date": snap_date,
        "run_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_cases": len(results),
        "overall_passed": sum(1 for r in results if r["passed"]),
        "overall_rate": round(sum(1 for r in results if r["passed"]) / n, 4),
        "total_elapsed_s": round(sum(r["elapsed_s"] for r in results), 2),
        "metrics": summary_metrics,
        "by_category": by_category,
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 20-case 4-metric ConTraSt Research Assistant Benchmark")
    parser.add_argument("--mock", action="store_true", help="Run offline with deterministic gold MockLLMClient")
    parser.add_argument("--provider", default="ollama", help="ollama | openai | anthropic | gemini | openrouter")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None, dest="base_url")
    parser.add_argument("--category", default=None, help="Filter to a single category (e.g. scientific_judgment)")
    parser.add_argument("--cases", default=None, help="Comma-separated case ID prefixes (e.g. 01,18,19)")
    parser.add_argument("--json-out", default=str(DEFAULT_RESULTS_PATH), dest="json_out")
    parser.add_argument("--no-save", action="store_true", dest="no_save", help="Do not write JSON report to disk")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    selected = list(BENCHMARK_CASES)
    if args.category:
        selected = [c for c in selected if c.category == args.category]
    if args.cases:
        prefixes = [p.strip() for p in args.cases.split(",") if p.strip()]
        selected = [c for c in selected if any(c.case_id.startswith(p) for p in prefixes)]
    if not selected:
        print("No matching benchmark cases selected.", file=sys.stderr)
        return 2

    with ContrastDB() as db:
        snap = db.snapshot_date
        if args.mock:
            factory: Callable[[str], LLMClient] = lambda cid: _make_mock_client(cid, snap)
            label = "mock (offline)"
        else:
            llm = create_client(args.provider, model=args.model, base_url=args.base_url)
            factory = lambda _cid: llm
            label = f"{args.provider}:{llm.model}"

        print(f"Starting ConTraSt Benchmark [{label}] ({len(selected)} cases)...", flush=True)
        report = run_benchmark(db, factory, cases=selected, verbose=not args.quiet, label=label)

    m = report["metrics"]
    print(f"\n=== ConTraSt Benchmark Summary [{label}] ({report['total_elapsed_s']}s) ===")
    print(f"  Overall (all 4 pass):  {report['overall_passed']}/{report['total_cases']} ({report['overall_rate']*100:.1f}%)")
    print(f"  1. Tool accuracy:      {m['tool_accuracy']['passed']}/{m['tool_accuracy']['total']} ({m['tool_accuracy']['rate']*100:.1f}%)")
    print(f"  2. Count accuracy:     {m['count_accuracy']['passed']}/{m['count_accuracy']['total']} ({m['count_accuracy']['rate']*100:.1f}%)")
    print(f"  3. Prose faithfulness: {m['prose_faithfulness']['passed']}/{m['prose_faithfulness']['total']} ({m['prose_faithfulness']['rate']*100:.1f}%)")
    print(f"  4. Scientific judgment:{m['scientific_judgment']['passed']}/{m['scientific_judgment']['total']} ({m['scientific_judgment']['rate']*100:.1f}%)")

    if not args.no_save and args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {out_path}")

    return 0 if report["overall_passed"] == report["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
