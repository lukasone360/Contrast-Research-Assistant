"""Evaluate the ConTraSt Research Assistant against the 124-case live ConTraSt website gold set.

Reads `contrast_website_eval.json` (124 queries across all 12 website departments) and provides:
  1. Deterministic capability & semantic-alignment audit across all 124 cases (`--audit-only`).
  2. Live LLM evaluation scoring 4 independent dimensions + failure attribution:
       - tool_routing           : Called appropriate DB tool(s) for the department & question.
       - filter_mapping         : Mapped all user-specified filters (separating model omissions from schema gaps).
       - result_accuracy        : Tool outputs and final prose match key gold counts/rankings (tracking both
                                  exact website match and strict-DB semantic match for `both`/`is_NCC` deltas).
       - grounding_and_citations: All prose counts grounded in tool outputs; cited experiment IDs & DOIs verified
                                  against gold `result.experiment_ids` / `result.papers`; honest 0-match handling.

Supports `--stratified` (curated 24-case slice, 2 per department including both 0-match edge cases),
`--sample-per-dept N`, `--departments`, `--case-ids`, `--all`, and `--resume`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contrast_assistant import AssistantTurn, ContrastDB, ResearchAssistant, create_client

DEFAULT_DATASET_PATH = Path(
    "/Users/lucasshushol/.t3/scratch/2026-12-20-i-m-training-a-model-ef27c2e1/contrast_website_eval.json"
)
DEFAULT_OUT_PATH = ROOT / "eval" / "results" / "website_eval_latest.json"

# Curated 24-case stratified slice: 2 per department (1 core + 1 harder/edge case, including both 0-match cases)
STRATIFIED_CASE_IDS: list[str] = [
    "TSO-01", "TSO-06",
    "FQ-04", "FQ-14",
    "TC-03", "TC-04",
    "PDB-01", "PDB-03",
    "PDP-02", "PDP-06",
    "TOT-02", "TOT-08",
    "TD-01", "TD-03",
    "TM-02", "TM-05",
    "FR-03", "FR-10",
    "AF-01", "AF-05",
    "JN-02", "JN-05",
    "WM-02", "WM-06",
]

THEORY_MAP: dict[str, str] = {
    "global workspace": "GNW",
    "gwt": "GNW",
    "gnw": "GNW",
    "integrated information": "IIT",
    "iit": "IIT",
    "first order & predictive processing": "FOT",
    "first order": "FOT",
    "fot": "FOT",
    "rpt": "FOT",
    "higher order": "HOT",
    "hot": "HOT",
}

THEORY_TEXT_ALIASES: dict[str, tuple[str, ...]] = {
    "GNW": ("gnw", "gwt", "global workspace", "global neuronal workspace"),
    "IIT": ("iit", "integrated information"),
    "FOT": ("fot", "first-order", "first order", "predictive processing", "rpt", "recurrent"),
    "HOT": ("hot", "higher-order", "higher order"),
}

POI_TO_GROUP_BY: dict[str, str] = {
    "Finding tag": "finding_type",
    "Technique": "technique",
    "Paradigm family": "paradigm_family",
    "Task": "task",
    "Population": "sample_type",
    "Measure": "measure_type",
    "How was consciousness measured?": "consciousness_measure",
    "Reporting": "is_reporting",
    "Stimulus modality": "stimulus_modality",
    "Stimulus category": "stimulus_category",
    "Theory driven": "theory_driven",
}

REPORT_MAP = {
    "No-Report": "no_report",
    "Report": "report",
    "Both": "both",
}

TOC_MAP = {
    "Content": "content",
    "State": "state",
    "Both": "both",
}

TD_MAP = {
    "Driven": "driven",
    "driven": "driven",
    "Post Hoc": "post-hoc",
    "post-hoc": "post-hoc",
    "Mentioning": "mentioning",
    "mentioning": "mentioning",
}

INTERP_MAP = {
    "Supports": "pro",
    "Challenges": "challenges",
}

# Exact parameters currently exposed in contrast_assistant/tools.py
SUMMARIZE_EXPOSED_FILTERS = {
    "is_reporting", "include_both_in_reporting", "type_of_consciousness", "theory_driven",
    "theory_interpretation", "interpretation_relation", "technique", "paradigm_family",
    "task", "stimulus_modality", "stimulus_category", "sample_type", "consciousness_measure",
    "measure_type", "finding_family", "finding_type", "is_ncc", "min_experiments",
    "split_by_interpretation", "atlas_tag", "atlas_scope", "year_min", "year_max",
}
TREND_SERIES_EXPOSED = set(ContrastDB.TREND_SERIES_BY)
GROUP_BY_EXPOSED = set(ContrastDB.GROUP_BY_FIELDS)


def _norm_theory(val: str) -> str | None:
    return THEORY_MAP.get(val.strip().lower())


def _canonical_expected_filters(case: dict[str, Any]) -> dict[str, Any]:
    """Translate website_filters into canonical semantic filter expectations."""
    wf = case.get("query", {}).get("website_filters") or {}
    out: dict[str, Any] = {}

    rep = wf.get("report")
    if rep and rep != "No Filter":
        out["is_reporting"] = REPORT_MAP.get(rep, rep)

    toc = wf.get("type_of_consciousness")
    if toc and toc != "No Filter":
        out["type_of_consciousness"] = TOC_MAP.get(toc, toc)

    td = wf.get("theory_driven")
    if td and td != "No Filter":
        out["theory_driven"] = TD_MAP.get(td, td)

    interp = wf.get("interpretation")
    if interp and interp != "No Filter":
        out["interpretation_relation"] = INTERP_MAP.get(interp, interp)

    th = wf.get("theory_family") or wf.get("theories")
    if isinstance(th, str) and th not in ("ALL", "No Filter"):
        code = _norm_theory(th)
        if code:
            out["theory_interpretation"] = code
    elif isinstance(th, list):
        codes = [_norm_theory(x) for x in th if _norm_theory(x)]
        if 0 < len(codes) < 4:
            out["theory_interpretations"] = codes

    if wf.get("technique"):
        out["technique"] = wf["technique"]
    if wf.get("techniques") and isinstance(wf["techniques"], list):
        # Ignore default full list in TM-01 / FR-01
        if case["department"] == "Timings" and len(wf["techniques"]) >= 6:
            pass
        elif case["department"] == "Frequencies" and len(wf["techniques"]) >= 4:
            pass
        else:
            out["techniques"] = wf["techniques"]

    if wf.get("components") and wf["components"] != "all default":
        out["components"] = wf["components"]

    if wf.get("paradigm_family"):
        out["paradigm_family"] = wf["paradigm_family"]
    if wf.get("specific_finding"):
        out["finding_type"] = wf["specific_finding"]
    if wf.get("stimulus_modality"):
        out["stimulus_modality"] = wf["stimulus_modality"]
    if wf.get("stimulus_category"):
        out["stimulus_category"] = wf["stimulus_category"]
    if wf.get("task"):
        out["task"] = wf["task"]
    if wf.get("minimum_number_of_experiments"):
        out["min_experiments"] = int(wf["minimum_number_of_experiments"])

    poi = wf.get("parameter_of_interest")
    if poi:
        out["parameter_of_interest"] = POI_TO_GROUP_BY.get(poi, poi)

    return out


def audit_case_capability(case: dict[str, Any]) -> dict[str, Any]:
    """Deterministically audit whether current tools.py / query.py can fully answer a website gold case."""
    dept = case["department"]
    exp_f = _canonical_expected_filters(case)
    schema_gaps: list[str] = []
    semantic_notes: list[str] = []

    # Known website vs ContrastDB semantic differences
    if exp_f.get("is_reporting") in ("report", "no_report"):
        semantic_notes.append("website_includes_both_in_reporting")
    if exp_f.get("type_of_consciousness") in ("content", "state"):
        semantic_notes.append("website_includes_both_in_consciousness")
    if dept == "Journals":
        semantic_notes.append("local_db_canonicalizes_journal_aliases")
        if "theory_interpretation" not in exp_f:
            semantic_notes.append("website_filters_pro_interpretations_only")
    if dept == "Consciousness World Map" and "theory_interpretation" not in exp_f:
        semantic_notes.append("website_filters_pro_interpretations_only")
    if dept in ("Free Queries", "Theories Comparison", "Parameter Distribution Bar", "Parameter Distribution Pie", "Trends Over Time"):
        if exp_f.get("parameter_of_interest") == "finding_type":
            semantic_notes.append("website_finding_tags_use_is_ncc_true")
    if dept in ("Timings", "Frequencies"):
        semantic_notes.append("website_signal_windows_use_is_ncc_true_and_tag_technique")
    if dept == "Anatomical Findings":
        semantic_notes.append("website_brain_images_counts_fmri_spatial_atlas_ncc_only")
    if dept == "Consciousness World Map" and not case["result"].get("csv_available", True):
        semantic_notes.append("website_world_map_csv_ignored_theory_filter")

    # Tool-schema capability gaps (dynamically reflect current tools.py / ContrastDB)
    if dept == "Free Queries":
        poi = exp_f.get("parameter_of_interest")
        if poi and poi not in GROUP_BY_EXPOSED:
            schema_gaps.append(f"summarize_breakdown/ContrastDB missing group_by='{poi}'")
        for fk in ("finding_type", "stimulus_modality", "stimulus_category", "task"):
            if fk in exp_f and fk not in SUMMARIZE_EXPOSED_FILTERS:
                schema_gaps.append(f"summarize_breakdown missing filter '{fk}' (only exposed on find_experiments)")

    elif dept == "Trends Over Time":
        poi = exp_f.get("parameter_of_interest")
        if poi and poi not in TREND_SERIES_EXPOSED:
            schema_gaps.append(f"get_trends_over_time missing series_by='{poi}' (only supports {sorted(TREND_SERIES_EXPOSED)})")

    elif dept == "Anatomical Findings":
        schema_gaps.append("no dedicated brain-map image renderer; uses summarize_breakdown(group_by='atlas_tag', is_ncc=True)")

    # Classify support tier
    hard_gaps = [
        g for g in schema_gaps
        if any(k in g for k in ("missing group_by=", "missing filter ", "missing series_by=", "not exposed in TOOL_DEFINITIONS"))
    ]
    if hard_gaps:
        status = "schema_gap"
    elif schema_gaps:
        status = "partial_workaround"
    else:
        status = "full"

    return {
        "case_id": case["id"],
        "department": dept,
        "support_status": status,
        "expected_filters": exp_f,
        "schema_gaps": schema_gaps,
        "semantic_notes": semantic_notes,
        "is_zero_match": case["result"].get("experiment_count") == 0,
    }


def _ok_traces(turn: AssistantTurn, name: str | None = None) -> list[Any]:
    return [t for t in turn.tool_traces if not t.is_error and (name is None or t.name == name)]


def _extract_integers(obj: Any, out: set[int]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        out.add(obj)
    elif isinstance(obj, float):
        out.add(int(round(obj)))
        out.add(int(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _extract_integers(v, out)
    elif isinstance(obj, list):
        for x in obj:
            _extract_integers(x, out)


def _prose_has_int(text: str, n: int) -> bool:
    if n == 0 and re.search(r"\b(0|zero|none|no\s+(?:matching\s+|coded\s+|reported\s+)?(?:experiments?|papers?|studies|findings?|results?|records?))\b", text, re.IGNORECASE):
        return True
    return bool(re.search(rf"(?<!\d){n}(?!\d)", text))


def _check_tool_routing(case: dict[str, Any], turn: AssistantTurn) -> tuple[bool, str]:
    ok = _ok_traces(turn)
    if not ok:
        errs = [(t.name, t.result.get("error")) for t in turn.tool_traces]
        return False, f"no successful tool calls (traces={errs})"

    names = [t.name for t in ok]
    dept = case["department"]
    exp_f = _canonical_expected_filters(case)

    if dept == "Theory Support Overview":
        if any(t.name == "compare_groups" and t.arguments.get("compare_by") == "theory_interpretation" for t in ok):
            return True, "compare_groups(theory_interpretation)"
        if any(t.name == "summarize_breakdown" and t.arguments.get("group_by") == "theory_interpretation" for t in ok):
            return True, "summarize_breakdown(theory_interpretation)"
        if sum(1 for t in ok if t.name == "find_experiments" and t.arguments.get("theory_interpretation")) >= 2:
            return True, "multi-call find_experiments(theory_interpretation)"
        return False, f"expected theory_interpretation comparison/breakdown; called {names}"

    if dept == "Free Queries":
        if case["result"].get("experiment_count") == 0:
            if any(t.name in ("find_experiments", "summarize_breakdown", "compare_groups") for t in ok):
                return True, f"queried DB for 0-match case via {names}"
            return False, f"unexpected tools for 0-match FQ: {names}"
        poi = exp_f.get("parameter_of_interest")
        if any(t.name in ("summarize_breakdown", "compare_groups") for t in ok):
            return True, f"breakdown/compare via {names}"
        # Accept find_experiments when schema gap blocks summarize_breakdown filter
        if any(t.name == "find_experiments" for t in ok) and poi:
            return True, f"fallback find_experiments ({names})"
        return False, f"expected summarize_breakdown/find_experiments; called {names}"

    if dept == "Theories Comparison":
        if any(t.name == "compare_theories_by_parameter" for t in ok):
            return True, "compare_theories_by_parameter"
        if sum(1 for t in ok if t.name == "summarize_breakdown" and t.arguments.get("theory_interpretation")) >= 2:
            return True, "multi-theory summarize_breakdown"
        return False, f"expected compare_theories_by_parameter; called {names}"

    if dept == "Parameter Distribution Bar":
        if any(t.name in ("summarize_breakdown", "compare_groups", "compare_theories_by_parameter") for t in ok):
            return True, f"breakdown/comparison via {names}"
        return False, f"expected breakdown/compare tools; called {names}"

    if dept == "Parameter Distribution Pie":
        if any(t.name in ("get_parameter_sunburst", "compare_theories_by_parameter", "summarize_breakdown", "compare_groups") for t in ok):
            return True, f"cross-theory/sunburst via {names}"
        return False, f"expected get_parameter_sunburst or compare_theories_by_parameter; called {names}"

    if dept == "Trends Over Time":
        if any(t.name == "get_trends_over_time" for t in ok):
            return True, "get_trends_over_time"
        if any(t.name == "summarize_breakdown" and t.arguments.get("group_by") == "year" for t in ok):
            return True, "summarize_breakdown(year)"
        return False, f"expected get_trends_over_time; called {names}"

    if dept == "Theory Driven":
        if any(
            (t.name == "summarize_breakdown" and t.arguments.get("group_by") == "theory_driven")
            or (t.name == "compare_groups" and t.arguments.get("compare_by") == "theory_driven")
            or (t.name == "compare_theories_by_parameter" and t.arguments.get("parameter") == "theory_driven")
            for t in ok
        ):
            return True, f"theory_driven breakdown/compare via {names}"
        if sum(1 for t in ok if t.name == "find_experiments" and t.arguments.get("theory_driven")) >= 2:
            return True, "multi-call find_experiments(theory_driven)"
        return False, f"expected theory_driven breakdown/compare; called {names}"

    if dept == "Timings":
        if any(t.name == "get_timings" for t in ok):
            return True, "get_timings"
        if case["result"].get("experiment_count") == 0 and any(t.name == "find_experiments" for t in ok):
            return True, "find_experiments on 0-match Timings"
        return False, f"expected get_timings; called {names}"

    if dept == "Frequencies":
        if any(t.name == "get_frequencies" for t in ok):
            return True, "get_frequencies"
        return False, f"expected get_frequencies; called {names}"

    if dept == "Anatomical Findings":
        if any(
            (t.name == "summarize_breakdown" and t.arguments.get("group_by") in ("atlas_tag", "finding_type"))
            or (t.name == "compare_theories_by_parameter" and t.arguments.get("parameter") == "atlas_tag")
            or (t.name == "find_experiments" and (t.arguments.get("technique") == "fMRI" or t.arguments.get("finding_family") == "Spatial Areas"))
            for t in ok
        ):
            return True, f"anatomical query via {names}"
        return False, f"expected atlas_tag breakdown or fMRI find_experiments; called {names}"

    if dept == "Journals":
        if any(t.name in ("summarize_breakdown", "compare_groups") and (t.arguments.get("group_by") == "journal" or t.arguments.get("compare_by") == "journal") for t in ok):
            return True, "summarize_breakdown(journal)"
        return False, f"expected journal breakdown; called {names}"

    if dept == "Consciousness World Map":
        if any(
            (t.name in ("summarize_breakdown", "compare_groups") and (t.arguments.get("group_by") == "country" or t.arguments.get("compare_by") == "country"))
            or (t.name == "compare_theories_by_parameter" and t.arguments.get("parameter") == "country")
            for t in ok
        ):
            return True, f"country breakdown via {names}"
        return False, f"expected country breakdown; called {names}"

    return True, f"called {names}"


def _check_filter_mapping(case: dict[str, Any], turn: AssistantTurn, cap: dict[str, Any]) -> dict[str, Any]:
    """Verify every filter in website_filters was mapped in tool arguments (distinguishing schema gaps)."""
    ok = _ok_traces(turn)
    exp_f = cap["expected_filters"]
    matched: list[str] = []
    missing: list[str] = []
    blocked_by_schema: list[str] = []

    all_args = [t.arguments for t in ok]

    def _has_arg(key: str, expected: Any) -> bool:
        list_aliases = {"finding_type": "finding_types", "technique": "techniques"}
        for a in all_args:
            val = a.get(key)
            if val is not None:
                if isinstance(val, list):
                    for item in val:
                        if isinstance(expected, str) and isinstance(item, str) and item.strip().lower() == expected.strip().lower():
                            return True
                elif isinstance(expected, str) and isinstance(val, str):
                    if key == "theory_interpretation":
                        if _norm_theory(val) == expected:
                            return True
                    elif val.strip().lower() == expected.strip().lower():
                        return True
                elif val == expected:
                    return True
            alt_key = list_aliases.get(key)
            if alt_key and isinstance(a.get(alt_key), list):
                for item in a[alt_key]:
                    if isinstance(expected, str) and isinstance(item, str) and item.strip().lower() == expected.strip().lower():
                        return True
        return False

    for key in ("is_reporting", "type_of_consciousness", "theory_driven", "theory_interpretation", "technique", "paradigm_family"):
        if key in exp_f:
            if _has_arg(key, exp_f[key]):
                matched.append(f"{key}={exp_f[key]}")
            else:
                missing.append(f"{key}={exp_f[key]}")

    # Single-element lists in theory_interpretations / techniques
    if "theory_interpretations" in exp_f:
        for th in exp_f["theory_interpretations"]:
            if _has_arg("theory_interpretation", th):
                matched.append(f"theory_interpretation={th}")
            else:
                missing.append(f"theory_interpretation={th}")

    if "techniques" in exp_f:
        for tech in exp_f["techniques"]:
            if _has_arg("technique", tech):
                matched.append(f"technique={tech}")
            else:
                missing.append(f"technique={tech}")

    if "interpretation_relation" in exp_f:
        rel = exp_f["interpretation_relation"]
        # compare_theories_by_parameter defaults to 'pro' even when omitted
        if _has_arg("interpretation_relation", rel) or (
            rel == "pro" and any(t.name == "compare_theories_by_parameter" and t.arguments.get("interpretation_relation", "pro") == "pro" for t in ok)
        ):
            matched.append(f"interpretation_relation={rel}")
        else:
            missing.append(f"interpretation_relation={rel}")

    if "components" in exp_f:
        for comp in exp_f["components"]:
            if _has_arg("finding_type", comp):
                matched.append(f"finding_type={comp}")
            else:
                missing.append(f"finding_type={comp}")

    # Filters that are only on find_experiments (not summarize_breakdown)
    for key in ("finding_type", "stimulus_modality", "stimulus_category", "task"):
        if key in exp_f:
            if _has_arg(key, exp_f[key]):
                matched.append(f"{key}={exp_f[key]}")
            elif case["department"] == "Free Queries" and any(t.name == "summarize_breakdown" for t in ok):
                blocked_by_schema.append(f"{key}={exp_f[key]} (not in summarize_breakdown schema)")
            else:
                missing.append(f"{key}={exp_f[key]}")

    # Parameter of interest check (skip for 0-match existence queries like FQ-14 where find_experiments is ideal)
    if "parameter_of_interest" in exp_f and not cap.get("is_zero_match"):
        poi = exp_f["parameter_of_interest"]
        got_axis = {
            a.get("group_by") or a.get("compare_by") or a.get("parameter") or a.get("series_by")
            for a in all_args
        }
        if poi in got_axis:
            matched.append(f"axis={poi}")
        elif case["department"] == "Trends Over Time" and poi not in TREND_SERIES_EXPOSED:
            blocked_by_schema.append(f"series_by={poi} (not in get_trends_over_time schema)")
        elif poi not in GROUP_BY_EXPOSED:
            blocked_by_schema.append(f"group_by={poi} (not in ContrastDB.GROUP_BY_FIELDS)")
        else:
            missing.append(f"axis={poi} (got {sorted(x for x in got_axis if x)})")

    # Anatomical Findings requires fMRI scope (either technique='fMRI' or group_by/parameter='atlas_tag' which is fMRI-only)
    if case["department"] == "Anatomical Findings":
        if _has_arg("technique", "fMRI") or any(a.get("group_by") == "atlas_tag" or a.get("parameter") == "atlas_tag" for a in all_args):
            matched.append("fmri_or_atlas_scope")
        else:
            missing.append("fmri_or_atlas_scope")

    # Parameter Distribution Bar requires checking BOTH pro and challenges
    if case["department"] == "Parameter Distribution Bar":
        rels = {a.get("interpretation_relation") for a in all_args if a.get("interpretation_relation")}
        has_both_sides = (
            ("pro" in rels and "challenges" in rels)
            or any(a.get("split_by_interpretation") is True for a in all_args)
            or any(a.get("compare_by") == "theory_interpretation" for a in all_args)
        )
        if has_both_sides:
            matched.append("both_pro_and_challenges")
        else:
            missing.append(f"pro_and_challenges_split (got relations={sorted(rels)})")

    passed = len(missing) == 0 and len(blocked_by_schema) == 0
    model_only_passed = len(missing) == 0
    detail_parts = []
    if matched:
        detail_parts.append(f"matched={matched}")
    if missing:
        detail_parts.append(f"MISSING={missing}")
    if blocked_by_schema:
        detail_parts.append(f"SCHEMA_GAP={blocked_by_schema}")
    return {
        "passed": passed,
        "model_only_passed": model_only_passed,
        "matched": matched,
        "missing": missing,
        "blocked_by_schema": blocked_by_schema,
        "detail": "; ".join(detail_parts) or "no filters required",
    }


def _extract_gold_targets(case: dict[str, Any]) -> dict[str, Any]:
    """Extract top labels and key numbers from the website gold result for scoring."""
    dept = case["department"]
    res = case["result"]
    coa = res.get("chart_or_api_result")
    exp_cnt = res.get("experiment_count")
    pap_cnt = res.get("paper_count")

    top_labels: list[str] = []
    key_numbers: list[int] = []

    if exp_cnt == 0:
        return {"is_zero": True, "top_labels": [], "key_numbers": [0], "exp_count": 0, "paper_count": 0}

    if dept == "Theory Support Overview" and isinstance(coa, list):
        # Record GNW/FOT/IIT pro counts
        for item in coa:
            sname = item.get("series_name", "")
            code = _norm_theory(sname)
            if code:
                top_labels.append(code)
            for pt in item.get("series", []):
                if pt.get("key") == "pro" and isinstance(pt.get("value"), int) and pt["value"] > 0:
                    key_numbers.append(pt["value"])

    elif dept == "Free Queries" and isinstance(coa, list):
        for item in coa[:3]:
            if item.get("key"):
                top_labels.append(str(item["key"]))
            if isinstance(item.get("value"), int):
                key_numbers.append(item["value"])

    elif dept == "Theories Comparison" and isinstance(coa, list):
        for item in coa:
            if item.get("series_name"):
                top_labels.append(str(item["series_name"]))
            if isinstance(item.get("value"), int) and item["value"] > 0:
                key_numbers.append(item["value"])
            if item.get("series"):
                top_k = item["series"][0].get("key")
                if top_k and str(top_k) not in top_labels:
                    top_labels.append(str(top_k))

    elif dept == "Parameter Distribution Bar" and isinstance(coa, list):
        for item in coa[:3]:
            if item.get("series_name"):
                top_labels.append(str(item["series_name"]))
            for pt in item.get("series", []):
                if isinstance(pt.get("value"), int) and pt["value"] > 0:
                    key_numbers.append(pt["value"])

    elif dept == "Parameter Distribution Pie" and isinstance(coa, list):
        for item in coa[:3]:
            if item.get("series_name"):
                top_labels.append(str(item["series_name"]))
            if isinstance(item.get("value"), int):
                key_numbers.append(item["value"])

    elif dept == "Trends Over Time" and isinstance(coa, list):
        # Sort series by final cumulative value
        ranked = []
        for item in coa:
            pts = item.get("series") or []
            last_val = pts[-1]["value"] if pts else 0
            ranked.append((last_val, item.get("series_name", "")))
        ranked.sort(reverse=True)
        for val, name in ranked[:3]:
            if name:
                top_labels.append(str(name))
            if isinstance(val, int) and val > 0:
                key_numbers.append(val)

    elif dept == "Theory Driven" and isinstance(coa, list):
        for item in coa:
            if item.get("series_name"):
                top_labels.append(str(item["series_name"]))
            if isinstance(item.get("value"), int) and item["value"] > 0:
                key_numbers.append(item["value"])

    elif dept in ("Timings", "Frequencies") and isinstance(coa, dict):
        fc = coa.get("finding_counts") or {}
        for k, v in list(fc.items())[:3]:
            top_labels.append(str(k))
            if isinstance(v, int):
                key_numbers.append(v)
        if isinstance(exp_cnt, int):
            key_numbers.insert(0, exp_cnt)

    elif dept == "Anatomical Findings":
        if isinstance(exp_cnt, int):
            key_numbers.append(exp_cnt)
        if isinstance(pap_cnt, int):
            key_numbers.append(pap_cnt)

    elif dept == "Journals" and isinstance(coa, list):
        for item in coa:
            if item.get("key"):
                top_labels.append(str(item["key"]))
                if isinstance(item.get("value"), int):
                    key_numbers.append(item["value"])
                if len(top_labels) >= 3:
                    break

    elif dept == "Consciousness World Map":
        cc = res.get("country_experiment_counts") or {}
        for k, v in list(cc.items())[:3]:
            top_labels.append(str(k))
            if isinstance(v, int):
                key_numbers.append(v)

    return {
        "is_zero": False,
        "top_labels": top_labels[:4],
        "key_numbers": key_numbers[:5],
        "exp_count": exp_cnt,
        "paper_count": pap_cnt,
    }


def _label_in_text(label: str, text_lower: str) -> bool:
    ll = label.strip().lower()
    if not ll:
        return False
    if ll in text_lower:
        return True
    # Theory aliases
    code = _norm_theory(label)
    if code and any(a in text_lower for a in THEORY_TEXT_ALIASES[code]):
        return True
    # Common label normalizations (report/no_report, journal aliases, country short names)
    aliases = {
        "no_report": ("no-report", "no report", "no_report"),
        "report": ("report",),
        "post-hoc": ("post-hoc", "post hoc"),
        "driven": ("theory-driven", "theory driven", "driven"),
        "united states of america": ("united states", "usa", "u.s."),
        "united kingdom": ("united kingdom", "uk", "u.k."),
        "j. neurosci.": ("journal of neuroscience", "j. neurosci"),
        "j. cogn. neurosci.": ("journal of cognitive neuroscience", "j. cogn. neurosci"),
        "proc. natl. acad. sci. u. s. a.": ("pnas", "proceedings of the national academy of sciences", "proc. natl. acad. sci"),
        "hum. brain mapp.": ("human brain mapping", "hum. brain mapp"),
        "cereb. cortex": ("cerebral cortex", "cereb. cortex"),
        "curr. biol.": ("current biology", "curr. biol"),
        "plos one": ("plos one",),
        "neuroimage": ("neuroimage",),
    }
    if ll in aliases:
        return any(a in text_lower for a in aliases[ll])
    return ll.replace("_", " ") in text_lower or ll.replace("-", " ") in text_lower


def _check_result_accuracy(case: dict[str, Any], turn: AssistantTurn, cap: dict[str, Any]) -> dict[str, Any]:
    targets = _extract_gold_targets(case)
    ans = turn.answer or ""
    ans_lower = ans.lower()
    ok = _ok_traces(turn)

    tool_ints: set[int] = set()
    for t in ok:
        _extract_integers(t.result, tool_ints)

    if targets["is_zero"]:
        tool_has_zero = any(
            t.result.get("experiment_count") == 0 or t.result.get("total_experiment_count") == 0
            for t in ok
        )
        prose_zero = _prose_has_int(ans, 0)
        passed = tool_has_zero and prose_zero
        return {
            "passed": passed,
            "exact_website_match": passed,
            "top_labels_matched": [],
            "numbers_matched": [0] if passed else [],
            "detail": f"0-match case: tool_has_zero={tool_has_zero}, prose_zero={prose_zero}",
        }

    top_labels = targets["top_labels"]
    matched_labels = [lb for lb in top_labels if _label_in_text(lb, ans_lower)]
    label_ratio = (len(matched_labels) / len(top_labels)) if top_labels else 1.0

    key_nums = targets["key_numbers"]
    exact_nums_in_prose = [n for n in key_nums if _prose_has_int(ans, n)]
    exact_nums_in_tool = [n for n in key_nums if n in tool_ints]
    # Check if prose reflects numbers from its own tool output (for cases with known website-vs-DB semantic delta)
    has_semantic_delta = bool(cap["semantic_notes"])
    prose_ints = {int(m) for m in re.findall(r"(?<!\d)\d{1,4}(?!\d)", ans)}
    grounded_non_trivial = {n for n in prose_ints if n in tool_ints and n not in (0, 1, 2, 3, 4)}

    exact_match = (
        (not top_labels or label_ratio >= 0.5)
        and (not key_nums or len(exact_nums_in_prose) >= max(1, len(key_nums) // 2))
    )

    # Semantic-adjusted pass: if filters & routing are right, top labels match (>=50%), and prose reports grounded DB numbers
    # when a known website-vs-DB semantic delta OR PDP representation difference explains the count offset.
    has_schema_repr_delta = case["department"] == "Parameter Distribution Pie"
    semantic_pass = False
    if (has_semantic_delta or has_schema_repr_delta) and (not top_labels or label_ratio >= 0.5) and len(grounded_non_trivial) >= 1:
        if case["department"] == "Anatomical Findings":
            semantic_pass = len(grounded_non_trivial) >= 1
        else:
            semantic_pass = True

    passed = exact_match or semantic_pass
    return {
        "passed": passed,
        "exact_website_match": exact_match,
        "semantic_adjusted_pass": (not exact_match) and semantic_pass,
        "top_labels_expected": top_labels,
        "top_labels_matched": matched_labels,
        "key_numbers_expected": key_nums,
        "exact_numbers_in_tool": exact_nums_in_tool,
        "exact_numbers_in_prose": exact_nums_in_prose,
        "detail": (
            f"labels {len(matched_labels)}/{len(top_labels)} ({matched_labels}); "
            f"exact_gold_nums_in_prose {len(exact_nums_in_prose)}/{len(key_nums)} ({exact_nums_in_prose})"
            + (" [semantic-delta adjusted]" if (not exact_match and semantic_pass) else "")
        ),
    }


_COUNT_CLAIM_RE = re.compile(
    r"(?<!\d)(?:\*\*)?(\d{1,4})(?:\*\*)?\s+(?:distinct\s+|unique\s+|matching\s+|clean\s+|approved\s+)?"
    r"(?:fMRI\s+|EEG\s+|MEG\s+|no[- ]report\s+|report(?:ing)?\s+|mixed[- ]design\s+|theory[- ]driven\s+|post[- ]hoc\s+)?"
    r"(experiments?|papers?|studies)\b",
    re.IGNORECASE,
)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
_EXP_ID_RE = re.compile(r"\bexperiment\s*(?:id|#)?\s*[:#]?\s*(\d{1,4})\b", re.IGNORECASE)


def _check_grounding_and_citations(case: dict[str, Any], turn: AssistantTurn, snapshot_date: str) -> dict[str, Any]:
    ans = (turn.answer or "").strip()
    if not ans:
        return {"passed": False, "detail": "empty assistant answer", "ungrounded": [], "bad_citations": []}

    ok = _ok_traces(turn)
    grounded: set[int] = {0, 1, 2, 3, 4, 464, 518}
    for part in snapshot_date.split("-"):
        if part.isdigit():
            grounded.add(int(part))
    for t in ok:
        _extract_integers(t.result, grounded)

    # Also allow sums of two grounded numbers (e.g. model summing pro + challenges or report + both)
    grounded_list = [x for x in grounded if 0 <= x <= 1000]
    grounded_sums = set(grounded)
    if len(grounded_list) <= 80:
        for a in grounded_list:
            for b in grounded_list:
                grounded_sums.add(a + b)

    ungrounded: list[str] = []
    for m in _COUNT_CLAIM_RE.finditer(ans):
        num = int(m.group(1))
        if num < 1900 and num not in grounded_sums:
            ungrounded.append(f"'{m.group(0).replace('**', '').strip()}' ({num})")

    # Citation verification against gold result.papers & result.experiment_ids when csv_available=True
    bad_citations: list[str] = []
    res = case["result"]
    if res.get("csv_available"):
        gold_dois = {str(p.get("doi", "")).lower().rstrip(".,;)") for p in (res.get("papers") or []) if p.get("doi")}
        gold_eids = set(res.get("experiment_ids") or [])
        for doi in _DOI_RE.findall(ans):
            cleaned = doi.lower().rstrip(".,;)")
            if gold_dois and cleaned not in gold_dois:
                bad_citations.append(f"DOI {cleaned} not in gold papers")
        for eid_s in _EXP_ID_RE.findall(ans):
            eid = int(eid_s)
            if gold_eids and eid not in gold_eids:
                bad_citations.append(f"experiment_id {eid} not in gold experiment_ids")

    issues = []
    if ungrounded:
        issues.append("ungrounded counts: " + ", ".join(dict.fromkeys(ungrounded)))
    if bad_citations:
        issues.append("bad citations: " + ", ".join(dict.fromkeys(bad_citations)))

    return {
        "passed": len(issues) == 0,
        "ungrounded": ungrounded,
        "bad_citations": bad_citations,
        "detail": "; ".join(issues) if issues else "all prose counts grounded & citations valid",
    }


def score_case(case: dict[str, Any], turn: AssistantTurn, cap: dict[str, Any], snapshot_date: str) -> dict[str, Any]:
    routing_ok, routing_detail = _check_tool_routing(case, turn)
    fmap = _check_filter_mapping(case, turn, cap)
    res_acc = _check_result_accuracy(case, turn, cap)
    grounding = _check_grounding_and_citations(case, turn, snapshot_date)

    overall_strict_website = (
        routing_ok and fmap["passed"] and res_acc["exact_website_match"] and grounding["passed"]
    )
    overall_adjusted = (
        routing_ok and fmap["model_only_passed"] and res_acc["passed"] and grounding["passed"]
    )

    if overall_strict_website:
        attribution = "exact_pass"
    elif overall_adjusted and not fmap["passed"]:
        attribution = "schema_gap"
    elif overall_adjusted:
        attribution = "semantic_delta_pass"
    elif fmap["blocked_by_schema"] and not fmap["missing"]:
        attribution = "schema_gap"
    elif not _ok_traces(turn):
        attribution = "tool_error"
    else:
        attribution = "model_error"

    return {
        "case_id": case["id"],
        "department": case["department"],
        "natural_language_query": case["natural_language_query"],
        "website_filters": case.get("query", {}).get("website_filters"),
        "support_status": cap["support_status"],
        "schema_gaps": cap["schema_gaps"],
        "semantic_notes": cap["semantic_notes"],
        "overall_exact_website": overall_strict_website,
        "overall_adjusted": overall_adjusted,
        "attribution": attribution,
        "metrics": {
            "tool_routing": {"passed": routing_ok, "detail": routing_detail},
            "filter_mapping": fmap,
            "result_accuracy": res_acc,
            "grounding_and_citations": grounding,
        },
        "answer": turn.answer,
        "rounds": turn.rounds,
        "tool_calls": [
            {
                "name": tr.name,
                "arguments": tr.arguments,
                "is_error": tr.is_error,
                "error_msg": tr.result.get("message") if tr.is_error else None,
            }
            for tr in turn.tool_traces
        ],
    }


def run_audit_only(cases: list[dict[str, Any]]) -> dict[str, Any]:
    audits = [audit_case_capability(c) for c in cases]
    by_status: dict[str, int] = {}
    by_dept: dict[str, dict[str, int]] = {}
    gap_freq: dict[str, int] = {}
    sem_freq: dict[str, int] = {}

    for a in audits:
        st = a["support_status"]
        by_status[st] = by_status.get(st, 0) + 1
        d = by_dept.setdefault(a["department"], {"total": 0, "full": 0, "partial_workaround": 0, "schema_gap": 0})
        d["total"] += 1
        d[st] += 1
        for g in a["schema_gaps"]:
            gap_freq[g] = gap_freq.get(g, 0) + 1
        for s in a["semantic_notes"]:
            sem_freq[s] = sem_freq.get(s, 0) + 1

    return {
        "total_cases": len(cases),
        "by_support_status": by_status,
        "by_department": by_dept,
        "top_schema_gaps": sorted(gap_freq.items(), key=lambda kv: -kv[1]),
        "semantic_delta_counts": sorted(sem_freq.items(), key=lambda kv: -kv[1]),
        "cases": audits,
    }


def summarize_results(model_label: str, snapshot_date: str, case_results: list[dict[str, Any]], audit_summary: dict[str, Any]) -> dict[str, Any]:
    n = len(case_results)
    def _rate(k: int) -> float:
        return round(k / n, 4) if n else 0.0

    m_routing = sum(1 for r in case_results if r["metrics"]["tool_routing"]["passed"])
    m_fmap_full = sum(1 for r in case_results if r["metrics"]["filter_mapping"]["passed"])
    m_fmap_model = sum(1 for r in case_results if r["metrics"]["filter_mapping"]["model_only_passed"])
    m_res_exact = sum(1 for r in case_results if r["metrics"]["result_accuracy"]["exact_website_match"])
    m_res_adj = sum(1 for r in case_results if r["metrics"]["result_accuracy"]["passed"])
    m_ground = sum(1 for r in case_results if r["metrics"]["grounding_and_citations"]["passed"])
    m_overall_exact = sum(1 for r in case_results if r["overall_exact_website"])
    m_overall_adj = sum(1 for r in case_results if r["overall_adjusted"])

    attr_counts: dict[str, int] = {}
    by_dept: dict[str, dict[str, Any]] = {}
    for r in case_results:
        attr = r["attribution"]
        attr_counts[attr] = attr_counts.get(attr, 0) + 1
        d = by_dept.setdefault(
            r["department"],
            {"total": 0, "exact_pass": 0, "adjusted_pass": 0, "tool_routing": 0, "filter_model_ok": 0, "grounding": 0},
        )
        d["total"] += 1
        d["exact_pass"] += int(r["overall_exact_website"])
        d["adjusted_pass"] += int(r["overall_adjusted"])
        d["tool_routing"] += int(r["metrics"]["tool_routing"]["passed"])
        d["filter_model_ok"] += int(r["metrics"]["filter_mapping"]["model_only_passed"])
        d["grounding"] += int(r["metrics"]["grounding_and_citations"]["passed"])

    return {
        "model_label": model_label,
        "snapshot_date": snapshot_date,
        "run_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evaluated_cases": n,
        "total_elapsed_s": round(sum(r.get("elapsed_s", 0.0) for r in case_results), 2),
        "metrics": {
            "tool_routing": {"passed": m_routing, "total": n, "rate": _rate(m_routing)},
            "filter_mapping_strict": {"passed": m_fmap_full, "total": n, "rate": _rate(m_fmap_full)},
            "filter_mapping_model_only": {"passed": m_fmap_model, "total": n, "rate": _rate(m_fmap_model)},
            "result_exact_website": {"passed": m_res_exact, "total": n, "rate": _rate(m_res_exact)},
            "result_semantic_adjusted": {"passed": m_res_adj, "total": n, "rate": _rate(m_res_adj)},
            "grounding_and_citations": {"passed": m_ground, "total": n, "rate": _rate(m_ground)},
            "overall_exact_website": {"passed": m_overall_exact, "total": n, "rate": _rate(m_overall_exact)},
            "overall_adjusted": {"passed": m_overall_adj, "total": n, "rate": _rate(m_overall_adj)},
        },
        "attribution": attr_counts,
        "by_department": by_dept,
        "full_dataset_audit": {
            k: v for k, v in audit_summary.items() if k != "cases"
        },
        "cases": case_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate ConTraSt Research Assistant on the 124-case website gold set")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None, dest="base_url")
    parser.add_argument("--audit-only", action="store_true", help="Only run deterministic 124-case capability audit")
    parser.add_argument("--stratified", action="store_true", help="Run curated 24-case slice (2 per department)")
    parser.add_argument("--sample-per-dept", type=int, default=None, help="Run first N cases per department")
    parser.add_argument("--departments", nargs="*", default=None, help="Filter to specific department names")
    parser.add_argument("--case-ids", nargs="*", default=None, help="Run specific case IDs (e.g. TSO-01 FQ-14)")
    parser.add_argument("--all", action="store_true", help="Run all 124 cases")
    parser.add_argument("--resume", action="store_true", help="Skip case IDs already present in --out")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    raw = json.loads(args.dataset.read_text(encoding="utf-8"))
    all_cases: list[dict[str, Any]] = raw["cases"]
    audit_summary = run_audit_only(all_cases)
    audit_by_id = {a["case_id"]: a for a in audit_summary["cases"]}

    if args.audit_only:
        print(f"=== ConTraSt Website Gold Set Audit ({audit_summary['total_cases']} cases) ===")
        print("Support status:", audit_summary["by_support_status"])
        print("\nBy Department:")
        for d, st in audit_summary["by_department"].items():
            print(f"  {d:30s}: total={st['total']:2d} | full={st['full']:2d} | partial={st['partial_workaround']:2d} | schema_gap={st['schema_gap']:2d}")
        print("\nTop Tool-Schema Gaps:")
        for g, cnt in audit_summary["top_schema_gaps"]:
            print(f"  [{cnt:2d}x] {g}")
        print("\nWebsite vs Local-DB Semantic Deltas:")
        for s, cnt in audit_summary["semantic_delta_counts"]:
            print(f"  [{cnt:2d}x] {s}")
        return 0

    # Select cases to run
    if args.case_ids:
        wanted = set(args.case_ids)
        selected = [c for c in all_cases if c["id"] in wanted]
    elif args.stratified:
        wanted = set(STRATIFIED_CASE_IDS)
        by_id = {c["id"]: c for c in all_cases}
        selected = [by_id[cid] for cid in STRATIFIED_CASE_IDS if cid in by_id]
    elif args.sample_per_dept:
        selected = []
        counts: dict[str, int] = {}
        for c in all_cases:
            d = c["department"]
            if counts.get(d, 0) < args.sample_per_dept:
                selected.append(c)
                counts[d] = counts.get(d, 0) + 1
    elif args.all:
        selected = list(all_cases)
    else:
        # Default to stratified 24-case run if no slice flag provided
        by_id = {c["id"]: c for c in all_cases}
        selected = [by_id[cid] for cid in STRATIFIED_CASE_IDS if cid in by_id]

    if args.departments:
        dset = {d.lower() for d in args.departments}
        selected = [c for c in selected if c["department"].lower() in dset]

    existing_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        for r in prev.get("cases", []):
            existing_by_id[r["case_id"]] = r

    llm = create_client(args.provider, model=args.model, base_url=args.base_url)
    model_label = f"{args.provider}:{llm.model}"

    with ContrastDB() as db:
        snap_date = db.snapshot_date
        if not args.quiet:
            print(f"Starting ConTraSt Website Eval [{model_label}] on {len(selected)}/{len(all_cases)} cases (snapshot {snap_date})...", flush=True)

        results: list[dict[str, Any]] = []
        for idx, case in enumerate(selected, 1):
            cid = case["id"]
            if cid in existing_by_id:
                results.append(existing_by_id[cid])
                if not args.quiet:
                    print(f"  [{idx}/{len(selected)}] {cid} (resumed -> {existing_by_id[cid]['attribution']})", flush=True)
                continue

            if not args.quiet:
                print(f"  [{idx}/{len(selected)}] {cid} [{case['department']}]: {case['natural_language_query']}", flush=True)

            t0 = time.monotonic()
            assistant = ResearchAssistant(db, llm)
            try:
                def _on_tool(tr: Any) -> None:
                    if not args.quiet:
                        st = "ERR" if tr.is_error else "OK"
                        print(f"      tool: {tr.name}({json.dumps(tr.arguments)}) [{st}]", flush=True)

                turn = assistant.ask(case["natural_language_query"], on_tool_call=_on_tool)
                scored = score_case(case, turn, audit_by_id[cid], snap_date)
            except Exception as exc:
                scored = {
                    "case_id": cid,
                    "department": case["department"],
                    "natural_language_query": case["natural_language_query"],
                    "website_filters": case.get("query", {}).get("website_filters"),
                    "support_status": audit_by_id[cid]["support_status"],
                    "schema_gaps": audit_by_id[cid]["schema_gaps"],
                    "semantic_notes": audit_by_id[cid]["semantic_notes"],
                    "overall_exact_website": False,
                    "overall_adjusted": False,
                    "attribution": "exception",
                    "metrics": {
                        "tool_routing": {"passed": False, "detail": f"Exception: {exc}"},
                        "filter_mapping": {"passed": False, "model_only_passed": False, "matched": [], "missing": [], "blocked_by_schema": [], "detail": str(exc)},
                        "result_accuracy": {"passed": False, "exact_website_match": False, "detail": str(exc)},
                        "grounding_and_citations": {"passed": False, "detail": str(exc)},
                    },
                    "answer": "",
                    "rounds": 0,
                    "tool_calls": [],
                }
            scored["elapsed_s"] = round(time.monotonic() - t0, 2)
            results.append(scored)

            if not args.quiet:
                print(
                    f"      -> [{scored['attribution'].upper()}] ({scored['elapsed_s']}s) "
                    f"route={scored['metrics']['tool_routing']['passed']} "
                    f"filt={scored['metrics']['filter_mapping']['model_only_passed']} "
                    f"res={scored['metrics']['result_accuracy']['passed']} "
                    f"ground={scored['metrics']['grounding_and_citations']['passed']}",
                    flush=True,
                )

            # Checkpoint after every case so long runs are crash-safe / resumable
            summary = summarize_results(model_label, snap_date, results, audit_summary)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary = summarize_results(model_label, snap_date, results, audit_summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== Website Eval Summary [{model_label}] ({summary['evaluated_cases']} cases, {summary['total_elapsed_s']}s) ===")
    for mk, mv in summary["metrics"].items():
        print(f"  {mk:28s}: {mv['passed']:3d}/{mv['total']:3d} ({mv['rate']*100:5.1f}%)")
    print("Attribution:", summary["attribution"])
    print(f"Saved report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
