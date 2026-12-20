"""Deterministic hero-result and ConTraSt-style chart builders from executed SQLite tool traces."""

from __future__ import annotations

from typing import Any

from .assistant import ToolTrace
from .query import ContrastDB

_AXIS_LABELS: dict[str, str] = {
    "stimulus_category": "Stimuli Category",
    "stimulus_modality": "Stimuli Modality",
    "atlas_tag": "Brain Region (AAL Atlas)",
    "finding_type": "Finding Tag",
    "finding_family": "Finding Family",
    "technique": "Technique",
    "paradigm_family": "Paradigm Family",
    "paradigm": "Paradigm",
    "theory_interpretation": "Theory Interpretation",
    "driven_by_theory": "Driven by Theory",
    "theory_driven": "Theory-Driven Status",
    "is_reporting": "Reporting Design",
    "type_of_consciousness": "Type of Consciousness",
    "type_of_experiment": "Experiment Type",
    "task": "Task",
    "measure_type": "Measure Type",
    "sample_type": "Population",
    "journal": "Journal",
    "country": "Country",
    "year": "Publication Year",
}

_PRETTY_VALS: dict[str, str] = {
    "no_report": "No-Report",
    "report": "Report",
    "both": "Both (Report & No-Report)",
    "content": "Content Consciousness",
    "state": "State Consciousness",
    "driven": "Theory-Driven",
    "post-hoc": "Post-Hoc",
    "mentioning": "Mentioning",
    "pro": "Supporting",
    "challenges": "Challenging",
    "GNW": "GNW",
    "FOT": "FOT",
    "IIT": "IIT",
    "HOT": "HOT",
    "ncc_only": "fMRI NCC",
    "any_fmri_tag": "Any fMRI Tag",
    "text_search": "Text Search",
}

# Priority order for picking the primary "Parameter of Interest" axis (matching ConTraSt website graphs)
_PRIMARY_PARAM_ORDER: tuple[str, ...] = (
    "stimulus_category",
    "atlas_tag",
    "finding_type",
    "paradigm",
    "paradigm_family",
    "technique",
    "theory_interpretation",
    "driven_by_theory",
    "task",
    "measure_type",
    "stimulus_modality",
    "sample_type",
    "theory_driven",
    "is_reporting",
    "type_of_consciousness",
    "journal",
    "country",
)


def _pretty_val(val: Any) -> str:
    s = str(val)
    return _PRETTY_VALS.get(s, s.replace("_", " "))


def _filter_tags_for_hero(filters_applied: dict[str, Any]) -> list[dict[str, str]]:
    """Build semantic tinted filter pills for the Hero Result card."""
    tags: list[dict[str, str]] = []
    tone_map = {
        "stimulus_category": "rose",
        "stimulus_modality": "rose",
        "atlas_tag": "amber",
        "finding_type": "amber",
        "finding_family": "amber",
        "type_of_consciousness": "indigo",
        "is_reporting": "emerald",
        "technique": "sky",
        "paradigm_family": "violet",
        "paradigm": "violet",
        "theory_interpretation": "violet",
        "driven_by_theory": "violet",
        "theory_driven": "slate",
        "interpretation_relation": "violet",
    }
    skip = {"include_both_in_reporting", "atlas_scope"}
    for k, v in filters_applied.items():
        if k in skip or v is None:
            continue
        label = _pretty_val(v)
        if k == "atlas_tag" and filters_applied.get("atlas_scope"):
            scope_lbl = _pretty_val(filters_applied["atlas_scope"])
            label = f"{label} ({scope_lbl})"
        elif k == "theory_interpretation" and filters_applied.get("interpretation_relation"):
            rel_lbl = _pretty_val(filters_applied["interpretation_relation"])
            label = f"{rel_lbl} {label}"
        elif k == "interpretation_relation" and filters_applied.get("theory_interpretation"):
            continue
        tags.append(
            {
                "key": _AXIS_LABELS.get(k, k.replace("_", " ").title()),
                "value": label,
                "tone": tone_map.get(k, "slate"),
            }
        )
    return tags


def _context_subtitle(context_filters: dict[str, Any]) -> str:
    parts = []
    for k, v in context_filters.items():
        if k in ("include_both_in_reporting", "atlas_scope", "is_ncc") or v is None:
            continue
        parts.append(f"{_AXIS_LABELS.get(k, k)}: {_pretty_val(v)}")
    return " · ".join(parts) if parts else "All approved ConTraSt experiments"


def _build_theory_grouped_chart(db: ContrastDB, filters: dict[str, Any]) -> dict[str, Any]:
    clean_filters = {
        k: v for k, v in filters.items()
        if k not in ("theory_interpretation", "interpretation_relation", "include_both_in_reporting") and v is not None
    }
    comp = db.compare_groups("theory_interpretation", **clean_filters)
    rows = sorted(
        comp["comparison"],
        key=lambda r: (r["pro"]["experiments"] + r["challenges"]["experiments"]),
        reverse=True,
    )
    return {
        "type": "grouped_bar",
        "title": "Experiments by Consciousness Theory (Pro vs. Challenges)",
        "subtitle": _context_subtitle(clean_filters),
        "series": ["Supporting (Pro)", "Challenging"],
        "items": [
            {
                "label": r["theory"],
                "pro": r["pro"]["experiments"],
                "pro_papers": r["pro"]["papers"],
                "challenges": r["challenges"]["experiments"],
                "challenges_papers": r["challenges"]["papers"],
            }
            for r in rows
        ],
    }


def _build_find_chart(db: ContrastDB, trace: ToolTrace) -> dict[str, Any] | None:
    res = trace.result
    applied = dict(res.get("filters_applied") or {})

    # Pick the most specific ConTraSt "Parameter of Interest" axis that was filtered
    axis: str | None = None
    highlight_val: str | None = None
    for cand in _PRIMARY_PARAM_ORDER:
        if cand in applied and applied[cand] is not None:
            axis = cand
            highlight_val = str(applied[cand])
            break

    if axis == "theory_interpretation":
        chart = _build_theory_grouped_chart(db, applied)
        chart["highlight"] = highlight_val
        return chart

    # Build sibling context filters (everything except the chosen axis)
    context_filters = {
        k: v for k, v in applied.items()
        if k not in (axis, "atlas_scope") and v is not None
    }
    if axis == "atlas_tag":
        if applied.get("atlas_scope", "ncc_only") == "ncc_only":
            context_filters["is_ncc"] = True
        context_filters.setdefault("technique", "fMRI")

    # If no specific axis was filtered (e.g. text_query / year_min only), break down by publication year
    if axis is None:
        bd = db.summarize_breakdown("year", limit=40, **context_filters)
        return {
            "type": "year_trend",
            "title": "Matching Experiments by Publication Year",
            "subtitle": _context_subtitle(applied),
            "items": [
                {"label": b["value"], "experiments": b["experiment_count"], "papers": b["paper_count"]}
                for b in bd["buckets"]
            ],
        }

    # Special case: if 0 matches AND multiple filters, drop the primary axis so user visually sees the context
    bd = db.summarize_breakdown(axis, limit=14, **context_filters)
    items = [
        {
            "label": _pretty_val(b["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else b["value"],
            "raw_value": b["value"],
            "experiments": b["experiment_count"],
            "papers": b["paper_count"],
            "highlighted": str(b["value"]).lower() == str(highlight_val).lower(),
        }
        for b in bd["buckets"]
    ]

    # Ensure the highlighted target appears in the chart even if outside top 14 (or 0 matches)
    if highlight_val and not any(it["highlighted"] for it in items):
        pretty_hl = _pretty_val(highlight_val) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else highlight_val
        items.append(
            {
                "label": pretty_hl,
                "raw_value": highlight_val,
                "experiments": res.get("experiment_count", 0),
                "papers": res.get("paper_count", 0),
                "highlighted": True,
            }
        )

    chart: dict[str, Any] = {
        "type": "bar",
        "title": f"Number of Experiments by {_AXIS_LABELS.get(axis, axis)}",
        "subtitle": _context_subtitle(context_filters),
        "axis": axis,
        "highlight": highlight_val,
        "items": items[:15],
    }

    # If filtered by report/no_report, ALSO compute website-toggle variant (include_both_in_reporting=True)
    # so the UI can provide a tactile squash-and-stretch toggle knob comparing clean vs ConTraSt website!
    rep_val = context_filters.get("is_reporting")
    if rep_val in ("report", "no_report") and context_filters.get("include_both_in_reporting") is False:
        web_ctx = dict(context_filters)
        web_ctx["include_both_in_reporting"] = True
        web_bd = db.summarize_breakdown(axis, limit=14, **web_ctx)
        web_items = [
            {
                "label": _pretty_val(b["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else b["value"],
                "raw_value": b["value"],
                "experiments": b["experiment_count"],
                "papers": b["paper_count"],
                "highlighted": str(b["value"]).lower() == str(highlight_val).lower(),
            }
            for b in web_bd["buckets"]
        ]
        if highlight_val and not any(it["highlighted"] for it in web_items):
            web_items.append(
                {
                    "label": highlight_val,
                    "raw_value": highlight_val,
                    "experiments": res.get("website_equivalent_experiment_count", res.get("experiment_count", 0)),
                    "papers": res.get("website_equivalent_paper_count", res.get("paper_count", 0)),
                    "highlighted": True,
                }
            )
        chart["website_items"] = web_items[:15]
        chart["has_website_toggle"] = True
        chart["matching_both_count"] = res.get("matching_both_experiment_count", 0)

    return chart


def build_visual_payload(db: ContrastDB, traces: list[ToolTrace]) -> dict[str, Any]:
    """Build deterministic `{hero, chart}` payload for a completed assistant turn."""
    ok_traces = [t for t in traces if not t.is_error]
    if not ok_traces:
        return {"hero": None, "chart": None}

    hero: dict[str, Any] | None = None
    chart: dict[str, Any] | None = None

    # Check if turn queried theory_interpretation (either compare_groups or pro+challenges breakdowns)
    comp_theory = [
        t for t in ok_traces
        if t.name == "compare_groups" and t.arguments.get("compare_by") == "theory_interpretation"
    ]
    bd_theory = [
        t for t in ok_traces
        if t.name == "summarize_breakdown" and t.arguments.get("group_by") == "theory_interpretation"
    ]
    if comp_theory or len(bd_theory) >= 2:
        ref = comp_theory[-1] if comp_theory else bd_theory[-1]
        chart = _build_theory_grouped_chart(db, ref.result.get("filters_applied") or {})
        top = chart["items"][0] if chart["items"] else None
        if top:
            hero = {
                "kind": "comparison",
                "headline": f"{top['label']} leads with {top['pro']} supporting & {top['challenges']} challenging experiments",
                "subline": "Across all four consciousness theory families in ConTraSt",
                "stats": [
                    {"label": it["label"], "value": f"{it['pro']} pro / {it['challenges']} ch"}
                    for it in chart["items"]
                ],
                "tags": [],
            }
        return {"hero": hero, "chart": chart}

    # Otherwise inspect the final primary empirical tool call
    primary = ok_traces[-1]
    res = primary.result

    if primary.name == "find_experiments":
        exp_cnt = res.get("experiment_count", 0)
        paper_cnt = res.get("paper_count", 0)
        tags = _filter_tags_for_hero(res.get("filters_applied") or {})
        both_cnt = res.get("matching_both_experiment_count")
        web_cnt = res.get("website_equivalent_experiment_count")
        both_ids = res.get("matching_both_experiment_ids") or []
        both_note = None
        if both_cnt and both_cnt > 0:
            rep = (res.get("filters_applied") or {}).get("is_reporting", "")
            ids_str = ", ".join(f"#{i}" for i in both_ids[:5])
            both_note = (
                f"Plus {both_cnt} mixed-design ('both') experiment{'s' if both_cnt != 1 else ''} "
                f"({ids_str}) that also {'includes' if both_cnt == 1 else 'include'} a {_pretty_val(rep).lower()} condition → {web_cnt} on ConTraSt website"
            )
        hero = {
            "kind": "count",
            "experiment_count": exp_cnt,
            "paper_count": paper_cnt,
            "tags": tags,
            "both_note": both_note,
        }
        chart = _build_find_chart(db, primary)

    elif primary.name in ("summarize_breakdown", "compare_groups"):
        buckets = res.get("buckets") or []
        axis = res.get("group_by") or res.get("compare_by") or ""
        tot_exp = res.get("total_experiment_count")
        tot_papers = res.get("total_paper_count")
        tags = _filter_tags_for_hero(res.get("filters_applied") or {})
        if buckets:
            top = buckets[0]
            hero = {
                "kind": "breakdown",
                "experiment_count": tot_exp,
                "paper_count": tot_papers,
                "axis_label": _AXIS_LABELS.get(axis, axis),
                "top_bucket": _pretty_val(top["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else top["value"],
                "top_count": top["experiment_count"],
                "stats": [
                    {
                        "label": _pretty_val(b["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else b["value"],
                        "value": f"{b['experiment_count']} exp",
                    }
                    for b in buckets[:4]
                ],
                "tags": tags,
            }
            chart_type = "year_trend" if axis == "year" else "bar"
            chart = {
                "type": chart_type,
                "title": f"Number of Experiments by {_AXIS_LABELS.get(axis, axis)}",
                "subtitle": _context_subtitle(res.get("filters_applied") or {}),
                "axis": axis,
                "items": [
                    {
                        "label": _pretty_val(b["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else b["value"],
                        "raw_value": b["value"],
                        "experiments": b["experiment_count"],
                        "papers": b["paper_count"],
                        "highlighted": i == 0 and chart_type != "year_trend",
                    }
                    for i, b in enumerate(buckets[:15])
                ],
            }

    elif primary.name == "get_study_details" and res.get("doi"):
        exps = res.get("experiments") or []
        hero = {
            "kind": "study",
            "doi": res["doi"],
            "title": res.get("title", ""),
            "year": res.get("year"),
            "journal": res.get("journal"),
            "experiment_count": len(exps),
            "tags": [
                {"key": "Year", "value": str(res.get("year", "")), "tone": "slate"},
                {"key": "Journal", "value": str(res.get("journal", "")), "tone": "indigo"},
            ],
        }
        chart = {
            "type": "study_experiments",
            "title": f"Experiments Coded in {res['doi']}",
            "subtitle": res.get("title", ""),
            "items": [
                {
                    "experiment_id": e["experiment_id"],
                    "is_reporting": _pretty_val(e.get("is_reporting", "")),
                    "raw_reporting": e.get("is_reporting", ""),
                    "techniques": e.get("techniques") or [],
                    "consciousness": _pretty_val(e.get("type_of_consciousness", "")),
                    "theory_driven": _pretty_val(e.get("theory_driven", "")),
                }
                for e in exps
            ],
        }

    elif primary.name == "get_experiment_details" and res.get("experiment_id"):
        st = res.get("study") or {}
        hero = {
            "kind": "study",
            "doi": st.get("doi", ""),
            "title": f"Experiment #{res['experiment_id']} — {st.get('title', '')}",
            "year": st.get("year"),
            "journal": st.get("journal"),
            "experiment_count": 1,
            "tags": [
                {"key": "Reporting", "value": _pretty_val(res.get("is_reporting", "")), "tone": "emerald"},
                {"key": "Consciousness", "value": _pretty_val(res.get("type_of_consciousness", "")), "tone": "indigo"},
                {"key": "Technique", "value": ", ".join(res.get("techniques") or []), "tone": "sky"},
            ],
        }
        chart = {
            "type": "study_experiments",
            "title": f"Experiment #{res['experiment_id']} Coding Summary",
            "subtitle": f"{st.get('journal', '')} ({st.get('year', '')})",
            "items": [
                {
                    "experiment_id": res["experiment_id"],
                    "is_reporting": _pretty_val(res.get("is_reporting", "")),
                    "raw_reporting": res.get("is_reporting", ""),
                    "techniques": res.get("techniques") or [],
                    "consciousness": _pretty_val(res.get("type_of_consciousness", "")),
                    "theory_driven": _pretty_val(res.get("theory_driven", "")),
                }
            ],
        }

    elif primary.name == "list_excluded_studies":
        cnt = res.get("count", 0)
        hero = {
            "kind": "count",
            "experiment_count": cnt,
            "paper_count": cnt,
            "custom_unit": "excluded studies",
            "tags": [{"key": "Endpoint", "value": "Excluded Studies", "tone": "rose"}],
            "both_note": None,
        }

    return {"hero": hero, "chart": chart}
