"""Deterministic hero-result and ConTraSt-style chart builders covering all 12 ConTraSt departments."""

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
    "is_ncc": "NCC Status",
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

# Exact (lon, lat) coordinates for all 45 countries represented in ConTraSt
_COUNTRY_COORDS: dict[str, tuple[float, float]] = {
    "Argentina": (-64.0, -34.0),
    "Australia": (134.0, -25.0),
    "Austria": (14.5, 47.5),
    "Belgium": (4.5, 50.8),
    "Brazil": (-51.9, -14.2),
    "Bulgaria": (25.5, 42.7),
    "Canada": (-106.0, 56.0),
    "Chile": (-71.5, -35.7),
    "China": (104.2, 35.9),
    "Colombia": (-74.3, 4.6),
    "Cuba": (-77.8, 21.5),
    "Denmark": (9.5, 56.3),
    "Ecuador": (-78.2, -1.8),
    "Estonia": (25.0, 58.6),
    "Finland": (25.7, 61.9),
    "France": (2.2, 46.2),
    "Germany": (10.5, 51.2),
    "Hong Kong": (114.2, 22.3),
    "Hungary": (19.5, 47.2),
    "India": (79.0, 21.0),
    "Iran": (53.7, 32.4),
    "Ireland": (-8.2, 53.4),
    "Israel": (34.9, 31.0),
    "Italy": (12.6, 41.9),
    "Japan": (138.3, 36.2),
    "Lebanon": (35.9, 33.9),
    "Mexico": (-102.5, 23.6),
    "Netherlands": (5.3, 52.1),
    "New Zealand": (174.9, -40.9),
    "Norway": (8.5, 60.5),
    "Poland": (19.1, 51.9),
    "Portugal": (-8.2, 39.4),
    "Qatar": (51.2, 25.4),
    "Russia": (95.0, 61.5),
    "Serbia": (21.0, 44.0),
    "South Africa": (22.9, -30.6),
    "South Korea": (127.8, 35.9),
    "Spain": (-3.7, 40.5),
    "Sweden": (18.6, 60.1),
    "Switzerland": (8.2, 46.8),
    "Taiwan": (121.0, 23.7),
    "Türkiye": (35.2, 39.0),
    "United Kingdom": (-2.5, 54.0),
    "United States of America": (-98.6, 39.8),
    "Uruguay": (-55.8, -32.5),
}


def _aal_to_lobe(tag: str) -> str:
    t = tag.lower()
    if any(k in t for k in ("frontal", "precentral", "supp_motor", "rolandic", "rectus", "olfactory", "ofc", "paracentral")):
        return "Frontal Lobe"
    if any(k in t for k in ("parietal", "postcentral", "precuneus", "supramarginal", "angular")):
        return "Parietal Lobe"
    if any(k in t for k in ("occipital", "calcarine", "cuneus", "lingual")):
        return "Occipital Lobe"
    if any(k in t for k in ("temporal", "fusiform", "heschl")):
        return "Temporal Lobe"
    if any(k in t for k in ("cingulate", "hippocamp", "amygdala")):
        return "Cingulate & Limbic"
    if any(k in t for k in ("insula", "thalamus", "caudate", "putamen", "pallidum", "accumbens", "vta", "sn_", "raphes", "lc")):
        return "Insular & Subcortical"
    if any(k in t for k in ("cerebel", "vermis")):
        return "Cerebellum"
    return "Other / Subcortical"


def _aggregate_lobes(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_lobe: dict[str, int] = {}
    hl_lobe: str | None = None
    for it in items:
        lobe = _aal_to_lobe(str(it.get("raw_value") or it["label"]))
        by_lobe[lobe] = by_lobe.get(lobe, 0) + int(it.get("experiments", 0))
        if it.get("highlighted"):
            hl_lobe = lobe
    tot = sum(by_lobe.values()) or 1
    return [
        {
            "label": lobe,
            "raw_value": lobe,
            "experiments": cnt,
            "papers": cnt,
            "percentage": round(100.0 * cnt / tot, 1),
            "highlighted": lobe == hl_lobe,
        }
        for lobe, cnt in sorted(by_lobe.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def _pretty_val(val: Any) -> str:
    s = str(val)
    return _PRETTY_VALS.get(s, s.replace("_", " "))


def _filter_tags_for_hero(filters_applied: dict[str, Any]) -> list[dict[str, str]]:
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
        "is_ncc": "amber",
    }
    skip = {"include_both_in_reporting", "atlas_scope"}
    for k, v in filters_applied.items():
        if k in skip or v is None:
            continue
        label = "NCC Only" if (k == "is_ncc" and v is True) else ("Non-NCC" if (k == "is_ncc" and v is False) else _pretty_val(v))
        if k == "atlas_tag" and filters_applied.get("atlas_scope"):
            label = f"{label} ({_pretty_val(filters_applied['atlas_scope'])})"
        elif k == "theory_interpretation" and filters_applied.get("interpretation_relation"):
            label = f"{_pretty_val(filters_applied['interpretation_relation'])} {label}"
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
        if k in ("include_both_in_reporting", "atlas_scope") or v is None:
            continue
        if k == "is_ncc":
            parts.append("NCC Only" if v else "Non-NCC")
        else:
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
        "title": "Theory Support Overview (Pro vs. Challenges)",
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

    context_filters = {
        k: v for k, v in applied.items()
        if k not in (axis, "atlas_scope") and v is not None
    }
    if axis == "atlas_tag":
        if applied.get("atlas_scope", "ncc_only") == "ncc_only":
            context_filters["is_ncc"] = True
        context_filters.setdefault("technique", "fMRI")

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

    bd = db.summarize_breakdown(axis, limit=14, **context_filters)
    tot_ctx = bd.get("total_experiment_count") or 1
    items = [
        {
            "label": _pretty_val(b["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else b["value"],
            "raw_value": b["value"],
            "experiments": b["experiment_count"],
            "papers": b["paper_count"],
            "percentage": b.get("percentage", round(100.0 * b["experiment_count"] / tot_ctx, 1)),
            "highlighted": str(b["value"]).lower() == str(highlight_val).lower(),
        }
        for b in bd["buckets"]
    ]

    if highlight_val and not any(it["highlighted"] for it in items):
        pretty_hl = _pretty_val(highlight_val) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else highlight_val
        ec = res.get("experiment_count", 0)
        items.append(
            {
                "label": pretty_hl,
                "raw_value": highlight_val,
                "experiments": ec,
                "papers": res.get("paper_count", 0),
                "percentage": round(100.0 * ec / tot_ctx, 1),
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
        "supports_pie": axis in ("is_reporting", "type_of_consciousness", "theory_driven", "technique", "stimulus_category", "paradigm_family"),
    }

    if axis == "atlas_tag":
        all_atlas = db.summarize_breakdown("atlas_tag", limit=120, **context_filters)["buckets"]
        all_items = [
            {
                "label": b["value"],
                "raw_value": b["value"],
                "experiments": b["experiment_count"],
                "highlighted": str(b["value"]).lower() == str(highlight_val).lower(),
            }
            for b in all_atlas
        ]
        chart["lobe_items"] = _aggregate_lobes(all_items)
        chart["has_lobe_toggle"] = True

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
                "percentage": b.get("percentage", 0.0),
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
    """Build deterministic `{hero, chart}` payload for any of the 12 ConTraSt departments."""
    ok_traces = [t for t in traces if not t.is_error]
    if not ok_traces:
        return {"hero": None, "chart": None}

    hero: dict[str, Any] | None = None
    chart: dict[str, Any] | None = None

    # 1. Theory Support Overview (only when the final empirical tool call is theory_interpretation)
    last_ok = ok_traces[-1]
    is_final_theory_overview = (
        (last_ok.name == "compare_groups" and last_ok.arguments.get("compare_by") == "theory_interpretation")
        or (last_ok.name == "summarize_breakdown" and last_ok.arguments.get("group_by") == "theory_interpretation")
    )
    if is_final_theory_overview:
        chart = _build_theory_grouped_chart(db, last_ok.result.get("filters_applied") or {})
        top = chart["items"][0] if chart["items"] else None
        if top:
            hero = {
                "kind": "comparison",
                "headline": f"{top['label']} leads with {top['pro']} supporting & {top['challenges']} challenging experiments",
                "stats": [
                    {"label": it["label"], "value": f"{it['pro']} pro / {it['challenges']} ch"}
                    for it in chart["items"]
                ],
                "tags": [],
            }
        return {"hero": hero, "chart": chart}

    primary = ok_traces[-1]
    res = primary.result

    # 2. Theories Comparison (2D cross-tab: parameter x 4 theories)
    if primary.name == "compare_theories_by_parameter":
        param = res.get("parameter", "")
        rel = res.get("interpretation_relation", "pro")
        theories = res.get("theories") or []
        categories = res.get("categories") or []
        pretty_cats = [
            _pretty_val(c) if param in ("is_reporting", "type_of_consciousness", "theory_driven") else c
            for c in categories
        ]
        stats = []
        for th in theories:
            top_b = max(th["breakdown"], key=lambda x: x["experiment_count"]) if th["breakdown"] else None
            if top_b and top_b["experiment_count"] > 0:
                c_lbl = _pretty_val(top_b["category"]) if param in ("is_reporting", "type_of_consciousness", "theory_driven") else top_b["category"]
                stats.append({"label": th["theory"], "value": f"top: {c_lbl} ({top_b['percentage']}%)"})
            else:
                stats.append({"label": th["theory"], "value": f"{th['total_experiments']} exp"})
        hero = {
            "kind": "comparison",
            "headline": f"Comparing {_AXIS_LABELS.get(param, param)} across all four theories ({_pretty_val(rel)})",
            "stats": stats,
            "tags": _filter_tags_for_hero(res.get("filters_applied") or {}),
        }
        chart = {
            "type": "theory_matrix",
            "title": f"Theories Comparison: {_AXIS_LABELS.get(param, param)}",
            "subtitle": f"Experiments {_pretty_val(rel).lower()} each theory · {_context_subtitle(res.get('filters_applied') or {})}",
            "parameter": param,
            "categories": pretty_cats,
            "theories": [
                {
                    "theory": th["theory"],
                    "total_experiments": th["total_experiments"],
                    "total_papers": th["total_papers"],
                    "breakdown": [
                        {
                            "category": _pretty_val(b["category"]) if param in ("is_reporting", "type_of_consciousness", "theory_driven") else b["category"],
                            "experiments": b["experiment_count"],
                            "papers": b["paper_count"],
                            "percentage": b["percentage"],
                        }
                        for b in th["breakdown"]
                    ],
                }
                for th in theories
            ],
        }
        return {"hero": hero, "chart": chart}

    # 3. Trends Over Time / Theory-Driven Over Time (multi-line SVG)
    if primary.name == "get_trends_over_time":
        years = res.get("years") or []
        series = res.get("series") or []
        sby = res.get("series_by", "overall")
        cum_default = bool(res.get("cumulative", False))
        yr_range = res.get("year_range") or ([years[0], years[-1]] if years else [])
        top_s = series[0] if series else None
        hero = {
            "kind": "comparison",
            "headline": (
                f"{_AXIS_LABELS.get(sby, sby)} trends ({yr_range[0]}–{yr_range[1]})"
                if yr_range
                else "Trends over time"
            ),
            "stats": [
                {
                    "label": _pretty_val(s["name"]) if sby in ("theory_driven", "is_reporting", "type_of_consciousness") else s["name"],
                    "value": f"{s['total_experiments']} exp (peak {s['peak_year']})",
                }
                for s in series[:4]
            ],
            "tags": _filter_tags_for_hero(res.get("filters_applied") or {}),
        }
        chart = {
            "type": "multi_line",
            "title": f"Trends Over Time by {_AXIS_LABELS.get(sby, sby)}",
            "subtitle": _context_subtitle(res.get("filters_applied") or {}),
            "years": years,
            "default_cumulative": cum_default,
            "series": [
                {
                    "name": _pretty_val(s["name"]) if sby in ("theory_driven", "is_reporting", "type_of_consciousness") else s["name"],
                    "total": s["total_experiments"],
                    "annual": s["annual"],
                    "cumulative": s["cumulative"],
                }
                for s in series
            ],
        }
        return {"hero": hero, "chart": chart}

    # 4. Timings (ms) & Frequencies (Hz)
    if primary.name in ("get_timings", "get_frequencies"):
        groups = res.get("groups") or []
        unit = res.get("unit", "ms")
        fam = res.get("family", "Temporal")
        gby = res.get("group_by", "finding_type")
        tot_e = res.get("total_experiment_count", 0)
        tot_p = res.get("total_paper_count", 0)
        hero = {
            "kind": "comparison",
            "headline": f"{'Timing' if unit == 'ms' else 'Frequency'} windows across {tot_e} experiments ({tot_p} papers)",
            "stats": [
                {
                    "label": _pretty_val(g["group"]) if gby in ("is_reporting",) else g["group"],
                    "value": f"{g['start_median']}–{g['end_median']} {unit} ({g['experiment_count']} exp)",
                }
                for g in groups[:4]
            ],
            "tags": _filter_tags_for_hero(res.get("filters_applied") or {}),
        }
        chart = {
            "type": "interval_range",
            "title": f"{fam} Intervals ({unit}) by {_AXIS_LABELS.get(gby, gby)}",
            "subtitle": f"Median onset–offset range & min–max span · {_context_subtitle(res.get('filters_applied') or {})}",
            "unit": unit,
            "groups": [
                {
                    "label": _pretty_val(g["group"]) if gby in ("is_reporting",) else g["group"],
                    "experiments": g["experiment_count"],
                    "papers": g["paper_count"],
                    "tags": g["tag_count"],
                    "min": g["start_min"],
                    "q25": g["start_q25"],
                    "start_med": g["start_median"],
                    "end_med": g["end_median"],
                    "q75": g["end_q75"],
                    "max": g["end_max"],
                }
                for g in groups[:12]
            ],
        }
        return {"hero": hero, "chart": chart}

    # 5. Free Queries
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

    # 6. Parameter Distribution Bar / Pie, Journals, Anatomical Findings, World Map
    elif primary.name in ("summarize_breakdown", "compare_groups"):
        buckets = res.get("buckets") or []
        axis = res.get("group_by") or res.get("compare_by") or ""
        tot_exp = res.get("total_experiment_count")
        tot_papers = res.get("total_paper_count")
        applied_f = res.get("filters_applied") or {}
        if axis == "journal" and len(buckets) < 15:
            buckets = db.summarize_breakdown("journal", limit=15, **applied_f).get("buckets") or buckets
        tags = _filter_tags_for_hero(applied_f)
        if buckets:
            top = buckets[0]
            pretty_top = _pretty_val(top["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else top["value"]
            hero = {
                "kind": "breakdown",
                "experiment_count": tot_exp,
                "paper_count": tot_papers,
                "axis_label": _AXIS_LABELS.get(axis, axis),
                "top_bucket": pretty_top,
                "top_count": top["experiment_count"],
                "stats": [
                    {
                        "label": _pretty_val(b["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else b["value"],
                        "value": f"{b['experiment_count']} exp ({b.get('percentage', 0)}%)",
                    }
                    for b in buckets[:4]
                ],
                "tags": tags,
            }
            items = [
                {
                    "label": _pretty_val(b["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else b["value"],
                    "raw_value": b["value"],
                    "experiments": b["experiment_count"],
                    "papers": b["paper_count"],
                    "percentage": b.get("percentage", 0.0),
                    "highlighted": i == 0 and axis != "year",
                }
                for i, b in enumerate(buckets)
            ]

            if axis == "country":
                map_points = []
                for it in items:
                    coords = _COUNTRY_COORDS.get(it["raw_value"])
                    if coords:
                        map_points.append({**it, "lon": coords[0], "lat": coords[1]})
                chart = {
                    "type": "world_map",
                    "title": "Consciousness World Map — Experiments by Country",
                    "subtitle": f"{len(items)} countries · {_context_subtitle(res.get('filters_applied') or {})}",
                    "points": map_points,
                    "items": items[:15],
                }
            elif axis == "year":
                chart = {
                    "type": "year_trend",
                    "title": "Number of Experiments by Publication Year",
                    "subtitle": _context_subtitle(res.get("filters_applied") or {}),
                    "items": items,
                }
            else:
                req_style = res.get("chart_style")
                applied_f = res.get("filters_applied") or {}
                sb_clean = db.get_parameter_sunburst(axis, website_both_mode=False, **applied_f).get("items") or []
                sb_web = db.get_parameter_sunburst(axis, website_both_mode=True, **applied_f).get("items") or []
                has_both_diff = (
                    applied_f.get("is_reporting") in ("report", "no_report")
                    or applied_f.get("type_of_consciousness") in ("content", "state")
                )
                default_pie = (req_style == "pie") or (
                    req_style is None and axis in ("is_reporting", "type_of_consciousness", "theory_driven") and len(items) <= 5
                )
                chart = {
                    "type": "bar",
                    "default_view": "pie" if default_pie else "bar",
                    "supports_pie": True,
                    "title": f"Distribution by {_AXIS_LABELS.get(axis, axis)}",
                    "subtitle": _context_subtitle(applied_f),
                    "axis": axis,
                    "items": items[:15],
                }
                if sb_clean:
                    chart["sunburst_items"] = sb_clean
                    chart["sunburst_website_items"] = sb_web
                    chart["has_sunburst"] = True
                    if has_both_diff:
                        chart["has_website_toggle"] = True
                        web_f = dict(applied_f)
                        if web_f.get("is_reporting") in ("report", "no_report"):
                            web_f["include_both_in_reporting"] = True
                        web_bd = db.summarize_breakdown(axis, limit=15, **web_f)
                        chart["website_items"] = [
                            {
                                "label": _pretty_val(b["value"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else b["value"],
                                "raw_value": b["value"],
                                "experiments": b["experiment_count"],
                                "papers": b["paper_count"],
                                "percentage": b.get("percentage", 0.0),
                                "highlighted": i == 0,
                            }
                            for i, b in enumerate(web_bd["buckets"])
                        ]
                if axis == "atlas_tag":
                    chart["lobe_items"] = _aggregate_lobes(items)
                    chart["has_lobe_toggle"] = True

    elif primary.name == "get_parameter_sunburst":
        axis = res.get("parameter") or ""
        sb_items = res.get("items") or []
        applied_f = res.get("filters_applied") or {}
        tags = _filter_tags_for_hero(applied_f)
        if sb_items:
            top = sb_items[0]
            pretty_top = _pretty_val(top["label"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else top["label"]
            hero = {
                "kind": "breakdown",
                "experiment_count": sum(it["total"] for it in sb_items),
                "paper_count": None,
                "axis_label": _AXIS_LABELS.get(axis, axis),
                "top_bucket": pretty_top,
                "top_count": top["total"],
                "stats": [
                    {
                        "label": _pretty_val(it["label"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else it["label"],
                        "value": f"{it['total']} exp",
                    }
                    for it in sb_items[:4]
                ],
                "tags": tags,
            }
            sb_web = db.get_parameter_sunburst(axis, website_both_mode=True, **applied_f).get("items") or sb_items
            chart = {
                "type": "bar",
                "default_view": "pie",
                "supports_pie": True,
                "has_sunburst": True,
                "title": f"Distribution by {_AXIS_LABELS.get(axis, axis)} across Theories",
                "subtitle": _context_subtitle(applied_f),
                "axis": axis,
                "items": [
                    {
                        "label": _pretty_val(it["label"]) if axis in ("is_reporting", "type_of_consciousness", "theory_driven") else it["label"],
                        "raw_value": it["label"],
                        "experiments": it["total"],
                        "papers": it["total"],
                        "percentage": 0.0,
                        "highlighted": i == 0,
                    }
                    for i, it in enumerate(sb_items[:15])
                ],
                "sunburst_items": sb_items,
                "sunburst_website_items": sb_web,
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
