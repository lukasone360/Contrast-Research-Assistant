"""Tool JSON schemas and safe dispatcher connecting LLM tool calls to ContrastDB."""

from __future__ import annotations

import json
from typing import Any

from .query import ContrastDB, ValidationError

_REPORTING_ENUM = ["report", "no_report", "both"]
_TOC_ENUM = ["content", "state", "both"]
_TD_ENUM = ["driven", "mentioning", "post-hoc"]
_REL_ENUM = ["pro", "challenges"]
_FF_ENUM = ["Spatial Areas", "Temporal", "Frequency", "Miscellaneous"]
_ATLAS_SCOPE_ENUM = ["ncc_only", "any_fmri_tag", "text_search"]
_OPT_REP = {"type": "string", "enum": _REPORTING_ENUM, "description": "Optional; omit unless filtering by reporting."}
_OPT_TOC = {"type": "string", "enum": _TOC_ENUM, "description": "Optional; omit unless filtering by content/state."}
_OPT_TD = {"type": "string", "enum": _TD_ENUM, "description": "Optional; omit unless filtering by theory-driven/post-hoc."}
_OPT_MIN = {"type": "integer", "description": "Optional; omit unless user specifies a minimum count."}
_CM_ENUM = ["Objective", "Subjective", "Condition Assessment", "State Induction Assessment", "Sleep Monitoring", "None"]
_OPT_CM = {"type": "string", "enum": _CM_ENUM, "description": "Optional; how consciousness was measured (Objective/Subjective/etc.)."}
_OPT_MT = {"type": "string", "description": "Optional; neural/analysis measure (BOLD, ERP, Decoding, Connectivity)."}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "find_experiments",
            "description": "Search ConTraSt experiments with validated filters; returns distinct paper_count, experiment_count, IDs/DOIs, boundary notes, and preview.",
            "parameters": {
                "type": "object",
                "properties": {
                    "is_reporting": _OPT_REP,
                    "include_both_in_reporting": {
                        "type": "boolean",
                        "description": "Default false (excludes 'both'). Set true only to match website toggle.",
                    },
                    "type_of_consciousness": _OPT_TOC,
                    "theory_driven": _OPT_TD,
                    "type_of_experiment": {"type": "string", "enum": ["Neuroscientific", "Behavioral", "Both"]},
                    "theory_interpretation": {
                        "type": "string",
                        "description": "Theory supported/challenged: GNW, FOT, IIT, or HOT (not driven_by_theory).",
                    },
                    "interpretation_relation": {"type": "string", "enum": _REL_ENUM},
                    "driven_by_theory": {
                        "type": "string",
                        "description": "Pre-study motivating theory (GNW/FOT/IIT/HOT); never pair with interpretation_relation.",
                    },
                    "technique": {"type": "string"},
                    "paradigm": {"type": "string"},
                    "paradigm_family": {"type": "string"},
                    "task": {"type": "string"},
                    "stimulus_modality": {"type": "string"},
                    "stimulus_category": {"type": "string"},
                    "sample_type": {"type": "string"},
                    "consciousness_measure": _OPT_CM,
                    "measure_type": _OPT_MT,
                    "finding_family": {"type": "string", "enum": _FF_ENUM},
                    "finding_type": {"type": "string"},
                    "atlas_tag": {"type": "string", "description": "AAL anatomical region tag (fMRI Spatial Areas)."},
                    "atlas_scope": {
                        "type": "string",
                        "enum": _ATLAS_SCOPE_ENUM,
                        "description": "Default 'ncc_only' (fMRI is_NCC=True); 'any_fmri_tag'; or 'text_search' across all techniques.",
                    },
                    "is_ncc": {"type": "boolean", "description": "Defaults true for FindingTag filters; false for non-NCC only."},
                    "include_non_ncc": {"type": "boolean", "description": "Default false; true combines NCC + non-NCC tags."},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "journal": {"type": "string"},
                    "country": {"type": "string"},
                    "author": {"type": "string"},
                    "text_query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_experiment_details",
            "description": "Fetch full coded record for one experiment_id (notes + FindingTags).",
            "parameters": {
                "type": "object",
                "properties": {"experiment_id": {"type": "integer"}},
                "required": ["experiment_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_study_details",
            "description": "Fetch study bibliographic metadata and all experiments for a paper DOI.",
            "parameters": {
                "type": "object",
                "properties": {"doi": {"type": "string"}},
                "required": ["doi"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_breakdown",
            "description": "Group matching experiments by an axis with distinct paper/experiment counts. Set split_by_interpretation=true for pro vs challenges per bucket (Parameter Distribution Bar).",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {"type": "string", "enum": list(ContrastDB.GROUP_BY_FIELDS)},
                    "split_by_interpretation": {
                        "type": "boolean",
                        "description": "True splits each bucket into pro vs challenges side-by-side.",
                    },
                    "is_reporting": _OPT_REP,
                    "include_both_in_reporting": {"type": "boolean"},
                    "type_of_consciousness": _OPT_TOC,
                    "theory_driven": _OPT_TD,
                    "theory_interpretation": {"type": "string"},
                    "interpretation_relation": {"type": "string", "enum": _REL_ENUM},
                    "technique": {"type": "string"},
                    "paradigm_family": {"type": "string"},
                    "task": {"type": "string"},
                    "stimulus_modality": {"type": "string"},
                    "stimulus_category": {"type": "string"},
                    "sample_type": {"type": "string"},
                    "consciousness_measure": _OPT_CM,
                    "measure_type": _OPT_MT,
                    "finding_family": {"type": "string", "enum": _FF_ENUM},
                    "finding_type": {"type": "string"},
                    "is_ncc": {"type": "boolean"},
                    "include_non_ncc": {"type": "boolean"},
                    "atlas_tag": {"type": "string"},
                    "atlas_scope": {"type": "string", "enum": _ATLAS_SCOPE_ENUM},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "min_experiments": _OPT_MIN,
                    "limit": {"type": "integer"},
                    "chart_style": {"type": "string", "enum": ["bar", "pie"]},
                },
                "required": ["group_by"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_groups",
            "description": "Compare groups side-by-side (use compare_by='theory_interpretation' for 4-theory pro vs challenges overview).",
            "parameters": {
                "type": "object",
                "properties": {
                    "compare_by": {"type": "string", "enum": list(ContrastDB.GROUP_BY_FIELDS)},
                    "split_by_interpretation": {"type": "boolean"},
                    "is_reporting": _OPT_REP,
                    "type_of_consciousness": _OPT_TOC,
                    "theory_driven": _OPT_TD,
                    "theory_interpretation": {"type": "string"},
                    "interpretation_relation": {"type": "string", "enum": _REL_ENUM},
                    "technique": {"type": "string"},
                    "paradigm_family": {"type": "string"},
                    "task": {"type": "string"},
                    "stimulus_modality": {"type": "string"},
                    "stimulus_category": {"type": "string"},
                    "finding_family": {"type": "string", "enum": _FF_ENUM},
                    "finding_type": {"type": "string"},
                    "atlas_tag": {"type": "string"},
                    "atlas_scope": {"type": "string", "enum": _ATLAS_SCOPE_ENUM},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "min_experiments": _OPT_MIN,
                    "limit": {"type": "integer"},
                },
                "required": ["compare_by"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_theories_by_parameter",
            "description": "Cross-tabulate a parameter across GNW, FOT, IIT, and HOT with counts and percentages (Theories Comparison).",
            "parameters": {
                "type": "object",
                "properties": {
                    "parameter": {"type": "string", "enum": list(ContrastDB.THEORY_COMPARE_PARAMETERS)},
                    "interpretation_relation": {"type": "string", "enum": _REL_ENUM},
                    "technique": {"type": "string"},
                    "is_reporting": _OPT_REP,
                    "type_of_consciousness": _OPT_TOC,
                    "theory_driven": _OPT_TD,
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "min_experiments": _OPT_MIN,
                    "limit": {"type": "integer"},
                },
                "required": ["parameter"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_parameter_sunburst",
            "description": "Two-ring Parameter Distribution Pie sunburst: inner=parameter, outer=theory combinations (GWT/FOT/IIT/HOT).",
            "parameters": {
                "type": "object",
                "properties": {
                    "parameter": {
                        "type": "string",
                        "enum": [f for f in ContrastDB.GROUP_BY_FIELDS if f not in ("year", "theory_interpretation")],
                    },
                    "interpretation_relation": {"type": "string", "enum": _REL_ENUM},
                    "is_reporting": _OPT_REP,
                    "type_of_consciousness": _OPT_TOC,
                    "theory_driven": _OPT_TD,
                    "technique": {"type": "string"},
                    "min_experiments": _OPT_MIN,
                    "limit": {"type": "integer"},
                },
                "required": ["parameter"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_trends_over_time",
            "description": "Annual or cumulative publication trends across years split by series_by (Trends Over Time / Theory-Driven Over Time).",
            "parameters": {
                "type": "object",
                "properties": {
                    "series_by": {"type": "string", "enum": list(ContrastDB.TREND_SERIES_BY)},
                    "cumulative": {"type": "boolean", "description": "Default false (annual); true for cumulative growth."},
                    "interpretation_relation": {"type": "string", "enum": _REL_ENUM},
                    "technique": {"type": "string"},
                    "is_reporting": _OPT_REP,
                    "type_of_consciousness": _OPT_TOC,
                    "theory_driven": _OPT_TD,
                    "theory_interpretation": {"type": "string"},
                    "paradigm_family": {"type": "string"},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "min_experiments": _OPT_MIN,
                    "top_n": {"type": "integer"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_timings",
            "description": "Temporal FindingTag onset-offset intervals in ms (P300, VAN, N1, N170, N2pc, P1, CNV, Early/Late/Prestimulus Components). Defaults is_ncc=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {"type": "string", "enum": list(ContrastDB.SIGNAL_GROUP_BY)},
                    "finding_type": {"type": "string"},
                    "finding_types": {"type": "array", "items": {"type": "string"}},
                    "theory_interpretation": {"type": "string"},
                    "interpretation_relation": {"type": "string", "enum": _REL_ENUM},
                    "technique": {"type": "string"},
                    "techniques": {"type": "array", "items": {"type": "string"}},
                    "is_ncc": {"type": "boolean"},
                    "include_non_ncc": {"type": "boolean"},
                    "is_reporting": _OPT_REP,
                    "type_of_consciousness": _OPT_TOC,
                    "theory_driven": _OPT_TD,
                    "limit": {"type": "integer"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_frequencies",
            "description": "Frequency FindingTag Hz bands (Alpha, Beta, Gamma, Theta, Delta). Always use for frequency questions. Defaults is_ncc=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {"type": "string", "enum": list(ContrastDB.SIGNAL_GROUP_BY)},
                    "finding_type": {"type": "string"},
                    "finding_types": {"type": "array", "items": {"type": "string"}},
                    "theory_interpretation": {"type": "string"},
                    "interpretation_relation": {"type": "string", "enum": _REL_ENUM},
                    "technique": {"type": "string"},
                    "techniques": {"type": "array", "items": {"type": "string"}},
                    "is_ncc": {"type": "boolean"},
                    "include_non_ncc": {"type": "boolean"},
                    "is_reporting": _OPT_REP,
                    "type_of_consciousness": _OPT_TOC,
                    "theory_driven": _OPT_TD,
                    "limit": {"type": "integer"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_vocabulary",
            "description": "Look up exact controlled-vocabulary values for a category (atlas_tags, techniques, paradigm_families, finding_types, tasks, measures, journals, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "search": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["category"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_excluded_studies",
            "description": "List ConTraSt excluded studies and exclusion reasons.",
            "parameters": {
                "type": "object",
                "properties": {"search": {"type": "string"}},
                "additionalProperties": False,
            },
        },
    },
]


class ToolDispatcher:
    """Safely executes validated read-only tool calls against ContrastDB."""

    def __init__(self, db: ContrastDB):
        self.db = db
        self._handlers = {
            "find_experiments": self.db.find_experiments,
            "get_experiment_details": self.db.get_experiment_details,
            "get_study_details": self.db.get_study_details,
            "summarize_breakdown": self.db.summarize_breakdown,
            "compare_groups": self.db.compare_groups,
            "compare_theories_by_parameter": self.db.compare_theories_by_parameter,
            "get_parameter_sunburst": self.db.get_parameter_sunburst,
            "get_trends_over_time": self.db.get_trends_over_time,
            "get_timings": self.db.get_timings,
            "get_frequencies": self.db.get_frequencies,
            "list_vocabulary": self.db.list_vocabulary,
            "list_excluded_studies": self.db.list_excluded_studies,
        }

    def execute(self, name: str, arguments: dict[str, Any] | str) -> tuple[dict[str, Any], bool]:
        """Run a tool call and return (json_serializable_result, is_error)."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return {"error": "invalid_json_arguments", "message": str(exc)}, True

        if not isinstance(arguments, dict):
            return {"error": "invalid_arguments", "message": "Tool arguments must be a JSON object."}, True

        handler = self._handlers.get(name)
        if handler is None:
            return {
                "error": "unknown_tool",
                "message": f"Unknown tool '{name}'. Available tools: {', '.join(sorted(self._handlers))}",
            }, True

        try:
            result = handler(**arguments)
            if result is None:
                return {"found": False, "message": "No matching record found."}, False
            return self._compact_for_llm(name, result), False
        except ValidationError as exc:
            return {
                "error": "validation_error",
                "field": exc.field,
                "invalid_value": exc.value,
                "suggestions": exc.suggestions,
                "allowed_sample": exc.allowed_sample[:15],
                "message": str(exc),
            }, True
        except TypeError as exc:
            return {"error": "invalid_parameter", "message": str(exc)}, True

    @staticmethod
    def _compact_for_llm(name: str, result: dict[str, Any]) -> dict[str, Any]:
        """Keep exact counts/metadata while trimming huge ID/preview lists so local 4k-ctx models don't overflow."""
        if name != "find_experiments":
            return result
        out = dict(result)
        ids = out.get("matching_experiment_ids", [])
        dois = out.get("matching_dois", [])
        preview = out.get("experiments_preview", [])
        if len(ids) > 25:
            out["matching_experiment_ids"] = ids[:25]
            out["matching_experiment_ids_truncated"] = True
        if len(dois) > 25:
            out["matching_dois"] = dois[:25]
            out["matching_dois_truncated"] = True
        if len(preview) > 5:
            out["experiments_preview"] = preview[:5]
            out["preview_truncated"] = True
        if out.get("preview_truncated"):
            out["preview_note"] = (
                f"Showing only {len(out['experiments_preview'])} sample rows out of {out.get('experiment_count')} matching experiments. "
                "Do NOT count, estimate, or mention subgroup splits (e.g. X report / Y no-report) from this sample; "
                "call summarize_breakdown or compare_groups if subgroup counts are needed."
            )
        return out
