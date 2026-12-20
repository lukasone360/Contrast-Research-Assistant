"""Tool JSON schemas and safe dispatcher connecting LLM tool calls to ContrastDB."""

from __future__ import annotations

import json
from typing import Any

from .query import ContrastDB, ValidationError

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "find_experiments",
            "description": (
                "Search ConTraSt experiments using validated filters. Returns exact distinct paper_count, "
                "experiment_count, matching IDs/DOIs, filters_applied, boundary_notes, and a preview list."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "is_reporting": {
                        "type": "string",
                        "enum": ["report", "no_report", "both"],
                        "description": "Reporting design filter.",
                    },
                    "include_both_in_reporting": {
                        "type": "boolean",
                        "description": "Default false (excludes 'both' from report/no_report to avoid double-counting). Set true only to match the website toggle.",
                    },
                    "type_of_consciousness": {
                        "type": "string",
                        "enum": ["content", "state", "both"],
                    },
                    "theory_driven": {
                        "type": "string",
                        "enum": ["driven", "mentioning", "post-hoc"],
                    },
                    "type_of_experiment": {
                        "type": "string",
                        "enum": ["Neuroscientific", "Behavioral", "Both"],
                    },
                    "theory_interpretation": {
                        "type": "string",
                        "description": "Theory supported or challenged by the findings: GNW, FOT, IIT, or HOT. ALWAYS use this (NOT driven_by_theory) for questions about supporting ('pro') or challenging ('challenges') a theory.",
                    },
                    "interpretation_relation": {
                        "type": "string",
                        "enum": ["pro", "challenges"],
                        "description": "Whether the experiment supports ('pro') or challenges ('challenges') theory_interpretation.",
                    },
                    "driven_by_theory": {
                        "type": "string",
                        "description": "Theory that motivated the study design in advance (GNW, FOT, IIT, or HOT). Do NOT pair with interpretation_relation; use theory_interpretation for support/challenge questions.",
                    },
                    "technique": {
                        "type": "string",
                        "description": "Exact technique name from vocabulary (e.g. fMRI, EEG, MEG, TMS, Intracranial EEG).",
                    },
                    "paradigm": {
                        "type": "string",
                        "description": "Exact paradigm name from vocabulary.",
                    },
                    "paradigm_family": {
                        "type": "string",
                        "description": "Parent paradigm family from vocabulary (e.g. Masking, Binocular Rivalry, Oddball).",
                    },
                    "task": {"type": "string", "description": "Exact task type from vocabulary."},
                    "stimulus_modality": {"type": "string", "description": "Stimulus modality (e.g. Visual, Auditory, Tactile)."},
                    "stimulus_category": {"type": "string", "description": "Exact stimulus category from vocabulary."},
                    "sample_type": {"type": "string", "description": "Population type (e.g. healthy_adults, patients, non_human)."},
                    "consciousness_measure": {"type": "string", "description": "Consciousness measure type (e.g. Objective, Subjective, Both, None)."},
                    "measure_type": {"type": "string", "description": "Neural/analysis measure type (e.g. BOLD, ERP, Decoding, Connectivity)."},
                    "finding_family": {
                        "type": "string",
                        "enum": ["Spatial Areas", "Temporal", "Frequency", "Miscellaneous"],
                    },
                    "finding_type": {"type": "string", "description": "Exact FindingTag type from vocabulary (e.g. P300, VAN, Frontal, Gamma)."},
                    "atlas_tag": {
                        "type": "string",
                        "description": "Exact AAL anatomical region tag from vocabulary (e.g. Insula, Precuneus, Precentral).",
                    },
                    "atlas_scope": {
                        "type": "string",
                        "enum": ["ncc_only", "any_fmri_tag", "text_search"],
                        "description": "Boundary for atlas_tag matching. Default 'ncc_only' (fMRI Spatial Areas is_NCC=True). Use 'any_fmri_tag' to include non-NCC fMRI tags, or 'text_search' to match mentions in summaries/notes across all techniques.",
                    },
                    "is_ncc": {
                        "type": "boolean",
                        "description": "Filter FindingTags by is_NCC (used when atlas_tag is not set).",
                    },
                    "year_min": {"type": "integer", "description": "Minimum publication year (inclusive)."},
                    "year_max": {"type": "integer", "description": "Maximum publication year (inclusive)."},
                    "journal": {"type": "string", "description": "Exact journal name from vocabulary."},
                    "country": {"type": "string", "description": "Affiliation country name."},
                    "author": {"type": "string", "description": "Author name substring (e.g. Mudrik)."},
                    "text_query": {"type": "string", "description": "Free-text search across title, summary, and notes."},
                    "limit": {"type": "integer", "description": "Max rows in experiments_preview (positive integer, default 25; omit for default)."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_experiment_details",
            "description": "Fetch the full coded record for a single experiment by numeric experiment_id, including all notes and FindingTags.",
            "parameters": {
                "type": "object",
                "properties": {
                    "experiment_id": {"type": "integer", "description": "ConTraSt experiment ID."}
                },
                "required": ["experiment_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_study_details",
            "description": "Fetch study bibliographic metadata and all experiments belonging to a paper DOI.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doi": {"type": "string", "description": "Paper DOI (e.g. 10.1371/journal.pbio.0030265)."}
                },
                "required": ["doi"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_breakdown",
            "description": "Group matching experiments by an axis (trends over years, reporting, techniques, theories, paradigm families, atlas tags, journals, etc.) returning distinct paper and experiment counts per bucket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {
                        "type": "string",
                        "enum": list(ContrastDB.GROUP_BY_FIELDS),
                        "description": "Dimension to group by.",
                    },
                    "is_reporting": {"type": "string", "enum": ["report", "no_report", "both"]},
                    "include_both_in_reporting": {
                        "type": "boolean",
                        "description": "Only applies when is_reporting filter is set; for combined report/no_report website counts use find_experiments(is_reporting=..., include_both_in_reporting=True).",
                    },
                    "type_of_consciousness": {"type": "string", "enum": ["content", "state", "both"]},
                    "theory_driven": {"type": "string", "enum": ["driven", "mentioning", "post-hoc"]},
                    "theory_interpretation": {"type": "string"},
                    "interpretation_relation": {"type": "string", "enum": ["pro", "challenges"]},
                    "technique": {"type": "string"},
                    "paradigm_family": {"type": "string"},
                    "atlas_tag": {"type": "string"},
                    "atlas_scope": {"type": "string", "enum": ["ncc_only", "any_fmri_tag", "text_search"]},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "limit": {"type": "integer", "description": "Max buckets returned (positive integer, default 50; omit for default)."},
                    "chart_style": {
                        "type": "string",
                        "enum": ["bar", "pie"],
                        "description": "Visual preference hint: set 'pie' when the user asks for a pie chart, percentages, or proportional shares.",
                    },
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
            "description": "Compare groups side-by-side under shared filters (e.g. 'theory_interpretation' for pro vs challenges per theory, or 'is_reporting' for report vs no_report vs both).",
            "parameters": {
                "type": "object",
                "properties": {
                    "compare_by": {
                        "type": "string",
                        "enum": list(ContrastDB.GROUP_BY_FIELDS),
                        "description": "Axis to compare across.",
                    },
                    "is_reporting": {"type": "string", "enum": ["report", "no_report", "both"]},
                    "type_of_consciousness": {"type": "string", "enum": ["content", "state", "both"]},
                    "theory_driven": {"type": "string", "enum": ["driven", "mentioning", "post-hoc"]},
                    "technique": {"type": "string"},
                    "paradigm_family": {"type": "string"},
                    "atlas_tag": {"type": "string"},
                    "atlas_scope": {"type": "string", "enum": ["ncc_only", "any_fmri_tag", "text_search"]},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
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
            "description": (
                "Cross-tabulate a parameter (e.g. technique, is_reporting, type_of_consciousness, theory_driven, "
                "paradigm_family, stimulus_category, journal, country, atlas_tag) side-by-side across all four consciousness "
                "theories (GNW, FOT, IIT, HOT), returning counts and percentages within each theory (ConTraSt 'Theories Comparison')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "parameter": {
                        "type": "string",
                        "enum": list(ContrastDB.THEORY_COMPARE_PARAMETERS),
                        "description": "Parameter to compare across GNW, FOT, IIT, and HOT.",
                    },
                    "interpretation_relation": {
                        "type": "string",
                        "enum": ["pro", "challenges"],
                        "description": "Default 'pro' (experiments supporting each theory). Use 'challenges' for challenging experiments.",
                    },
                    "technique": {"type": "string"},
                    "is_reporting": {"type": "string", "enum": ["report", "no_report", "both"]},
                    "type_of_consciousness": {"type": "string", "enum": ["content", "state", "both"]},
                    "theory_driven": {"type": "string", "enum": ["driven", "mentioning", "post-hoc"]},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "limit": {"type": "integer", "description": "Max top categories to compare (default 8)."},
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
            "description": (
                "Analyze annual and cumulative publication trends across years, optionally split into multiple series "
                "(by theory_interpretation, theory_driven, is_reporting, type_of_consciousness, technique, or overall). "
                "Use for 'Trends Over Time' and 'Theory-Driven Over Time' questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "series_by": {
                        "type": "string",
                        "enum": list(ContrastDB.TREND_SERIES_BY),
                        "description": "How to split trend lines over years (default 'theory_interpretation'). Use 'theory_driven' for theory-driven vs post-hoc trends.",
                    },
                    "cumulative": {
                        "type": "boolean",
                        "description": "Default false (annual counts). Set true if user asks for cumulative growth over time.",
                    },
                    "interpretation_relation": {
                        "type": "string",
                        "enum": ["pro", "challenges"],
                        "description": "Used when series_by='theory_interpretation' (default 'pro').",
                    },
                    "technique": {"type": "string"},
                    "is_reporting": {"type": "string", "enum": ["report", "no_report", "both"]},
                    "type_of_consciousness": {"type": "string", "enum": ["content", "state", "both"]},
                    "theory_driven": {"type": "string", "enum": ["driven", "mentioning", "post-hoc"]},
                    "theory_interpretation": {"type": "string"},
                    "paradigm_family": {"type": "string"},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "top_n": {"type": "integer", "description": "Max trend lines returned (default 6)."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_timings",
            "description": (
                "Analyze Temporal FindingTag onset-offset timing intervals in milliseconds (e.g. VAN, P300, N2pc, Recurrent Processing) "
                "grouped by finding_type, theory_interpretation, is_ncc, technique, or is_reporting (ConTraSt 'Timings' department)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {
                        "type": "string",
                        "enum": list(ContrastDB.SIGNAL_GROUP_BY),
                        "description": "Dimension to group timing windows by (default 'finding_type'). Use 'theory_interpretation' to compare NCC timing across theories.",
                    },
                    "finding_type": {"type": "string", "description": "Filter to a specific Temporal tag (e.g. P300, VAN, N1, P1, N2pc)."},
                    "theory_interpretation": {"type": "string", "description": "Theory code: GNW, FOT, IIT, or HOT."},
                    "interpretation_relation": {"type": "string", "enum": ["pro", "challenges"]},
                    "technique": {"type": "string"},
                    "is_ncc": {"type": "boolean", "description": "True for NCC-only temporal findings, False for non-NCC."},
                    "is_reporting": {"type": "string", "enum": ["report", "no_report", "both"]},
                    "type_of_consciousness": {"type": "string", "enum": ["content", "state", "both"]},
                    "theory_driven": {"type": "string", "enum": ["driven", "mentioning", "post-hoc"]},
                    "limit": {"type": "integer", "description": "Max groups returned (default 12)."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_frequencies",
            "description": (
                "Analyze Frequency FindingTag Hz bands (Alpha, Beta, Gamma, Theta, Delta) "
                "grouped by finding_type, theory_interpretation, is_ncc, technique, or is_reporting (ConTraSt 'Frequencies' department)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {
                        "type": "string",
                        "enum": list(ContrastDB.SIGNAL_GROUP_BY),
                        "description": "Dimension to group frequency bands by (default 'finding_type').",
                    },
                    "finding_type": {"type": "string", "description": "Filter to a specific frequency band (Alpha, Beta, Gamma, Theta, Delta)."},
                    "theory_interpretation": {"type": "string", "description": "Theory code: GNW, FOT, IIT, or HOT."},
                    "interpretation_relation": {"type": "string", "enum": ["pro", "challenges"]},
                    "technique": {"type": "string"},
                    "is_ncc": {"type": "boolean", "description": "True for NCC-only frequency findings, False for non-NCC."},
                    "is_reporting": {"type": "string", "enum": ["report", "no_report", "both"]},
                    "type_of_consciousness": {"type": "string", "enum": ["content", "state", "both"]},
                    "theory_driven": {"type": "string", "enum": ["driven", "mentioning", "post-hoc"]},
                    "limit": {"type": "integer", "description": "Max groups returned (default 12)."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_vocabulary",
            "description": "Look up exact allowed controlled-vocabulary values for a field before querying.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Vocabulary category (e.g. atlas_tags, techniques, paradigm_families, paradigms, finding_types, finding_families, measures, tasks, stimuli_categories, populations, journals).",
                    },
                    "search": {"type": "string", "description": "Optional substring filter."},
                    "limit": {"type": "integer", "description": "Max items returned (default 100)."},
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
            "description": "List studies recorded in ConTraSt's excluded_studies endpoint and their exclusion reasons.",
            "parameters": {
                "type": "object",
                "properties": {
                    "search": {"type": "string", "description": "Optional substring filter on title, DOI, or exclusion reason."}
                },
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
