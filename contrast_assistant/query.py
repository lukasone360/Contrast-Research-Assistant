"""Deterministic, vocabulary-validated query and aggregation engine over a ConTraSt SQLite snapshot."""

from __future__ import annotations

import difflib
import json
import sqlite3
import statistics
from pathlib import Path
from typing import Any

from .sync import DEFAULT_DATA_DIR, canonical_theory_code


class ValidationError(ValueError):
    """Raised when a query argument is outside ConTraSt's controlled vocabulary."""

    def __init__(self, field: str, value: str, allowed_sample: list[str] | None = None, suggestions: list[str] | None = None):
        self.field = field
        self.value = value
        self.allowed_sample = allowed_sample or []
        self.suggestions = suggestions or []
        msg = f"Invalid value {value!r} for '{field}'."
        if self.suggestions:
            msg += f" Did you mean: {', '.join(self.suggestions)}?"
        elif self.allowed_sample:
            preview = ", ".join(self.allowed_sample[:12])
            suffix = f" ... ({len(self.allowed_sample)} total)" if len(self.allowed_sample) > 12 else ""
            msg += f" Allowed values: {preview}{suffix}."
        super().__init__(msg)


def resolve_latest_db_path(data_dir: Path | str = DEFAULT_DATA_DIR) -> Path:
    latest_file = Path(data_dir) / "latest.json"
    if not latest_file.exists():
        raise FileNotFoundError(
            f"No ConTraSt snapshot found at {latest_file}. Run `python -m contrast_assistant sync` first."
        )
    meta = json.loads(latest_file.read_text(encoding="utf-8"))
    db_path = Path(meta["db_path"])
    if not db_path.exists():
        raise FileNotFoundError(f"Snapshot DB missing at {db_path}. Re-run sync.")
    return db_path


class ContrastDB:
    """Read-only validated query interface over a synced ConTraSt SQLite snapshot."""

    ATLAS_SCOPES = ("ncc_only", "any_fmri_tag", "text_search")
    GROUP_BY_FIELDS = (
        "year",
        "is_reporting",
        "type_of_consciousness",
        "theory_driven",
        "type_of_experiment",
        "technique",
        "theory_interpretation",
        "driven_by_theory",
        "paradigm_family",
        "paradigm",
        "stimulus_category",
        "stimulus_modality",
        "finding_family",
        "finding_type",
        "atlas_tag",
        "task",
        "measure_type",
        "consciousness_measure",
        "journal",
        "country",
        "sample_type",
    )

    _FINDING_TYPE_SHORTHAND: dict[str, str] = {
        "early": "Early Components",
        "early component": "Early Components",
        "late": "Late Components",
        "late component": "Late Components",
        "intermediate": "Intermediate Components",
        "intermediate component": "Intermediate Components",
        "prestimulus": "Prestimulus Components",
        "pre-stimulus": "Prestimulus Components",
        "prestimulus component": "Prestimulus Components",
    }

    def __init__(self, db_path: Path | str | None = None, data_dir: Path | str = DEFAULT_DATA_DIR):
        self.db_path = Path(db_path) if db_path is not None else resolve_latest_db_path(data_dir)
        self._conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._meta = self._load_meta()
        self._vocab_cache: dict[str, dict[str, str]] = {}

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ContrastDB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    _JOURNAL_ALIASES: dict[str, str] = {
        "neuroimage": "NeuroImage",
        "j. neurosci.": "Journal of Neuroscience",
        "the journal of neuroscience": "Journal of Neuroscience",
        "cereb. cortex": "Cerebral Cortex",
        "curr. biol.": "Current Biology",
        "clin. neurophysiol.": "Clinical Neurophysiology",
        "eur. j. neurosci.": "European Journal of Neuroscience",
        "front. neurosci.": "Frontiers in Neuroscience",
        "front. psychol.": "Frontiers in Psychology",
        "front. syst. neurosci.": "Frontiers in Systems Neuroscience",
        "hum. brain mapp.": "Human Brain Mapping",
        "neurosci. conscious.": "Neuroscience of Consciousness",
        "plos biology": "PLoS Biology",
        "plos one": "PLoS ONE",
        "behav. brain res.": "Behavioural Brain Research",
    }

    @classmethod
    def _canonical_journal(cls, name: str | None) -> str:
        if not name:
            return "Unknown"
        s = name.strip()
        return cls._JOURNAL_ALIASES.get(s.lower(), s)

    def _load_meta(self) -> dict[str, Any]:
        rows = self._conn.execute("SELECT key, value FROM snapshot_meta").fetchall()
        meta: dict[str, Any] = {}
        for r in rows:
            try:
                meta[r["key"]] = json.loads(r["value"])
            except json.JSONDecodeError:
                meta[r["key"]] = r["value"]
        return meta

    @property
    def snapshot_date(self) -> str:
        return str(self._meta.get("snapshot_date", "unknown"))

    def get_snapshot_info(self) -> dict[str, Any]:
        return {
            "snapshot_date": self.snapshot_date,
            "fetched_at_utc": self._meta.get("fetched_at_utc"),
            "db_path": str(self.db_path),
            "experiment_count": self._meta.get("experiment_count"),
            "paper_count": self._meta.get("paper_count"),
            "finding_tag_count": self._meta.get("finding_tag_count"),
            "excluded_study_count": self._meta.get("excluded_study_count"),
            "source_endpoints": self._meta.get("source_endpoints"),
        }

    def _get_vocab_map(self, category: str) -> dict[str, str]:
        if category not in self._vocab_cache:
            rows = self._conn.execute(
                "SELECT value FROM vocabulary WHERE category = ? ORDER BY value",
                (category,),
            ).fetchall()
            self._vocab_cache[category] = {r["value"].lower(): r["value"] for r in rows}
        return self._vocab_cache[category]

    def _validate_vocab(self, field: str, value: str, category: str) -> str:
        vmap = self._get_vocab_map(category)
        key = value.strip().lower()
        if key in vmap:
            return vmap[key]
        # Also allow underscore/space normalization for populations etc.
        alt = key.replace(" ", "_")
        if alt in vmap:
            return vmap[alt]
        # Unambiguous temporal component shorthands (e.g. 'early' -> 'Early Components')
        if category == "finding_types" and key in self._FINDING_TYPE_SHORTHAND:
            mapped = self._FINDING_TYPE_SHORTHAND[key]
            if mapped.lower() in vmap:
                return vmap[mapped.lower()]
        all_vals = list(vmap.values())
        prefix_matches = [v for v in all_vals if v.lower().startswith(key)]
        substr_matches = [v for v in all_vals if key in v.lower() and v not in prefix_matches]
        close_matches = difflib.get_close_matches(value.strip(), all_vals, n=5, cutoff=0.5)
        suggestions = list(dict.fromkeys(prefix_matches + substr_matches + close_matches))[:5]
        raise ValidationError(field=field, value=value, allowed_sample=all_vals, suggestions=suggestions)

    def _validate_theory(self, field: str, value: str) -> str:
        code = canonical_theory_code(value)
        allowed = ["GNW", "FOT", "IIT", "HOT"]
        if code not in allowed:
            raise ValidationError(
                field=field,
                value=value,
                allowed_sample=["GNW (Global Workspace)", "FOT (First-order & PP / RPT)", "IIT", "HOT"],
            )
        return code

    def list_vocabulary(self, category: str, search: str | None = None, limit: int = 100) -> dict[str, Any]:
        """Return exact allowed values for a controlled vocabulary category."""
        if limit is None or limit <= 0:
            limit = 100
        categories = [
            r["category"]
            for r in self._conn.execute("SELECT DISTINCT category FROM vocabulary ORDER BY category").fetchall()
        ]
        if category not in categories:
            raise ValidationError(field="category", value=category, allowed_sample=categories)

        if search:
            rows = self._conn.execute(
                "SELECT value, parent FROM vocabulary WHERE category = ? AND LOWER(value) LIKE ? ORDER BY value LIMIT ?",
                (category, f"%{search.strip().lower()}%", limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT value, parent FROM vocabulary WHERE category = ? ORDER BY value LIMIT ?",
                (category, limit),
            ).fetchall()

        total = self._conn.execute(
            "SELECT COUNT(*) FROM vocabulary WHERE category = ?", (category,)
        ).fetchone()[0]
        return {
            "snapshot_date": self.snapshot_date,
            "category": category,
            "search": search,
            "total_in_category": total,
            "returned": len(rows),
            "values": [
                {"value": r["value"], "parent": r["parent"]} if r["parent"] else r["value"]
                for r in rows
            ],
        }

    def _build_experiment_filter_sql(
        self,
        *,
        is_reporting: str | None = None,
        include_both_in_reporting: bool = False,
        type_of_consciousness: str | None = None,
        theory_driven: str | None = None,
        type_of_experiment: str | None = None,
        driven_by_theory: str | None = None,
        theory_interpretation: str | None = None,
        interpretation_relation: str | None = None,
        technique: str | None = None,
        paradigm: str | None = None,
        paradigm_family: str | None = None,
        task: str | None = None,
        stimulus_modality: str | None = None,
        stimulus_category: str | None = None,
        sample_type: str | None = None,
        consciousness_measure: str | None = None,
        measure_type: str | None = None,
        finding_family: str | None = None,
        finding_type: str | None = None,
        atlas_tag: str | None = None,
        atlas_scope: str = "ncc_only",
        is_ncc: bool | None = None,
        include_non_ncc: bool = False,
        year_min: int | None = None,
        year_max: int | None = None,
        journal: str | None = None,
        country: str | None = None,
        author: str | None = None,
        text_query: str | None = None,
    ) -> tuple[list[str], list[Any], dict[str, Any], list[str]]:
        clauses: list[str] = []
        params: list[Any] = []
        filters_applied: dict[str, Any] = {}
        boundary_notes: list[str] = []

        if is_reporting is not None:
            rep = self._validate_vocab("is_reporting", is_reporting, "reporting")
            filters_applied["is_reporting"] = rep
            if rep in ("report", "no_report") and include_both_in_reporting:
                clauses.append("e.is_reporting IN (?, 'both')")
                params.append(rep)
                filters_applied["include_both_in_reporting"] = True
                boundary_notes.append(
                    f"Included 'both' experiments alongside '{rep}' (matches ConTraSt website toggle; note that 'both' experiments are counted in both sides if compared)."
                )
            else:
                clauses.append("e.is_reporting = ?")
                params.append(rep)
                if rep in ("report", "no_report"):
                    filters_applied["include_both_in_reporting"] = False
                    boundary_notes.append(
                        f"Excluded 'both' experiments from '{rep}' so totals do not double-count the 12 mixed-design experiments."
                    )

        if type_of_consciousness is not None:
            toc = self._validate_vocab("type_of_consciousness", type_of_consciousness, "consciousness_types")
            clauses.append("e.type_of_consciousness = ?")
            params.append(toc)
            filters_applied["type_of_consciousness"] = toc

        if theory_driven is not None:
            td = self._validate_vocab("theory_driven", theory_driven, "theory_driven")
            clauses.append("e.theory_driven = ?")
            params.append(td)
            filters_applied["theory_driven"] = td

        if type_of_experiment is not None:
            toe = self._validate_vocab("type_of_experiment", type_of_experiment, "experiment_types")
            clauses.append("e.type_of_experiment = ?")
            params.append(toe)
            filters_applied["type_of_experiment"] = toe

        if driven_by_theory is not None and interpretation_relation is not None and theory_interpretation is None:
            raise ValidationError(
                field="driven_by_theory",
                value=driven_by_theory,
                suggestions=[
                    "Use theory_interpretation (not driven_by_theory) together with interpretation_relation ('pro' or 'challenges')."
                ],
            )

        if driven_by_theory is not None:
            dbt = self._validate_theory("driven_by_theory", driven_by_theory)
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_driven_theories dt WHERE dt.experiment_id = e.experiment_id AND dt.theory_code = ?)"
            )
            params.append(dbt)
            filters_applied["driven_by_theory"] = dbt

        if interpretation_relation is not None and theory_interpretation is None:
            rel = self._validate_vocab("interpretation_relation", interpretation_relation, "interpretation_relations")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_interpretations ei WHERE ei.experiment_id = e.experiment_id AND ei.relation = ?)"
            )
            params.append(rel)
            filters_applied["interpretation_relation"] = rel
        elif theory_interpretation is not None:
            th = self._validate_theory("theory_interpretation", theory_interpretation)
            filters_applied["theory_interpretation"] = th
            if interpretation_relation is not None:
                rel = self._validate_vocab("interpretation_relation", interpretation_relation, "interpretation_relations")
                clauses.append(
                    "EXISTS (SELECT 1 FROM experiment_interpretations ei WHERE ei.experiment_id = e.experiment_id AND ei.theory_code = ? AND ei.relation = ?)"
                )
                params.extend([th, rel])
                filters_applied["interpretation_relation"] = rel
            else:
                clauses.append(
                    "EXISTS (SELECT 1 FROM experiment_interpretations ei WHERE ei.experiment_id = e.experiment_id AND ei.theory_code = ?)"
                )
                params.append(th)

        if technique is not None:
            tech = self._validate_vocab("technique", technique, "techniques")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_techniques et WHERE et.experiment_id = e.experiment_id AND et.technique = ?)"
            )
            params.append(tech)
            filters_applied["technique"] = tech

        if paradigm is not None:
            par = self._validate_vocab("paradigm", paradigm, "paradigms")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_paradigms ep WHERE ep.experiment_id = e.experiment_id AND ep.paradigm = ?)"
            )
            params.append(par)
            filters_applied["paradigm"] = par

        if paradigm_family is not None:
            pfam = self._validate_vocab("paradigm_family", paradigm_family, "paradigm_families")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_paradigms ep WHERE ep.experiment_id = e.experiment_id AND ep.paradigm_family = ?)"
            )
            params.append(pfam)
            filters_applied["paradigm_family"] = pfam

        if task is not None:
            tsk = self._validate_vocab("task", task, "tasks")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_tasks tk WHERE tk.experiment_id = e.experiment_id AND tk.task = ?)"
            )
            params.append(tsk)
            filters_applied["task"] = tsk

        if stimulus_modality is not None:
            mod = self._validate_vocab("stimulus_modality", stimulus_modality, "stimuli_modalities")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_stimuli st WHERE st.experiment_id = e.experiment_id AND st.modality = ?)"
            )
            params.append(mod)
            filters_applied["stimulus_modality"] = mod

        if stimulus_category is not None:
            cat = self._validate_vocab("stimulus_category", stimulus_category, "stimuli_categories")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_stimuli st WHERE st.experiment_id = e.experiment_id AND st.category = ?)"
            )
            params.append(cat)
            filters_applied["stimulus_category"] = cat

        if sample_type is not None:
            st = self._validate_vocab("sample_type", sample_type, "populations")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_samples sp WHERE sp.experiment_id = e.experiment_id AND LOWER(sp.sample_type) = LOWER(?))"
            )
            params.append(st)
            filters_applied["sample_type"] = st

        if consciousness_measure is not None:
            cm = self._validate_vocab("consciousness_measure", consciousness_measure, "consciousness_measures")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_consciousness_measures cm WHERE cm.experiment_id = e.experiment_id AND cm.measure_type = ?)"
            )
            params.append(cm)
            filters_applied["consciousness_measure"] = cm

        if measure_type is not None:
            cm_map = self._get_vocab_map("consciousness_measures")
            if measure_type.strip().lower() in cm_map and measure_type.strip().lower() not in self._get_vocab_map("measures"):
                canon_cm = cm_map[measure_type.strip().lower()]
                raise ValidationError(
                    field="measure_type",
                    value=measure_type,
                    suggestions=[
                        f"'{canon_cm}' is a consciousness_measure (how consciousness was measured), NOT a neural measure_type. Retry with consciousness_measure='{canon_cm}'."
                    ],
                )
            mt = self._validate_vocab("measure_type", measure_type, "measures")
            clauses.append(
                "EXISTS (SELECT 1 FROM experiment_measures ms WHERE ms.experiment_id = e.experiment_id AND ms.measure_type = ?)"
            )
            params.append(mt)
            filters_applied["measure_type"] = mt

        # FindingTag filters (combined inside a single EXISTS when finding_family/finding_type/is_ncc are used together)
        ft_conds: list[str] = []
        ft_params: list[Any] = []
        if finding_family is not None:
            ff = self._validate_vocab("finding_family", finding_family, "finding_families")
            ft_conds.append("ft.family = ?")
            ft_params.append(ff)
            filters_applied["finding_family"] = ff
        if finding_type is not None:
            ft = self._validate_vocab("finding_type", finding_type, "finding_types")
            ft_conds.append("ft.tag_type = ?")
            ft_params.append(ft)
            filters_applied["finding_type"] = ft
        if is_ncc is not None and atlas_tag is None:
            ft_conds.append("ft.is_ncc = ?")
            ft_params.append(1 if is_ncc else 0)
            filters_applied["is_ncc"] = bool(is_ncc)
        elif (finding_type is not None or finding_family is not None) and atlas_tag is None and not include_non_ncc:
            ft_conds.append("ft.is_ncc = 1")
            filters_applied["is_ncc"] = True
            boundary_notes.append(
                "Defaulted FindingTag filter to is_NCC=True (positive NCC findings only). Pass include_non_ncc=True or is_ncc=False to inspect non-NCC findings."
            )
        elif include_non_ncc and (finding_type is not None or finding_family is not None):
            filters_applied["include_non_ncc"] = True

        if atlas_tag is not None:
            if atlas_scope not in self.ATLAS_SCOPES:
                raise ValidationError("atlas_scope", atlas_scope, list(self.ATLAS_SCOPES))
            tag = self._validate_vocab("atlas_tag", atlas_tag, "atlas_tags")
            filters_applied["atlas_tag"] = tag
            filters_applied["atlas_scope"] = atlas_scope
            if atlas_scope == "ncc_only":
                ft_conds.append(
                    "ft.is_ncc = 1 AND EXISTS (SELECT 1 FROM finding_tag_atlas_tags fta WHERE fta.finding_tag_id = ft.id AND fta.atlas_tag = ?)"
                )
                ft_params.append(tag)
                boundary_notes.append(
                    f"Matched fMRI Spatial Areas FindingTags with AAL atlas_tag='{tag}' and is_NCC=True only. Non-fMRI studies and non-NCC findings are excluded."
                )
            elif atlas_scope == "any_fmri_tag":
                ft_conds.append(
                    "EXISTS (SELECT 1 FROM finding_tag_atlas_tags fta WHERE fta.finding_tag_id = ft.id AND fta.atlas_tag = ?)"
                )
                ft_params.append(tag)
                boundary_notes.append(
                    f"Matched any fMRI Spatial Areas FindingTag with AAL atlas_tag='{tag}' (both is_NCC=True and is_NCC=False). Non-fMRI studies are excluded."
                )
            elif atlas_scope == "text_search":
                like = f"%{tag.lower()}%"
                clauses.append(
                    """(
                        LOWER(e.ncc_results_summary) LIKE ?
                        OR EXISTS (
                            SELECT 1 FROM finding_tags ft2
                            WHERE ft2.experiment_id = e.experiment_id
                              AND (LOWER(COALESCE(ft2.atlas_tags_raw, '')) LIKE ? OR LOWER(COALESCE(ft2.notes, '')) LIKE ? OR LOWER(COALESCE(ft2.tag_type, '')) LIKE ?)
                        )
                    )"""
                )
                params.extend([like, like, like, like])
                boundary_notes.append(
                    f"Matched '{tag}' case-insensitively anywhere in NCC_results_summary or FindingTag fields (atlas_tags, type, notes), including non-fMRI techniques."
                )

        if ft_conds:
            clauses.append(
                f"EXISTS (SELECT 1 FROM finding_tags ft WHERE ft.experiment_id = e.experiment_id AND {' AND '.join(ft_conds)})"
            )
            params.extend(ft_params)

        if year_min is not None:
            clauses.append("s.year >= ?")
            params.append(int(year_min))
            filters_applied["year_min"] = int(year_min)
        if year_max is not None:
            clauses.append("s.year <= ?")
            params.append(int(year_max))
            filters_applied["year_max"] = int(year_max)

        if journal is not None:
            jrn = self._validate_vocab("journal", journal, "journals")
            clauses.append("s.journal = ?")
            params.append(jrn)
            filters_applied["journal"] = jrn

        if country is not None:
            clauses.append(
                "EXISTS (SELECT 1 FROM study_countries sc WHERE sc.doi = s.doi AND LOWER(sc.country) = LOWER(?))"
            )
            params.append(country.strip())
            filters_applied["country"] = country.strip()

        if author is not None:
            clauses.append(
                "EXISTS (SELECT 1 FROM study_authors sa WHERE sa.doi = s.doi AND LOWER(sa.author) LIKE ?)"
            )
            params.append(f"%{author.strip().lower()}%")
            filters_applied["author"] = author.strip()

        if text_query is not None:
            tq = text_query.strip()
            like = f"%{tq.lower()}%"
            clauses.append(
                """(
                    LOWER(s.title) LIKE ?
                    OR LOWER(e.ncc_results_summary) LIKE ?
                    OR LOWER(e.paradigms_notes) LIKE ?
                    OR LOWER(e.tasks_notes) LIKE ?
                    OR LOWER(e.stimuli_notes) LIKE ?
                    OR LOWER(e.consciousness_measures_notes) LIKE ?
                    OR EXISTS (
                        SELECT 1 FROM finding_tags ft3
                        WHERE ft3.experiment_id = e.experiment_id
                          AND (LOWER(COALESCE(ft3.notes, '')) LIKE ? OR LOWER(COALESCE(ft3.atlas_tags_raw, '')) LIKE ? OR LOWER(COALESCE(ft3.tag_type, '')) LIKE ?)
                    )
                )"""
            )
            params.extend([like] * 9)
            filters_applied["text_query"] = tq

        return clauses, params, filters_applied, boundary_notes

    def find_experiments(
        self,
        *,
        limit: int = 25,
        **filters: Any,
    ) -> dict[str, Any]:
        """Search ConTraSt experiments with strict vocabulary validation and distinct paper/experiment counts."""
        if limit is None or limit <= 0:
            limit = 25
        clauses, params, filters_applied, boundary_notes = self._build_experiment_filter_sql(**filters)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        rows = self._conn.execute(
            f"""
            SELECT e.experiment_id, e.doi, s.title, s.year, s.journal,
                   e.is_reporting, e.type_of_consciousness, e.theory_driven,
                   e.type_of_experiment
            FROM experiments e
            JOIN studies s ON s.doi = e.doi
            {where_sql}
            ORDER BY s.year DESC, e.experiment_id ASC
            """,
            params,
        ).fetchall()

        exp_ids = [r["experiment_id"] for r in rows]
        dois = list(dict.fromkeys(r["doi"] for r in rows))

        extra_fields: dict[str, Any] = {}
        rep_val = filters_applied.get("is_reporting")
        if rep_val in ("report", "no_report") and filters_applied.get("include_both_in_reporting") is False:
            both_filters = {k: v for k, v in filters.items() if k not in ("is_reporting", "include_both_in_reporting")}
            b_clauses, b_params, _, _ = self._build_experiment_filter_sql(is_reporting="both", **both_filters)
            b_where = f"WHERE {' AND '.join(b_clauses)}" if b_clauses else ""
            b_rows = self._conn.execute(
                f"""
                SELECT e.experiment_id, e.doi
                FROM experiments e
                JOIN studies s ON s.doi = e.doi
                {b_where}
                ORDER BY s.year DESC, e.experiment_id ASC
                """,
                b_params,
            ).fetchall()
            both_exp_ids = [r["experiment_id"] for r in b_rows]
            both_dois = [r["doi"] for r in b_rows]
            web_exp_cnt = len(exp_ids) + len(both_exp_ids)
            web_paper_cnt = len(set(dois) | set(both_dois))
            extra_fields = {
                "matching_both_experiment_count": len(both_exp_ids),
                "matching_both_experiment_ids": both_exp_ids,
                "website_equivalent_experiment_count": web_exp_cnt,
                "website_equivalent_paper_count": web_paper_cnt,
            }
            # Replace generic global '12 both' note with exact filter-specific count
            boundary_notes = [n for n in boundary_notes if "double-count the 12 mixed-design" not in n]
            if both_exp_ids:
                boundary_notes.append(
                    f"Strictly '{rep_val}'-only: {len(exp_ids)} experiments ({len(dois)} papers). "
                    f"Under these same filters, {len(both_exp_ids)} additional mixed-design ('both') experiment(s) "
                    f"also include a '{rep_val}' condition (experiment IDs: {both_exp_ids}), giving "
                    f"{web_exp_cnt} experiments ({web_paper_cnt} papers) if matching the ConTraSt website toggle."
                )
            else:
                boundary_notes.append(
                    f"Strictly '{rep_val}'-only: {len(exp_ids)} experiments ({len(dois)} papers). "
                    f"0 additional mixed-design ('both') experiments match these same filters."
                )

        # When FindingTag filter defaulted to is_ncc=True, also report exact non-NCC (is_NCC=False) matches
        if (
            (filters.get("finding_type") is not None or filters.get("finding_family") is not None)
            and filters.get("atlas_tag") is None
            and filters.get("is_ncc") is None
            and not filters.get("include_non_ncc")
        ):
            non_ncc_filters = {k: v for k, v in filters.items() if k not in ("is_ncc", "include_non_ncc")}
            nn_clauses, nn_params, _, _ = self._build_experiment_filter_sql(is_ncc=False, **non_ncc_filters)
            nn_where = f"WHERE {' AND '.join(nn_clauses)}" if nn_clauses else ""
            nn_rows = self._conn.execute(
                f"""
                SELECT DISTINCT e.experiment_id, e.doi
                FROM experiments e
                JOIN studies s ON s.doi = e.doi
                {nn_where}
                ORDER BY e.experiment_id ASC
                """,
                nn_params,
            ).fetchall()
            nn_exp_ids = [r["experiment_id"] for r in nn_rows]
            nn_dois = list(dict.fromkeys(r["doi"] for r in nn_rows))
            extra_fields["non_ncc_experiment_count"] = len(nn_exp_ids)
            extra_fields["non_ncc_paper_count"] = len(nn_dois)
            if nn_exp_ids:
                boundary_notes.append(
                    f"Non-NCC findings (is_NCC=False): this tag also appeared as a non-NCC finding in "
                    f"{len(nn_exp_ids)} additional experiments ({len(nn_dois)} papers) — mention this in your answer."
                )
            else:
                boundary_notes.append("Non-NCC findings (is_NCC=False): 0 experiments coded this tag as non-NCC under these filters.")

        preview = [
            {
                "experiment_id": r["experiment_id"],
                "doi": r["doi"],
                "title": r["title"],
                "year": r["year"],
                "journal": r["journal"],
                "is_reporting": r["is_reporting"],
                "type_of_consciousness": r["type_of_consciousness"],
                "theory_driven": r["theory_driven"],
            }
            for r in rows[:limit]
        ]

        return {
            "snapshot_date": self.snapshot_date,
            "paper_count": len(dois),
            "experiment_count": len(exp_ids),
            **extra_fields,
            "filters_applied": filters_applied,
            "boundary_notes": boundary_notes,
            "matching_experiment_ids": exp_ids,
            "matching_dois": dois,
            "experiments_preview": preview,
            "preview_truncated": len(rows) > limit,
        }

    def get_experiment_details(self, experiment_id: int) -> dict[str, Any] | None:
        """Return the full coded record for a single experiment, including all FindingTags and notes."""
        row = self._conn.execute(
            """
            SELECT e.*, s.title, s.year, s.journal, s.authors_json, s.countries_json
            FROM experiments e
            JOIN studies s ON s.doi = e.doi
            WHERE e.experiment_id = ?
            """,
            (int(experiment_id),),
        ).fetchone()
        if not row:
            return None

        eid = row["experiment_id"]
        techniques = [
            r["technique"]
            for r in self._conn.execute(
                "SELECT technique FROM experiment_techniques WHERE experiment_id = ? ORDER BY technique", (eid,)
            ).fetchall()
        ]
        paradigms = [
            {"paradigm": r["paradigm"], "family": r["paradigm_family"]}
            for r in self._conn.execute(
                "SELECT paradigm, paradigm_family FROM experiment_paradigms WHERE experiment_id = ? ORDER BY paradigm", (eid,)
            ).fetchall()
        ]
        driven_theories = [
            r["theory_code"]
            for r in self._conn.execute(
                "SELECT theory_code FROM experiment_driven_theories WHERE experiment_id = ? ORDER BY theory_code", (eid,)
            ).fetchall()
        ]
        interpretations = [
            {"theory": r["theory_code"], "relation": r["relation"], "raw_label": r["raw_label"]}
            for r in self._conn.execute(
                "SELECT theory_code, relation, raw_label FROM experiment_interpretations WHERE experiment_id = ? ORDER BY theory_code, relation",
                (eid,),
            ).fetchall()
        ]
        samples = [
            {"sample_type": r["sample_type"], "total_n": r["total_n"], "included_n": r["included_n"]}
            for r in self._conn.execute(
                "SELECT sample_type, total_n, included_n FROM experiment_samples WHERE experiment_id = ?", (eid,)
            ).fetchall()
        ]
        tasks = [
            r["task"]
            for r in self._conn.execute(
                "SELECT task FROM experiment_tasks WHERE experiment_id = ? ORDER BY task", (eid,)
            ).fetchall()
        ]
        stimuli = [
            {"category": r["category"], "subcategory": r["subcategory"], "modality": r["modality"]}
            for r in self._conn.execute(
                "SELECT category, subcategory, modality FROM experiment_stimuli WHERE experiment_id = ?", (eid,)
            ).fetchall()
        ]
        consciousness_measures = [
            {"measure_type": r["measure_type"], "phase": r["phase"]}
            for r in self._conn.execute(
                "SELECT measure_type, phase FROM experiment_consciousness_measures WHERE experiment_id = ?", (eid,)
            ).fetchall()
        ]
        measures = [
            {"measure_type": r["measure_type"], "notes": r["notes"]}
            for r in self._conn.execute(
                "SELECT measure_type, notes FROM experiment_measures WHERE experiment_id = ?", (eid,)
            ).fetchall()
        ]
        findings = []
        for r in self._conn.execute(
            "SELECT * FROM finding_tags WHERE experiment_id = ? ORDER BY id", (eid,)
        ).fetchall():
            atags = [
                a["atlas_tag"]
                for a in self._conn.execute(
                    "SELECT atlas_tag FROM finding_tag_atlas_tags WHERE finding_tag_id = ? ORDER BY atlas_tag",
                    (r["id"],),
                ).fetchall()
            ]
            findings.append(
                {
                    "type": r["tag_type"],
                    "family": r["family"],
                    "is_ncc": bool(r["is_ncc"]),
                    "technique": r["technique"],
                    "atlas_tags": atags,
                    "notes": r["notes"],
                    "onset": r["onset"],
                    "offset": r["offset"],
                    "analysis_type": r["analysis_type"],
                    "direction": r["direction"],
                    "band_lower_bound": r["band_lower_bound"],
                    "band_higher_bound": r["band_higher_bound"],
                }
            )

        return {
            "snapshot_date": self.snapshot_date,
            "experiment_id": eid,
            "study": {
                "doi": row["doi"],
                "title": row["title"],
                "year": row["year"],
                "journal": row["journal"],
                "authors": json.loads(row["authors_json"]),
                "countries": json.loads(row["countries_json"]),
            },
            "type_of_experiment": row["type_of_experiment"],
            "theory_driven": row["theory_driven"],
            "type_of_consciousness": row["type_of_consciousness"],
            "is_reporting": row["is_reporting"],
            "techniques": techniques,
            "paradigms": paradigms,
            "driven_by_theories": driven_theories,
            "interpretations": interpretations,
            "samples": samples,
            "tasks": tasks,
            "stimuli": stimuli,
            "consciousness_measures": consciousness_measures,
            "measures": measures,
            "finding_tags": findings,
            "notes": {
                "ncc_results_summary": row["ncc_results_summary"],
                "paradigms_notes": row["paradigms_notes"],
                "sample_notes": row["sample_notes"],
                "tasks_notes": row["tasks_notes"],
                "stimuli_notes": row["stimuli_notes"],
                "consciousness_measures_notes": row["consciousness_measures_notes"],
            },
        }

    def get_study_details(self, doi: str) -> dict[str, Any] | None:
        """Return study metadata and all experiments belonging to a paper DOI."""
        study = self._conn.execute(
            "SELECT * FROM studies WHERE LOWER(doi) = LOWER(?)", (doi.strip(),)
        ).fetchone()
        if not study:
            return None

        exp_rows = self._conn.execute(
            "SELECT experiment_id FROM experiments WHERE doi = ? ORDER BY experiment_id",
            (study["doi"],),
        ).fetchall()
        experiments = [self.get_experiment_details(r["experiment_id"]) for r in exp_rows]

        return {
            "snapshot_date": self.snapshot_date,
            "doi": study["doi"],
            "title": study["title"],
            "year": study["year"],
            "journal": study["journal"],
            "authors": json.loads(study["authors_json"]),
            "countries": json.loads(study["countries_json"]),
            "experiment_count": len(experiments),
            "experiments": experiments,
        }

    def summarize_breakdown(
        self,
        group_by: str,
        *,
        limit: int = 50,
        min_experiments: int | None = None,
        split_by_interpretation: bool = False,
        chart_style: str | None = None,
        **filters: Any,
    ) -> dict[str, Any]:
        """Group matching experiments by an axis, returning exact experiment and distinct paper counts per bucket."""
        if limit is None or limit <= 0:
            limit = 50
        if min_experiments is not None and int(min_experiments) <= 0:
            min_experiments = None
        if chart_style is not None and chart_style not in ("bar", "pie"):
            raise ValidationError("chart_style", chart_style, ["bar", "pie"])
        if group_by not in self.GROUP_BY_FIELDS:
            raise ValidationError("group_by", group_by, list(self.GROUP_BY_FIELDS))

        if split_by_interpretation and group_by != "theory_interpretation":
            return self._summarize_breakdown_by_interpretation(
                group_by,
                limit=limit,
                min_experiments=min_experiments,
                chart_style=chart_style,
                **filters,
            )

        clauses, params, filters_applied, boundary_notes = self._build_experiment_filter_sql(**filters)
        if min_experiments is not None:
            filters_applied["min_experiments"] = int(min_experiments)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        # Totals before grouping (to distinguish sum-of-buckets from total unique experiments on multi-valued axes)
        tot = self._conn.execute(
            f"""
            SELECT COUNT(DISTINCT e.experiment_id) AS exp_cnt, COUNT(DISTINCT e.doi) AS paper_cnt
            FROM experiments e
            JOIN studies s ON s.doi = e.doi
            {where_sql}
            """,
            params,
        ).fetchone()

        join_sql = ""
        group_expr = ""
        order_sql = "exp_cnt DESC, bucket ASC"
        extra_clauses: list[str] = []
        extra_params: list[Any] = []
        multi_valued = False

        if group_by == "year":
            group_expr = "CAST(s.year AS TEXT)"
            order_sql = "s.year ASC"
        elif group_by in ("is_reporting", "type_of_consciousness", "theory_driven", "type_of_experiment"):
            group_expr = f"e.{group_by}"
        elif group_by == "journal":
            group_expr = "s.journal"
        elif group_by == "technique":
            join_sql = "JOIN experiment_techniques g ON g.experiment_id = e.experiment_id"
            group_expr = "g.technique"
            multi_valued = True
        elif group_by == "theory_interpretation":
            join_sql = "JOIN experiment_interpretations g ON g.experiment_id = e.experiment_id"
            group_expr = "g.theory_code || ' - ' || g.relation"
            multi_valued = True
            if filters_applied.get("interpretation_relation"):
                extra_clauses.append("g.relation = ?")
                extra_params.append(filters_applied["interpretation_relation"])
            if filters_applied.get("theory_interpretation"):
                extra_clauses.append("g.theory_code = ?")
                extra_params.append(filters_applied["theory_interpretation"])
        elif group_by == "driven_by_theory":
            join_sql = "JOIN experiment_driven_theories g ON g.experiment_id = e.experiment_id"
            group_expr = "g.theory_code"
            multi_valued = True
        elif group_by == "paradigm_family":
            join_sql = "JOIN experiment_paradigms g ON g.experiment_id = e.experiment_id"
            group_expr = "g.paradigm_family"
            multi_valued = True
        elif group_by == "paradigm":
            join_sql = "JOIN experiment_paradigms g ON g.experiment_id = e.experiment_id"
            group_expr = "g.paradigm"
            multi_valued = True
        elif group_by == "stimulus_category":
            join_sql = "JOIN experiment_stimuli g ON g.experiment_id = e.experiment_id"
            group_expr = "g.category"
            multi_valued = True
        elif group_by == "stimulus_modality":
            join_sql = "JOIN experiment_stimuli g ON g.experiment_id = e.experiment_id"
            group_expr = "g.modality"
            extra_clauses.append("g.modality IS NOT NULL AND g.modality != ''")
            multi_valued = True
        elif group_by == "finding_family":
            join_sql = "JOIN finding_tags g ON g.experiment_id = e.experiment_id"
            group_expr = "g.family"
            if filters.get("is_ncc") is not None:
                extra_clauses.append("g.is_ncc = ?")
                extra_params.append(1 if filters["is_ncc"] else 0)
            elif not filters.get("include_non_ncc"):
                extra_clauses.append("g.is_ncc = 1")
                filters_applied["is_ncc"] = True
            multi_valued = True
        elif group_by == "finding_type":
            join_sql = "JOIN finding_tags g ON g.experiment_id = e.experiment_id"
            group_expr = "g.tag_type"
            if filters_applied.get("finding_family"):
                extra_clauses.append("g.family = ?")
                extra_params.append(filters_applied["finding_family"])
            if filters.get("is_ncc") is not None:
                extra_clauses.append("g.is_ncc = ?")
                extra_params.append(1 if filters["is_ncc"] else 0)
            elif not filters.get("include_non_ncc"):
                extra_clauses.append("g.is_ncc = 1")
                filters_applied["is_ncc"] = True
            multi_valued = True
        elif group_by == "atlas_tag":
            join_sql = "JOIN finding_tag_atlas_tags g ON g.experiment_id = e.experiment_id"
            group_expr = "g.atlas_tag"
            if filters.get("is_ncc") is False or filters_applied.get("atlas_scope") == "any_fmri_tag":
                pass
            else:
                extra_clauses.append("g.is_ncc = 1")
            multi_valued = True
        elif group_by == "task":
            join_sql = "JOIN experiment_tasks g ON g.experiment_id = e.experiment_id"
            group_expr = "g.task"
            multi_valued = True
        elif group_by == "measure_type":
            join_sql = "JOIN experiment_measures g ON g.experiment_id = e.experiment_id"
            group_expr = "g.measure_type"
            multi_valued = True
        elif group_by == "consciousness_measure":
            join_sql = "JOIN experiment_consciousness_measures g ON g.experiment_id = e.experiment_id"
            group_expr = "g.measure_type"
            multi_valued = True
        elif group_by == "country":
            join_sql = "JOIN study_countries g ON g.doi = s.doi"
            group_expr = "g.country"
            multi_valued = True
        elif group_by == "sample_type":
            join_sql = "JOIN experiment_samples g ON g.experiment_id = e.experiment_id"
            group_expr = "g.sample_type"
            multi_valued = True

        full_clauses = list(clauses) + extra_clauses
        full_where = f"WHERE {' AND '.join(full_clauses)}" if full_clauses else ""

        if group_by == "journal":
            raw_j = self._conn.execute(
                f"""
                SELECT s.journal, e.experiment_id, e.doi
                FROM experiments e
                JOIN studies s ON s.doi = e.doi
                {full_where}
                """,
                [*params, *extra_params],
            ).fetchall()
            j_buckets: dict[str, dict[str, set[Any]]] = {}
            for r in raw_j:
                cname = self._canonical_journal(r["journal"])
                b = j_buckets.setdefault(cname, {"exps": set(), "dois": set()})
                b["exps"].add(r["experiment_id"])
                b["dois"].add(r["doi"])
            rows = [
                {"bucket": k, "exp_cnt": len(v["exps"]), "paper_cnt": len(v["dois"])}
                for k, v in sorted(j_buckets.items(), key=lambda kv: (-len(kv[1]["exps"]), kv[0]))
                if min_experiments is None or len(v["exps"]) >= int(min_experiments)
            ][:limit]
        else:
            having_sql = ""
            having_params: list[Any] = []
            if min_experiments is not None:
                having_sql = "HAVING COUNT(DISTINCT e.experiment_id) >= ?"
                having_params.append(int(min_experiments))
            rows = self._conn.execute(
                f"""
                SELECT {group_expr} AS bucket,
                       COUNT(DISTINCT e.experiment_id) AS exp_cnt,
                       COUNT(DISTINCT e.doi) AS paper_cnt
                FROM experiments e
                JOIN studies s ON s.doi = e.doi
                {join_sql}
                {full_where}
                GROUP BY bucket
                {having_sql}
                ORDER BY {order_sql}
                LIMIT ?
                """,
                [*params, *extra_params, *having_params, limit],
            ).fetchall()

        if multi_valued:
            boundary_notes.append(
                f"'{group_by}' is multi-valued per experiment; bucket counts can sum to more than total_experiments ({tot['exp_cnt']})."
            )
        if group_by == "is_reporting" and filters.get("include_both_in_reporting") and not filters.get("is_reporting"):
            boundary_notes.append(
                "Note: group_by='is_reporting' always lists 'report', 'no_report', and 'both' as separate buckets; "
                "to get the website's combined count (merging 'both' into report or no_report), call "
                "find_experiments(is_reporting='no_report', include_both_in_reporting=True)."
            )

        # Replace generic global '12 both' note with exact filter-specific matching 'both' count
        rep_val = filters_applied.get("is_reporting")
        if rep_val in ("report", "no_report") and filters_applied.get("include_both_in_reporting") is False:
            both_filters = {k: v for k, v in filters.items() if k not in ("is_reporting", "include_both_in_reporting")}
            b_clauses, b_params, _, _ = self._build_experiment_filter_sql(is_reporting="both", **both_filters)
            b_where = f"WHERE {' AND '.join(b_clauses)}" if b_clauses else ""
            b_cnt = self._conn.execute(
                f"SELECT COUNT(DISTINCT e.experiment_id) FROM experiments e JOIN studies s ON s.doi = e.doi {b_where}",
                b_params,
            ).fetchone()[0]
            boundary_notes = [n for n in boundary_notes if "double-count the 12 mixed-design" not in n]
            if b_cnt > 0:
                boundary_notes.append(
                    f"Strictly '{rep_val}'-only ({tot['exp_cnt']} experiments). {b_cnt} additional mixed-design ('both') "
                    f"experiment(s) also match these filters."
                )
            else:
                boundary_notes.append(
                    f"Strictly '{rep_val}'-only ({tot['exp_cnt']} experiments). 0 mixed-design ('both') experiments match these filters."
                )

        # When grouping finding_type/finding_family with default is_ncc=True, compute exact per-bucket non-NCC counts
        non_ncc_by_bucket: dict[str, tuple[int, int]] = {}
        if (
            group_by in ("finding_type", "finding_family")
            and filters.get("is_ncc") is None
            and not filters.get("include_non_ncc")
        ):
            nn_extra_clauses = [c for c in extra_clauses if c != "g.is_ncc = 1"]
            nn_extra_params = list(extra_params)
            nn_clauses_all = list(clauses) + nn_extra_clauses + ["g.is_ncc = 0"]
            nn_where_sql = f"WHERE {' AND '.join(nn_clauses_all)}"
            nn_rows = self._conn.execute(
                f"""
                SELECT {group_expr} AS bucket,
                       COUNT(DISTINCT e.experiment_id) AS exp_cnt,
                       COUNT(DISTINCT e.doi) AS paper_cnt
                FROM experiments e
                JOIN studies s ON s.doi = e.doi
                {join_sql}
                {nn_where_sql}
                GROUP BY bucket
                """,
                [*params, *nn_extra_params],
            ).fetchall()
            non_ncc_by_bucket = {str(r["bucket"]): (int(r["exp_cnt"]), int(r["paper_cnt"])) for r in nn_rows}
            nn_tot = self._conn.execute(
                f"""
                SELECT COUNT(DISTINCT e.experiment_id) AS exp_cnt, COUNT(DISTINCT e.doi) AS paper_cnt
                FROM experiments e
                JOIN studies s ON s.doi = e.doi
                {join_sql}
                {nn_where_sql}
                """,
                [*params, *nn_extra_params],
            ).fetchone()
            boundary_notes.append(
                f"Defaulted to is_NCC=True (positive NCC findings only). Under these filters, "
                f"{nn_tot['exp_cnt']} experiments ({nn_tot['paper_cnt']} papers) also contain non-NCC (is_NCC=False) finding tags "
                f"(per-tag counts are given in each bucket's 'non_ncc_experiments')."
            )

        tot_exp = tot["exp_cnt"] or 0
        buckets_out: list[dict[str, Any]] = []
        for r in rows:
            b_dict: dict[str, Any] = {
                "value": r["bucket"],
                "experiment_count": r["exp_cnt"],
                "paper_count": r["paper_cnt"],
                "percentage": round(100.0 * r["exp_cnt"] / tot_exp, 1) if tot_exp else 0.0,
            }
            if non_ncc_by_bucket:
                nn_e, nn_p = non_ncc_by_bucket.get(str(r["bucket"]), (0, 0))
                b_dict["non_ncc_experiments"] = nn_e
                b_dict["non_ncc_papers"] = nn_p
            buckets_out.append(b_dict)

        out: dict[str, Any] = {
            "snapshot_date": self.snapshot_date,
            "group_by": group_by,
            "total_paper_count": tot["paper_cnt"],
            "total_experiment_count": tot_exp,
            "filters_applied": filters_applied,
            "boundary_notes": boundary_notes,
            "buckets": buckets_out,
        }
        if group_by == "atlas_tag":
            at_tot = self._conn.execute(
                f"""
                SELECT COUNT(DISTINCT e.experiment_id) AS exp_cnt, COUNT(DISTINCT e.doi) AS paper_cnt
                FROM experiments e
                JOIN studies s ON s.doi = e.doi
                {join_sql}
                {full_where}
                """,
                [*params, *extra_params],
            ).fetchone()
            out["atlas_tagged_experiment_count"] = at_tot["exp_cnt"] or 0
            out["atlas_tagged_paper_count"] = at_tot["paper_cnt"] or 0
            boundary_notes.append(
                f"fMRI Spatial Areas AAL atlas tags: {out['atlas_tagged_experiment_count']} experiments "
                f"({out['atlas_tagged_paper_count']} papers) have coded atlas_tags under these filters."
            )
        if chart_style:
            out["chart_style"] = chart_style
        return out

    def _summarize_breakdown_by_interpretation(
        self,
        group_by: str,
        *,
        limit: int = 50,
        min_experiments: int | None = None,
        chart_style: str | None = None,
        **filters: Any,
    ) -> dict[str, Any]:
        """Split a parameter breakdown side-by-side into supporting ('pro') vs challenging ('challenges') counts."""
        clean_filters = {k: v for k, v in filters.items() if k != "interpretation_relation" and v is not None}
        pro_bd = self.summarize_breakdown(
            group_by=group_by,
            limit=200,
            interpretation_relation="pro",
            **clean_filters,
        )
        chal_bd = self.summarize_breakdown(
            group_by=group_by,
            limit=200,
            interpretation_relation="challenges",
            **clean_filters,
        )
        pro_map = {b["value"]: b for b in pro_bd["buckets"]}
        chal_map = {b["value"]: b for b in chal_bd["buckets"]}
        all_vals = list(dict.fromkeys([*pro_map.keys(), *chal_map.keys()]))

        combined: list[dict[str, Any]] = []
        for val in all_vals:
            pb = pro_map.get(val)
            cb = chal_map.get(val)
            p_exp = pb["experiment_count"] if pb else 0
            p_pap = pb["paper_count"] if pb else 0
            c_exp = cb["experiment_count"] if cb else 0
            c_pap = cb["paper_count"] if cb else 0
            tot_exp = p_exp + c_exp
            if min_experiments is not None and tot_exp < int(min_experiments):
                continue
            combined.append(
                {
                    "value": val,
                    "experiment_count": tot_exp,
                    "paper_count": p_pap + c_pap,
                    "pro": {"experiments": p_exp, "papers": p_pap},
                    "challenges": {"experiments": c_exp, "papers": c_pap},
                }
            )
        combined.sort(key=lambda x: (-x["experiment_count"], x["value"]))
        combined = combined[:limit]

        applied = dict(pro_bd["filters_applied"])
        applied.pop("interpretation_relation", None)
        if min_experiments is not None:
            applied["min_experiments"] = int(min_experiments)

        out: dict[str, Any] = {
            "snapshot_date": self.snapshot_date,
            "group_by": group_by,
            "split_by_interpretation": True,
            "pro_total_experiments": pro_bd["total_experiment_count"],
            "pro_total_papers": pro_bd["total_paper_count"],
            "challenges_total_experiments": chal_bd["total_experiment_count"],
            "challenges_total_papers": chal_bd["total_paper_count"],
            "filters_applied": applied,
            "boundary_notes": [
                f"Side-by-side 'pro' vs 'challenges' split across '{group_by}' (ConTraSt Parameter Distribution Bar)."
            ]
            + [n for n in pro_bd["boundary_notes"] if "multi-valued" in n or "Strictly" in n],
            "buckets": combined,
        }
        if chart_style:
            out["chart_style"] = chart_style
        return out

    def compare_groups(
        self,
        compare_by: str,
        *,
        split_by_interpretation: bool = False,
        min_experiments: int | None = None,
        limit: int = 50,
        **filters: Any,
    ) -> dict[str, Any]:
        """Side-by-side comparison across a key dimension (e.g., is_reporting or theory_interpretation) under shared filters."""
        if compare_by == "interpretation_relation":
            clean_filters = {k: v for k, v in filters.items() if k != "interpretation_relation" and v is not None}
            pro_res = self.find_experiments(interpretation_relation="pro", limit=1, **clean_filters)
            chal_res = self.find_experiments(interpretation_relation="challenges", limit=1, **clean_filters)
            return {
                "snapshot_date": self.snapshot_date,
                "compare_by": "interpretation_relation",
                "filters_applied": clean_filters,
                "boundary_notes": [
                    "Overall supporting ('pro') vs challenging ('challenges') counts under these filters. "
                    "To split a specific parameter (like finding_type, technique, task, or is_reporting) by pro vs challenges, "
                    "call summarize_breakdown(group_by=<parameter>, split_by_interpretation=True, ...)."
                ],
                "buckets": [
                    {"value": "pro", "experiment_count": pro_res["experiment_count"], "paper_count": pro_res["paper_count"]},
                    {"value": "challenges", "experiment_count": chal_res["experiment_count"], "paper_count": chal_res["paper_count"]},
                ],
            }
        if compare_by == "theory_interpretation":
            # Provide structured pro vs challenges per theory
            clauses, params, filters_applied, boundary_notes = self._build_experiment_filter_sql(**filters)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(
                f"""
                SELECT g.theory_code, g.relation,
                       COUNT(DISTINCT e.experiment_id) AS exp_cnt,
                       COUNT(DISTINCT e.doi) AS paper_cnt
                FROM experiments e
                JOIN studies s ON s.doi = e.doi
                JOIN experiment_interpretations g ON g.experiment_id = e.experiment_id
                {where_sql}
                GROUP BY g.theory_code, g.relation
                ORDER BY g.theory_code, g.relation
                """,
                params,
            ).fetchall()
            by_theory: dict[str, dict[str, Any]] = {}
            for r in rows:
                t = r["theory_code"]
                by_theory.setdefault(t, {"theory": t, "pro": {"experiments": 0, "papers": 0}, "challenges": {"experiments": 0, "papers": 0}})
                if r["relation"] in ("pro", "challenges"):
                    by_theory[t][r["relation"]] = {"experiments": r["exp_cnt"], "papers": r["paper_cnt"]}
            return {
                "snapshot_date": self.snapshot_date,
                "compare_by": compare_by,
                "filters_applied": filters_applied,
                "boundary_notes": boundary_notes
                + ["An experiment can support or challenge multiple theories simultaneously."],
                "comparison": list(by_theory.values()),
            }

        return self.summarize_breakdown(
            group_by=compare_by,
            split_by_interpretation=split_by_interpretation,
            min_experiments=min_experiments,
            limit=limit,
            **filters,
        )

    THEORY_COMPARE_PARAMETERS = (
        "technique",
        "is_reporting",
        "type_of_consciousness",
        "theory_driven",
        "type_of_experiment",
        "paradigm_family",
        "stimulus_category",
        "stimulus_modality",
        "finding_family",
        "finding_type",
        "atlas_tag",
        "task",
        "measure_type",
        "consciousness_measure",
        "sample_type",
        "journal",
        "country",
    )

    TREND_SERIES_BY = (
        "overall",
        "theory_interpretation",
        "theory_driven",
        "is_reporting",
        "type_of_consciousness",
        "technique",
        "finding_type",
        "task",
        "paradigm_family",
        "measure_type",
        "consciousness_measure",
        "stimulus_modality",
        "stimulus_category",
        "sample_type",
        "journal",
        "country",
    )

    SIGNAL_GROUP_BY = (
        "finding_type",
        "theory_interpretation",
        "is_ncc",
        "technique",
        "is_reporting",
    )

    def compare_theories_by_parameter(
        self,
        parameter: str,
        *,
        interpretation_relation: str = "pro",
        limit: int = 8,
        min_experiments: int | None = None,
        **filters: Any,
    ) -> dict[str, Any]:
        """Cross-tabulate a parameter across the four consciousness theories (ConTraSt 'Theories Comparison' department)."""
        if parameter not in self.THEORY_COMPARE_PARAMETERS:
            raise ValidationError("parameter", parameter, list(self.THEORY_COMPARE_PARAMETERS))
        rel = self._validate_vocab("interpretation_relation", interpretation_relation, "interpretation_relations")
        if limit is None or limit <= 0:
            limit = 8
        if min_experiments is not None and int(min_experiments) <= 0:
            min_experiments = None

        clean_filters = {
            k: v for k, v in filters.items()
            if k not in ("theory_interpretation", "interpretation_relation") and v is not None
        }
        theories = ["GNW", "FOT", "IIT", "HOT"]
        theory_results: dict[str, dict[str, Any]] = {}
        cat_totals: dict[str, int] = {}

        for th in theories:
            bd = self.summarize_breakdown(
                group_by=parameter,
                limit=50,
                theory_interpretation=th,
                interpretation_relation=rel,
                **clean_filters,
            )
            theory_results[th] = bd
            for b in bd["buckets"]:
                cat_totals[b["value"]] = cat_totals.get(b["value"], 0) + b["experiment_count"]

        top_categories = [
            k
            for k, total_cnt in sorted(cat_totals.items(), key=lambda kv: (-kv[1], kv[0]))
            if min_experiments is None or total_cnt >= int(min_experiments)
        ][:limit]

        rows: list[dict[str, Any]] = []
        for th in theories:
            bd = theory_results[th]
            bmap = {b["value"]: b for b in bd["buckets"]}
            tot_e = bd["total_experiment_count"]
            tot_p = bd["total_paper_count"]
            rows.append(
                {
                    "theory": th,
                    "total_experiments": tot_e,
                    "total_papers": tot_p,
                    "breakdown": [
                        {
                            "category": cat,
                            "experiment_count": bmap[cat]["experiment_count"] if cat in bmap else 0,
                            "paper_count": bmap[cat]["paper_count"] if cat in bmap else 0,
                            "percentage": round(100.0 * bmap[cat]["experiment_count"] / tot_e, 1)
                            if (cat in bmap and tot_e)
                            else 0.0,
                        }
                        for cat in top_categories
                    ],
                }
            )

        return {
            "snapshot_date": self.snapshot_date,
            "parameter": parameter,
            "interpretation_relation": rel,
            "filters_applied": clean_filters,
            "categories": top_categories,
            "theories": rows,
            "boundary_notes": [
                f"Comparing '{parameter}' across experiments coded as '{rel}' each theory family.",
                "An experiment can be interpreted as supporting/challenging multiple theories simultaneously.",
            ],
        }

    def get_trends_over_time(
        self,
        *,
        series_by: str = "theory_interpretation",
        cumulative: bool = False,
        interpretation_relation: str = "pro",
        top_n: int = 6,
        min_experiments: int | None = None,
        **filters: Any,
    ) -> dict[str, Any]:
        """Annual and cumulative publication trends over time (ConTraSt 'Trends Over Time' & 'Theory-Driven' departments)."""
        if series_by not in self.TREND_SERIES_BY:
            raise ValidationError("series_by", series_by, list(self.TREND_SERIES_BY))
        if top_n is None or top_n <= 0:
            top_n = 6
        if min_experiments is not None and int(min_experiments) <= 0:
            min_experiments = None

        clean_filters = {k: v for k, v in filters.items() if v is not None}
        if series_by == "theory_interpretation":
            rel = self._validate_vocab("interpretation_relation", interpretation_relation, "interpretation_relations")
            clean_filters.pop("interpretation_relation", None)
        else:
            rel = None

        clauses, params, filters_applied, boundary_notes = self._build_experiment_filter_sql(**clean_filters)
        if min_experiments is not None:
            filters_applied["min_experiments"] = int(min_experiments)
        clauses.append("s.year IS NOT NULL")

        join_sql = ""
        series_expr = "'All matching'"
        extra_clauses: list[str] = []
        extra_params: list[Any] = []

        if series_by == "theory_interpretation":
            join_sql = "JOIN experiment_interpretations g ON g.experiment_id = e.experiment_id"
            series_expr = "g.theory_code"
            extra_clauses.append("g.relation = ?")
            extra_params.append(rel)
            if filters_applied.get("theory_interpretation"):
                extra_clauses.append("g.theory_code = ?")
                extra_params.append(filters_applied["theory_interpretation"])
        elif series_by in ("theory_driven", "is_reporting", "type_of_consciousness"):
            series_expr = f"e.{series_by}"
        elif series_by == "technique":
            join_sql = "JOIN experiment_techniques g ON g.experiment_id = e.experiment_id"
            series_expr = "g.technique"
        elif series_by == "finding_type":
            join_sql = "JOIN finding_tags g ON g.experiment_id = e.experiment_id"
            series_expr = "g.tag_type"
            if filters_applied.get("finding_family"):
                extra_clauses.append("g.family = ?")
                extra_params.append(filters_applied["finding_family"])
            if filters.get("is_ncc") is not None:
                extra_clauses.append("g.is_ncc = ?")
                extra_params.append(1 if filters["is_ncc"] else 0)
            elif not filters.get("include_non_ncc"):
                extra_clauses.append("g.is_ncc = 1")
                filters_applied["is_ncc"] = True
        elif series_by == "task":
            join_sql = "JOIN experiment_tasks g ON g.experiment_id = e.experiment_id"
            series_expr = "g.task"
        elif series_by == "paradigm_family":
            join_sql = "JOIN experiment_paradigms g ON g.experiment_id = e.experiment_id"
            series_expr = "g.paradigm_family"
        elif series_by == "measure_type":
            join_sql = "JOIN experiment_measures g ON g.experiment_id = e.experiment_id"
            series_expr = "g.measure_type"
        elif series_by == "consciousness_measure":
            join_sql = "JOIN experiment_consciousness_measures g ON g.experiment_id = e.experiment_id"
            series_expr = "g.measure_type"
        elif series_by == "stimulus_modality":
            join_sql = "JOIN experiment_stimuli g ON g.experiment_id = e.experiment_id"
            series_expr = "g.modality"
            extra_clauses.append("g.modality IS NOT NULL AND g.modality != ''")
        elif series_by == "stimulus_category":
            join_sql = "JOIN experiment_stimuli g ON g.experiment_id = e.experiment_id"
            series_expr = "g.category"
        elif series_by == "sample_type":
            join_sql = "JOIN experiment_samples g ON g.experiment_id = e.experiment_id"
            series_expr = "g.sample_type"
        elif series_by == "journal":
            series_expr = "s.journal"
        elif series_by == "country":
            join_sql = "JOIN study_countries g ON g.doi = s.doi"
            series_expr = "g.country"

        where_sql = f"WHERE {' AND '.join(clauses + extra_clauses)}"
        rows = self._conn.execute(
            f"""
            SELECT s.year AS yr, {series_expr} AS ser,
                   COUNT(DISTINCT e.experiment_id) AS exp_cnt,
                   COUNT(DISTINCT e.doi) AS paper_cnt
            FROM experiments e
            JOIN studies s ON s.doi = e.doi
            {join_sql}
            {where_sql}
            GROUP BY yr, ser
            ORDER BY yr ASC, ser ASC
            """,
            [*params, *extra_params],
        ).fetchall()

        if not rows:
            return {
                "snapshot_date": self.snapshot_date,
                "series_by": series_by,
                "cumulative": bool(cumulative),
                "filters_applied": filters_applied,
                "years": [],
                "series": [],
                "boundary_notes": boundary_notes,
            }

        years = sorted({int(r["yr"]) for r in rows})
        by_series: dict[str, dict[int, int]] = {}
        series_totals: dict[str, int] = {}
        for r in rows:
            s_name = str(r["ser"])
            yr = int(r["yr"])
            cnt = int(r["exp_cnt"])
            by_series.setdefault(s_name, {})[yr] = cnt
            series_totals[s_name] = series_totals.get(s_name, 0) + cnt

        ordered_names = [
            k
            for k, total_cnt in sorted(series_totals.items(), key=lambda kv: (-kv[1], kv[0]))
            if min_experiments is None or total_cnt >= int(min_experiments)
        ][:top_n]

        series_out: list[dict[str, Any]] = []
        for s_name in ordered_names:
            ymap = by_series[s_name]
            annual = [ymap.get(y, 0) for y in years]
            cum: list[int] = []
            running = 0
            for c in annual:
                running += c
                cum.append(running)
            peak_val = max(annual) if annual else 0
            peak_yr = years[annual.index(peak_val)] if annual else None
            series_out.append(
                {
                    "name": s_name,
                    "total_experiments": running,
                    "peak_year": peak_yr,
                    "peak_count": peak_val,
                    "first_year": next((y for y, c in zip(years, annual) if c > 0), None),
                    "latest_year": next((y for y, c in zip(reversed(years), reversed(annual)) if c > 0), None),
                    "annual": annual,
                    "cumulative": cum,
                }
            )

        if series_by == "theory_interpretation":
            boundary_notes.append(f"Trends show experiments coded as '{rel}' each theory family by publication year.")

        return {
            "snapshot_date": self.snapshot_date,
            "series_by": series_by,
            "cumulative": bool(cumulative),
            "interpretation_relation": rel,
            "filters_applied": filters_applied,
            "years": years,
            "year_range": [years[0], years[-1]],
            "series": series_out,
            "boundary_notes": boundary_notes,
        }

    @staticmethod
    def _quantiles(vals: list[float]) -> tuple[float, float, float]:
        s = sorted(vals)
        n = len(s)
        if n == 0:
            return (0.0, 0.0, 0.0)
        if n == 1:
            return (round(s[0], 1), round(s[0], 1), round(s[0], 1))
        med = statistics.median(s)
        lo = s[: n // 2]
        hi = s[(n + 1) // 2 :]
        q25 = statistics.median(lo) if lo else s[0]
        q75 = statistics.median(hi) if hi else s[-1]
        return (round(q25, 1), round(med, 1), round(q75, 1))

    def _query_signal_family(
        self,
        *,
        family: str,
        low_col: str,
        high_col: str,
        unit: str,
        group_by: str,
        limit: int,
        filters: dict[str, Any],
    ) -> dict[str, Any]:
        if group_by not in self.SIGNAL_GROUP_BY:
            raise ValidationError("group_by", group_by, list(self.SIGNAL_GROUP_BY))
        if limit is None or limit <= 0:
            limit = 15

        # Handle tag-level filters directly on the signal finding_tags row `ft`
        ft_clauses = [f"ft.family = ?", f"ft.{low_col} IS NOT NULL"]
        ft_params: list[Any] = [family]

        exp_filters = dict(filters)
        ft_finding_type = exp_filters.pop("finding_type", None)
        ft_finding_types = exp_filters.pop("finding_types", None)
        ft_techniques = exp_filters.pop("techniques", None)
        ft_is_ncc = exp_filters.pop("is_ncc", None)
        ft_include_non_ncc = bool(exp_filters.pop("include_non_ncc", False))
        ft_rel = exp_filters.get("interpretation_relation")

        # Default to is_ncc=True (positive NCC findings) unless grouping by is_ncc or caller opted into non-NCC
        defaulted_ncc_true = (ft_is_ncc is None) and (not ft_include_non_ncc) and (group_by != "is_ncc")
        effective_is_ncc: bool | None = True if defaulted_ncc_true else ft_is_ncc

        # Support single string OR list for finding_type / finding_types
        raw_ft_list: list[str] = []
        if isinstance(ft_finding_type, list):
            raw_ft_list.extend(str(x) for x in ft_finding_type if x)
        elif ft_finding_type is not None:
            raw_ft_list.append(str(ft_finding_type))
        if isinstance(ft_finding_types, list):
            raw_ft_list.extend(str(x) for x in ft_finding_types if x)
        elif ft_finding_types is not None:
            raw_ft_list.append(str(ft_finding_types))

        validated_fts: list[str] = []
        if raw_ft_list:
            for item in raw_ft_list:
                validated_fts.append(self._validate_vocab("finding_type", item, "finding_types"))
            validated_fts = list(dict.fromkeys(validated_fts))
            placeholders = ", ".join("?" for _ in validated_fts)
            ft_clauses.append(f"ft.tag_type IN ({placeholders})")
            ft_params.extend(validated_fts)

        # Support single string OR list for technique / techniques
        raw_tech_list: list[str] = []
        single_tech = exp_filters.get("technique")
        if isinstance(single_tech, list):
            exp_filters.pop("technique")
            raw_tech_list.extend(str(x) for x in single_tech if x)
        if isinstance(ft_techniques, list):
            raw_tech_list.extend(str(x) for x in ft_techniques if x)
        elif ft_techniques is not None:
            raw_tech_list.append(str(ft_techniques))
        validated_techs: list[str] = []
        if raw_tech_list:
            if "technique" in exp_filters and isinstance(exp_filters["technique"], str):
                raw_tech_list.insert(0, exp_filters.pop("technique"))
            for item in raw_tech_list:
                validated_techs.append(self._validate_vocab("technique", item, "techniques"))
            validated_techs = list(dict.fromkeys(validated_techs))

        base_ft_clauses = list(ft_clauses)
        base_ft_params = list(ft_params)
        if effective_is_ncc is not None:
            ft_clauses.append("ft.is_ncc = ?")
            ft_params.append(1 if effective_is_ncc else 0)

        clauses, params, filters_applied, boundary_notes = self._build_experiment_filter_sql(**exp_filters)
        if validated_fts:
            filters_applied["finding_type"] = validated_fts[0] if len(validated_fts) == 1 else validated_fts
        if validated_techs:
            placeholders = ", ".join("?" for _ in validated_techs)
            clauses.append(
                f"EXISTS (SELECT 1 FROM experiment_techniques et WHERE et.experiment_id = e.experiment_id AND et.technique IN ({placeholders}))"
            )
            params.extend(validated_techs)
            filters_applied["technique"] = validated_techs[0] if len(validated_techs) == 1 else validated_techs
        if effective_is_ncc is not None:
            filters_applied["is_ncc"] = bool(effective_is_ncc)
        elif ft_include_non_ncc:
            filters_applied["include_non_ncc"] = True

        join_sql = "JOIN finding_tags ft ON ft.experiment_id = e.experiment_id"
        group_expr = "ft.tag_type"
        extra_clauses: list[str] = []
        extra_params: list[Any] = []

        if group_by == "finding_type":
            group_expr = "ft.tag_type"
        elif group_by == "is_ncc":
            group_expr = "CASE WHEN ft.is_ncc = 1 THEN 'NCC' ELSE 'Non-NCC' END"
        elif group_by == "technique":
            group_expr = "COALESCE(NULLIF(ft.technique, ''), 'Unspecified')"
        elif group_by == "is_reporting":
            group_expr = "e.is_reporting"
        elif group_by == "theory_interpretation":
            join_sql += " JOIN experiment_interpretations g ON g.experiment_id = e.experiment_id"
            group_expr = "g.theory_code"
            rel_val = filters_applied.get("interpretation_relation") or "pro"
            extra_clauses.append("g.relation = ?")
            extra_params.append(rel_val)

        where_sql = f"WHERE {' AND '.join(clauses + ft_clauses + extra_clauses)}"
        raw_rows = self._conn.execute(
            f"""
            SELECT {group_expr} AS grp,
                   e.experiment_id,
                   e.doi,
                   ft.{low_col} AS lo,
                   COALESCE(ft.{high_col}, ft.{low_col}) AS hi,
                   ft.is_ncc
            FROM experiments e
            JOIN studies s ON s.doi = e.doi
            {join_sql}
            {where_sql}
            """,
            [*params, *ft_params, *extra_params],
        ).fetchall()

        all_exps: set[int] = set()
        all_dois: set[str] = set()
        grouped: dict[str, dict[str, Any]] = {}

        for r in raw_rows:
            g = str(r["grp"])
            eid = int(r["experiment_id"])
            doi = str(r["doi"])
            lo = float(r["lo"])
            hi = float(r["hi"])
            all_exps.add(eid)
            all_dois.add(doi)
            bucket = grouped.setdefault(g, {"exps": set(), "dois": set(), "lows": [], "highs": []})
            bucket["exps"].add(eid)
            bucket["dois"].add(doi)
            bucket["lows"].append(lo)
            bucket["highs"].append(hi)

        # When defaulted to is_ncc=True, also compute exact non-NCC (is_NCC=False) counts per group
        nn_by_group: dict[str, tuple[int, int]] = {}
        nn_total_exps: set[int] = set()
        nn_total_dois: set[str] = set()
        if defaulted_ncc_true:
            nn_ft_clauses = base_ft_clauses + ["ft.is_ncc = 0"]
            nn_ft_params = list(base_ft_params)
            nn_where_sql = f"WHERE {' AND '.join(clauses + nn_ft_clauses + extra_clauses)}"
            nn_rows = self._conn.execute(
                f"""
                SELECT {group_expr} AS grp, e.experiment_id, e.doi
                FROM experiments e
                JOIN studies s ON s.doi = e.doi
                {join_sql}
                {nn_where_sql}
                """,
                [*params, *nn_ft_params, *extra_params],
            ).fetchall()
            tmp_nn: dict[str, dict[str, set[Any]]] = {}
            for r in nn_rows:
                g = str(r["grp"])
                eid = int(r["experiment_id"])
                doi = str(r["doi"])
                nn_total_exps.add(eid)
                nn_total_dois.add(doi)
                slot = tmp_nn.setdefault(g, {"exps": set(), "dois": set()})
                slot["exps"].add(eid)
                slot["dois"].add(doi)
            nn_by_group = {g: (len(d["exps"]), len(d["dois"])) for g, d in tmp_nn.items()}

        groups_out: list[dict[str, Any]] = []
        for g, data in sorted(grouped.items(), key=lambda kv: (-len(kv[1]["exps"]), kv[0]))[:limit]:
            lo_q25, lo_med, lo_q75 = self._quantiles(data["lows"])
            hi_q25, hi_med, hi_q75 = self._quantiles(data["highs"])
            g_dict: dict[str, Any] = {
                "group": g,
                "experiment_count": len(data["exps"]),
                "paper_count": len(data["dois"]),
                "tag_count": len(data["lows"]),
                "start_min": round(min(data["lows"]), 1),
                "start_q25": lo_q25,
                "start_median": lo_med,
                "start_mean": round(sum(data["lows"]) / len(data["lows"]), 1),
                "end_median": hi_med,
                "end_q75": hi_q75,
                "end_mean": round(sum(data["highs"]) / len(data["highs"]), 1),
                "end_max": round(max(data["highs"]), 1),
            }
            if defaulted_ncc_true:
                nn_e, nn_p = nn_by_group.get(g, (0, 0))
                g_dict["non_ncc_experiments"] = nn_e
                g_dict["non_ncc_papers"] = nn_p
            groups_out.append(g_dict)

        extra_ncc_fields: dict[str, Any] = {}
        if defaulted_ncc_true:
            extra_ncc_fields["non_ncc_experiment_count"] = len(nn_total_exps)
            extra_ncc_fields["non_ncc_paper_count"] = len(nn_total_dois)
            if nn_total_exps:
                nn_summary = ", ".join(
                    f"{g} ({e} exp)" for g, (e, _p) in sorted(nn_by_group.items(), key=lambda kv: (-kv[1][0], kv[0]))[:6]
                )
                boundary_notes.append(
                    f"Defaulted to is_NCC=True (positive NCC findings). Separate non-NCC (is_NCC=False) findings also appeared in "
                    f"{len(nn_total_exps)} experiments ({len(nn_total_dois)} papers): {nn_summary} — disclose these separate non-NCC counts in your answer."
                )
            else:
                boundary_notes.append(
                    "Defaulted to is_NCC=True (positive NCC findings). 0 non-NCC (is_NCC=False) experiments matched these filters."
                )

        return {
            "snapshot_date": self.snapshot_date,
            "family": family,
            "unit": unit,
            "group_by": group_by,
            "total_experiment_count": len(all_exps),
            "total_paper_count": len(all_dois),
            "total_tag_count": len(raw_rows),
            **extra_ncc_fields,
            "filters_applied": filters_applied,
            "groups": groups_out,
            "boundary_notes": boundary_notes
            + [f"Aggregated across {len(raw_rows)} coded '{family}' FindingTag intervals (unit: {unit})."],
        }

    def get_timings(
        self,
        *,
        group_by: str = "finding_type",
        limit: int = 12,
        **filters: Any,
    ) -> dict[str, Any]:
        """Summarize Temporal FindingTag onset-offset intervals in milliseconds (ConTraSt 'Timings' department)."""
        return self._query_signal_family(
            family="Temporal",
            low_col="onset",
            high_col="offset",
            unit="ms",
            group_by=group_by,
            limit=limit,
            filters=filters,
        )

    def get_frequencies(
        self,
        *,
        group_by: str = "finding_type",
        limit: int = 12,
        **filters: Any,
    ) -> dict[str, Any]:
        """Summarize Frequency FindingTag Hz bands (ConTraSt 'Frequencies' department)."""
        return self._query_signal_family(
            family="Frequency",
            low_col="band_lower_bound",
            high_col="band_higher_bound",
            unit="Hz",
            group_by=group_by,
            limit=limit,
            filters=filters,
        )

    def get_parameter_sunburst(
        self,
        parameter: str,
        *,
        website_both_mode: bool = False,
        interpretation_relation: str = "pro",
        limit: int = 12,
        min_experiments: int | None = None,
        **filters: Any,
    ) -> dict[str, Any]:
        """Exact 2-ring ConTraSt 'Parameters Distribution Pie' sunburst: inner=parameter, outer=theory combinations."""
        if parameter not in self.GROUP_BY_FIELDS or parameter in ("year", "theory_interpretation"):
            return {"parameter": parameter, "items": []}
        if limit is None or limit <= 0:
            limit = 12
        if min_experiments is not None and int(min_experiments) <= 0:
            min_experiments = None

        # Replicate ConTraSt website toggle semantics when website_both_mode=True
        eff_filters = dict(filters)
        if website_both_mode:
            if eff_filters.get("is_reporting") in ("report", "no_report"):
                eff_filters["include_both_in_reporting"] = True
        toc_both_mode = website_both_mode and eff_filters.get("type_of_consciousness") in ("content", "state")
        toc_target = eff_filters.pop("type_of_consciousness", None) if toc_both_mode else None

        clauses, params, filters_applied, _ = self._build_experiment_filter_sql(**eff_filters)
        if toc_both_mode and toc_target:
            clauses.append("e.type_of_consciousness IN (?, 'both')")
            params.append(toc_target)
            filters_applied["type_of_consciousness"] = toc_target

        join_sql = ""
        param_expr = ""
        extra_clauses: list[str] = []
        if parameter in ("is_reporting", "type_of_consciousness", "theory_driven", "type_of_experiment"):
            param_expr = f"e.{parameter}"
        elif parameter == "journal":
            param_expr = "s.journal"
        elif parameter == "technique":
            join_sql = "JOIN experiment_techniques g ON g.experiment_id = e.experiment_id"
            param_expr = "g.technique"
        elif parameter == "paradigm_family":
            join_sql = "JOIN experiment_paradigms g ON g.experiment_id = e.experiment_id"
            param_expr = "g.paradigm_family"
        elif parameter == "paradigm":
            join_sql = "JOIN experiment_paradigms g ON g.experiment_id = e.experiment_id"
            param_expr = "g.paradigm"
        elif parameter == "stimulus_category":
            join_sql = "JOIN experiment_stimuli g ON g.experiment_id = e.experiment_id"
            param_expr = "g.category"
        elif parameter == "stimulus_modality":
            join_sql = "JOIN experiment_stimuli g ON g.experiment_id = e.experiment_id"
            param_expr = "g.modality"
            extra_clauses.append("g.modality IS NOT NULL AND g.modality != ''")
        elif parameter == "finding_family":
            join_sql = "JOIN finding_tags g ON g.experiment_id = e.experiment_id"
            param_expr = "g.family"
        elif parameter == "finding_type":
            join_sql = "JOIN finding_tags g ON g.experiment_id = e.experiment_id"
            param_expr = "g.tag_type"
            if filters.get("is_ncc") is not None:
                extra_clauses.append("g.is_ncc = 1" if filters["is_ncc"] else "g.is_ncc = 0")
            elif not filters.get("include_non_ncc"):
                extra_clauses.append("g.is_ncc = 1")
        elif parameter == "atlas_tag":
            join_sql = "JOIN finding_tag_atlas_tags g ON g.experiment_id = e.experiment_id"
            param_expr = "g.atlas_tag"
            if filters.get("is_ncc") is True or filters_applied.get("atlas_scope") == "ncc_only":
                extra_clauses.append("g.is_ncc = 1")
        elif parameter == "task":
            join_sql = "JOIN experiment_tasks g ON g.experiment_id = e.experiment_id"
            param_expr = "g.task"
        elif parameter == "measure_type":
            join_sql = "JOIN experiment_measures g ON g.experiment_id = e.experiment_id"
            param_expr = "g.measure_type"
        elif parameter == "consciousness_measure":
            join_sql = "JOIN experiment_consciousness_measures g ON g.experiment_id = e.experiment_id"
            param_expr = "g.measure_type"
        elif parameter == "country":
            join_sql = "JOIN study_countries g ON g.doi = s.doi"
            param_expr = "g.country"
        elif parameter == "sample_type":
            join_sql = "JOIN experiment_samples g ON g.experiment_id = e.experiment_id"
            param_expr = "g.sample_type"
        elif parameter == "driven_by_theory":
            join_sql = "JOIN experiment_driven_theories g ON g.experiment_id = e.experiment_id"
            param_expr = "g.theory_code"
        else:
            return {"parameter": parameter, "items": []}

        rel = self._validate_vocab("interpretation_relation", interpretation_relation, "interpretation_relations")
        all_clauses = clauses + extra_clauses
        where_sql = f"WHERE {' AND '.join(all_clauses)}" if all_clauses else ""

        rows = self._conn.execute(
            f"""
            SELECT {param_expr} AS pval,
                   (SELECT GROUP_CONCAT(tc, ' & ') FROM (
                       SELECT DISTINCT CASE WHEN ei.theory_code = 'GNW' THEN 'GWT' ELSE ei.theory_code END AS tc
                       FROM experiment_interpretations ei
                       WHERE ei.experiment_id = e.experiment_id AND ei.relation = ?
                       ORDER BY tc
                   )) AS combo,
                   COUNT(DISTINCT e.experiment_id) AS exp_cnt,
                   COUNT(DISTINCT e.doi) AS paper_cnt
            FROM experiments e
            JOIN studies s ON s.doi = e.doi
            {join_sql}
            {where_sql}
            GROUP BY pval, combo
            HAVING combo IS NOT NULL
            ORDER BY pval ASC, exp_cnt DESC
            """,
            [rel, *params],
        ).fetchall()

        by_param: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            pv = str(r["pval"])
            by_param.setdefault(pv, []).append(
                {
                    "theory_combo": str(r["combo"]),
                    "experiments": int(r["exp_cnt"]),
                    "papers": int(r["paper_cnt"]),
                }
            )

        items = [
            {
                "label": pv,
                "total": sum(c["experiments"] for c in combos),
                "children": sorted(combos, key=lambda x: (-x["experiments"], x["theory_combo"])),
            }
            for pv, combos in sorted(by_param.items(), key=lambda kv: (-sum(c["experiments"] for c in kv[1]), kv[0]))
            if min_experiments is None or sum(c["experiments"] for c in combos) >= int(min_experiments)
        ][:limit]
        return {
            "snapshot_date": self.snapshot_date,
            "parameter": parameter,
            "interpretation_relation": rel,
            "website_both_mode": website_both_mode,
            "filters_applied": filters_applied,
            "items": items,
        }

    def list_excluded_studies(self, search: str | None = None) -> dict[str, Any]:
        """Return studies recorded in ConTraSt's public excluded_studies endpoint."""
        if search:
            like = f"%{search.strip().lower()}%"
            rows = self._conn.execute(
                """
                SELECT * FROM excluded_studies
                WHERE LOWER(COALESCE(title, '')) LIKE ?
                   OR LOWER(COALESCE(doi, '')) LIKE ?
                   OR LOWER(COALESCE(exclusion_reason, '')) LIKE ?
                ORDER BY year DESC, doi ASC
                """,
                (like, like, like),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM excluded_studies ORDER BY year DESC, doi ASC"
            ).fetchall()

        return {
            "snapshot_date": self.snapshot_date,
            "count": len(rows),
            "excluded_studies": [
                {
                    "doi": r["doi"],
                    "title": r["title"],
                    "year": r["year"],
                    "journal": r["journal"],
                    "exclusion_reason": r["exclusion_reason"],
                    "research_area": r["research_area"],
                    "sub_research_area": r["sub_research_area"],
                    "authors": json.loads(r["authors_json"] or "[]"),
                }
                for r in rows
            ],
        }
