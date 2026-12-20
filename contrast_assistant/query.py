"""Deterministic, vocabulary-validated query and aggregation engine over a ConTraSt SQLite snapshot."""

from __future__ import annotations

import difflib
import json
import sqlite3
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
        "journal",
        "country",
        "sample_type",
    )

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
        all_vals = list(vmap.values())
        suggestions = difflib.get_close_matches(value.strip(), all_vals, n=5, cutoff=0.5)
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
        **filters: Any,
    ) -> dict[str, Any]:
        """Group matching experiments by an axis, returning exact experiment and distinct paper counts per bucket."""
        if limit is None or limit <= 0:
            limit = 50
        if group_by not in self.GROUP_BY_FIELDS:
            raise ValidationError("group_by", group_by, list(self.GROUP_BY_FIELDS))

        clauses, params, filters_applied, boundary_notes = self._build_experiment_filter_sql(**filters)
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
            multi_valued = True
        elif group_by == "finding_type":
            join_sql = "JOIN finding_tags g ON g.experiment_id = e.experiment_id"
            group_expr = "g.tag_type"
            multi_valued = True
        elif group_by == "atlas_tag":
            join_sql = "JOIN finding_tag_atlas_tags g ON g.experiment_id = e.experiment_id"
            group_expr = "g.atlas_tag"
            if filters.get("is_ncc") is True or filters_applied.get("atlas_scope") == "ncc_only":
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
            ORDER BY {order_sql}
            LIMIT ?
            """,
            [*params, *extra_params, limit],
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

        return {
            "snapshot_date": self.snapshot_date,
            "group_by": group_by,
            "total_paper_count": tot["paper_cnt"],
            "total_experiment_count": tot["exp_cnt"],
            "filters_applied": filters_applied,
            "boundary_notes": boundary_notes,
            "buckets": [
                {
                    "value": r["bucket"],
                    "experiment_count": r["exp_cnt"],
                    "paper_count": r["paper_cnt"],
                }
                for r in rows
            ],
        }

    def compare_groups(
        self,
        compare_by: str,
        **filters: Any,
    ) -> dict[str, Any]:
        """Side-by-side comparison across a key dimension (e.g., is_reporting or theory_interpretation) under shared filters."""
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

        return self.summarize_breakdown(group_by=compare_by, **filters)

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
