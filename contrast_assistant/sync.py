"""Sync public ConTraSt API endpoints into a dated local snapshot and normalized SQLite DB."""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
import sqlite3
import urllib.request
from pathlib import Path
from typing import Any

BASE_URL = "https://contrastdb.tau.ac.il"
ENDPOINTS = {
    "experiments_csv": f"{BASE_URL}/api/studies/experiments_graphs/trends_over_years/?breakdown=reporting&is_csv=true",
    "studies_form": f"{BASE_URL}/api/configuration/configuration/studies_form/",
    "graphs_config": f"{BASE_URL}/api/configuration/configuration/graphs/",
    "excluded_studies": f"{BASE_URL}/api/studies/excluded_studies/?page_size=100",
}

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

THEORY_CODE_MAP = {
    "GNW": "GNW",
    "GWT": "GNW",
    "GLOBAL WORKSPACE": "GNW",
    "FOT": "FOT",
    "RPT": "FOT",
    "FIRST ORDER & PREDICTIVE PROCESSING": "FOT",
    "FIRST-ORDER & PP": "FOT",
    "IIT": "IIT",
    "INTEGRATED INFORMATION": "IIT",
    "HOT": "HOT",
    "HIGHER ORDER": "HOT",
    "HIGHER-ORDER": "HOT",
}


def canonical_theory_code(raw: str) -> str:
    key = raw.strip().upper()
    return THEORY_CODE_MAP.get(key, raw.strip())


def _http_get_text(url: str, accept: str = "*/*", timeout: int = 45) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": accept,
            "User-Agent": "contrast-research-assistant/0.1",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8-sig")


def _http_get_json(url: str, timeout: int = 45) -> Any:
    return json.loads(_http_get_text(url, accept="application/json", timeout=timeout))


def _fetch_paginated_results(url: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    next_url: str | None = url
    while next_url:
        payload = _http_get_json(next_url)
        if isinstance(payload, list):
            results.extend(payload)
            break
        results.extend(payload.get("results", []))
        next_url = payload.get("next")
    return results


def _split_multi(val: str | None) -> list[str]:
    if not val:
        return []
    return [part.strip() for part in val.split("||") if part.strip()]


def _parse_int(val: str | None) -> int | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() == "none":
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _parse_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() == "none":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_sample(raw: str) -> tuple[str, int | None, int | None]:
    m = re.match(
        r"^(?P<stype>.+?)\s*-total:\s*(?P<total>\S+)\s*-included:\s*(?P<inc>\S+)\s*$",
        raw.strip(),
    )
    if m:
        return (
            m.group("stype").strip(),
            _parse_int(m.group("total")),
            _parse_int(m.group("inc")),
        )
    return raw.strip(), None, None


def _parse_stimulus(raw: str) -> tuple[str, str | None, str | None]:
    # Format: "category: Geometric Shapes (Other) -modality: Visual"
    m = re.match(r"^category:\s*(?P<cat>.+?)\s*-modality:\s*(?P<mod>.*)$", raw.strip())
    if not m:
        return raw.strip(), None, None
    cat_raw = m.group("cat").strip()
    modality = m.group("mod").strip() or None
    sub_m = re.match(r"^(?P<cat>.+?)\s*\((?P<sub>[^()]+)\)\s*$", cat_raw)
    if sub_m:
        return sub_m.group("cat").strip(), sub_m.group("sub").strip(), modality
    return cat_raw, None, modality


def _parse_consciousness_measure(raw: str) -> tuple[str, str | None]:
    m = re.match(r"^(?P<mtype>.+?)\s*-\s*phase:\s*(?P<phase>.*)$", raw.strip())
    if m:
        return m.group("mtype").strip(), m.group("phase").strip() or None
    return raw.strip(), None


def _parse_measure(raw: str) -> tuple[str, str | None]:
    if "|" in raw:
        left, right = raw.split("|", 1)
        return left.strip(), right.strip() or None
    return raw.strip(), None


def _parse_interpretation(raw: str) -> list[tuple[str, str, str]]:
    # Format: "FOT & GWT - pro" or "GWT - challenges"
    if " - " not in raw:
        return [(canonical_theory_code(raw), "", raw.strip())]
    theories_part, relation = raw.rsplit(" - ", 1)
    relation = relation.strip().lower()
    out = []
    for t in theories_part.split("&"):
        t = t.strip()
        if t:
            out.append((canonical_theory_code(t), relation, raw.strip()))
    return out


def _parse_finding_tag(raw: str) -> dict[str, Any]:
    known_keys = {
        "type",
        "family",
        "is_NCC",
        "technique",
        "notes",
        "atlas_tags",
        "onset",
        "offset",
        "analysis_type",
        "direction",
        "band_lower_bound",
        "band_higher_bound",
    }
    parsed: dict[str, str] = {}
    last_key: str | None = None
    for part in raw.split("|"):
        part_s = part.strip()
        if ":" in part_s:
            k, v = part_s.split(":", 1)
            k_s = k.strip()
            if k_s in known_keys:
                parsed[k_s] = v.strip()
                last_key = k_s
                continue
        # Handle literal '|' inside notes
        if last_key is not None:
            parsed[last_key] = f"{parsed[last_key]} | {part_s}"

    is_ncc_raw = parsed.get("is_NCC", "").strip().lower()
    is_ncc = 1 if is_ncc_raw == "true" else 0
    atlas_raw = parsed.get("atlas_tags", "").strip()
    atlas_tags = [a.strip() for a in atlas_raw.split("|") if a.strip()] if atlas_raw else []
    return {
        "tag_type": parsed.get("type", "").strip(),
        "family": parsed.get("family", "").strip(),
        "is_ncc": is_ncc,
        "technique": parsed.get("technique", "").strip() or None,
        "notes": parsed.get("notes", "").strip(),
        "atlas_tags": atlas_tags,
        "onset": _parse_float(parsed.get("onset")),
        "offset": _parse_float(parsed.get("offset")),
        "analysis_type": parsed.get("analysis_type", "").strip() or None,
        "direction": parsed.get("direction", "").strip() or None,
        "band_lower_bound": _parse_float(parsed.get("band_lower_bound")),
        "band_higher_bound": _parse_float(parsed.get("band_higher_bound")),
    }


SCHEMA_SQL = """
CREATE TABLE snapshot_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE vocabulary (
    category TEXT NOT NULL,
    value TEXT NOT NULL,
    parent TEXT,
    extra_json TEXT,
    PRIMARY KEY (category, value)
);

CREATE TABLE studies (
    doi TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    year INTEGER,
    journal TEXT,
    is_author_submitter TEXT,
    authors_json TEXT NOT NULL,
    countries_json TEXT NOT NULL
);

CREATE TABLE study_authors (
    doi TEXT NOT NULL,
    author TEXT NOT NULL,
    PRIMARY KEY (doi, author)
);

CREATE TABLE study_countries (
    doi TEXT NOT NULL,
    country TEXT NOT NULL,
    PRIMARY KEY (doi, country)
);

CREATE TABLE experiments (
    experiment_id INTEGER PRIMARY KEY,
    doi TEXT NOT NULL REFERENCES studies(doi),
    type_of_experiment TEXT,
    theory_driven TEXT,
    type_of_consciousness TEXT,
    is_reporting TEXT,
    ncc_results_summary TEXT,
    paradigms_notes TEXT,
    sample_notes TEXT,
    tasks_notes TEXT,
    stimuli_notes TEXT,
    consciousness_measures_notes TEXT
);

CREATE TABLE experiment_techniques (
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    technique TEXT NOT NULL,
    PRIMARY KEY (experiment_id, technique)
);

CREATE TABLE experiment_paradigms (
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    paradigm TEXT NOT NULL,
    paradigm_family TEXT,
    PRIMARY KEY (experiment_id, paradigm)
);

CREATE TABLE experiment_driven_theories (
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    theory_code TEXT NOT NULL,
    PRIMARY KEY (experiment_id, theory_code)
);

CREATE TABLE experiment_interpretations (
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    theory_code TEXT NOT NULL,
    relation TEXT NOT NULL,
    raw_label TEXT NOT NULL,
    PRIMARY KEY (experiment_id, theory_code, relation, raw_label)
);

CREATE TABLE experiment_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    sample_type TEXT NOT NULL,
    total_n INTEGER,
    included_n INTEGER
);

CREATE TABLE experiment_tasks (
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    task TEXT NOT NULL,
    PRIMARY KEY (experiment_id, task)
);

CREATE TABLE experiment_stimuli (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    category TEXT NOT NULL,
    subcategory TEXT,
    modality TEXT
);

CREATE TABLE experiment_consciousness_measures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    measure_type TEXT NOT NULL,
    phase TEXT
);

CREATE TABLE experiment_measures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    measure_type TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE finding_tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    tag_type TEXT NOT NULL,
    family TEXT NOT NULL,
    is_ncc INTEGER NOT NULL,
    technique TEXT,
    notes TEXT,
    atlas_tags_raw TEXT,
    onset REAL,
    offset REAL,
    analysis_type TEXT,
    direction TEXT,
    band_lower_bound REAL,
    band_higher_bound REAL
);

CREATE TABLE finding_tag_atlas_tags (
    finding_tag_id INTEGER NOT NULL REFERENCES finding_tags(id),
    experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
    atlas_tag TEXT NOT NULL,
    is_ncc INTEGER NOT NULL,
    PRIMARY KEY (finding_tag_id, atlas_tag)
);

CREATE TABLE excluded_studies (
    doi TEXT PRIMARY KEY,
    title TEXT,
    year INTEGER,
    journal TEXT,
    exclusion_reason TEXT,
    research_area TEXT,
    sub_research_area TEXT,
    authors_json TEXT
);

CREATE INDEX idx_exp_doi ON experiments(doi);
CREATE INDEX idx_exp_reporting ON experiments(is_reporting);
CREATE INDEX idx_exp_consciousness ON experiments(type_of_consciousness);
CREATE INDEX idx_exp_theory_driven ON experiments(theory_driven);
CREATE INDEX idx_ft_exp ON finding_tags(experiment_id);
CREATE INDEX idx_ft_atlas ON finding_tag_atlas_tags(atlas_tag, is_ncc);
CREATE INDEX idx_ft_atlas_exp ON finding_tag_atlas_tags(experiment_id, atlas_tag);
CREATE INDEX idx_ft_family ON finding_tags(family);
CREATE INDEX idx_ft_type ON finding_tags(tag_type);
CREATE INDEX idx_interp_theory ON experiment_interpretations(theory_code, relation);
CREATE INDEX idx_tech_val ON experiment_techniques(technique);
CREATE INDEX idx_paradigm_fam ON experiment_paradigms(paradigm_family);
"""


def _build_paradigm_parent_map(studies_form: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in studies_form.get("available_paradigms_families", []):
        name = item.get("name")
        if name:
            mapping[name] = name
    for item in studies_form.get("available_paradigms", []):
        name = item.get("name")
        parent = item.get("parent") or name
        if name:
            mapping[name] = parent
    for item in studies_form.get("available_paradigms_sub_types", []):
        name = item.get("name")
        parent = item.get("parent") or name
        if name:
            # Resolve to top-level family if parent itself has a parent
            mapping[name] = mapping.get(parent, parent)
    return mapping


def _populate_vocabulary(
    cur: sqlite3.Cursor,
    studies_form: dict[str, Any],
    graphs_config: dict[str, Any],
) -> None:
    def add_items(category: str, items: list[Any], parent_key: str | None = None) -> None:
        for item in items:
            if isinstance(item, dict):
                val = str(item.get("name", "")).strip()
                if not val:
                    continue
                parent = str(item[parent_key]) if parent_key and item.get(parent_key) is not None else None
                cur.execute(
                    "INSERT OR REPLACE INTO vocabulary(category, value, parent, extra_json) VALUES (?, ?, ?, ?)",
                    (category, val, parent, json.dumps(item)),
                )
            else:
                val = str(item).strip()
                if not val:
                    continue
                cur.execute(
                    "INSERT OR REPLACE INTO vocabulary(category, value, parent, extra_json) VALUES (?, ?, ?, ?)",
                    (category, val, None, None),
                )

    add_items("techniques", studies_form.get("available_techniques", []))
    add_items("theories", studies_form.get("available_theories", []), parent_key="parent")
    add_items("parent_theories", graphs_config.get("available_parent_theories", []))
    add_items("paradigm_families", studies_form.get("available_paradigms_families", []))
    add_items("paradigms", studies_form.get("available_paradigms", []), parent_key="parent")
    add_items("paradigm_sub_types", studies_form.get("available_paradigms_sub_types", []), parent_key="parent")
    add_items("finding_families", studies_form.get("available_finding_tags_families", []))
    add_items("finding_types", studies_form.get("available_finding_tags_types", []), parent_key="family")
    add_items("atlas_tags", studies_form.get("available_AAL_atlas_tags_types", []))
    add_items("measures", studies_form.get("available_measure_types", []))
    add_items("tasks", studies_form.get("available_tasks_types", []))
    add_items("stimuli_modalities", studies_form.get("available_stimulus_modality_type", []))
    add_items("stimuli_categories", studies_form.get("available_stimulus_category_type", []))
    add_items("stimuli_subcategories", studies_form.get("available_stimulus_sub_category_type", []), parent_key="parent")
    add_items("consciousness_measures", studies_form.get("available_consciousness_measure_type", []))
    add_items("consciousness_measure_phases", studies_form.get("available_consciousness_measure_phase_type", []))
    add_items("populations", studies_form.get("available_populations_types", []))
    add_items("theory_driven", studies_form.get("available_theory_driven_types", []))
    add_items("experiment_types", studies_form.get("available_experiment_types", []))
    add_items("analysis_types", studies_form.get("available_analysis_type_choices", []))
    add_items("directions", studies_form.get("available_direction_choices", []))
    add_items("journals", studies_form.get("existing_journals", []))
    add_items("authors", studies_form.get("available_authors", []))
    add_items("reporting", ["report", "no_report", "both"])
    add_items("consciousness_types", ["content", "state", "both"])
    add_items("interpretation_relations", ["pro", "challenges"])


def build_sqlite_from_raw(
    db_path: Path,
    csv_text: str,
    studies_form: dict[str, Any],
    graphs_config: dict[str, Any],
    excluded_studies: list[dict[str, Any]],
    snapshot_date: str,
    fetched_at_utc: str,
) -> dict[str, Any]:
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        cur = conn.cursor()

        _populate_vocabulary(cur, studies_form, graphs_config)
        paradigm_parent_map = _build_paradigm_parent_map(studies_form)

        rows = list(csv.DictReader(io.StringIO(csv_text)))
        seen_dois: set[str] = set()
        finding_tag_count = 0

        for row in rows:
            doi = row["DOI"].strip()
            exp_id = int(row["Experiment_id"].strip())
            authors = _split_multi(row.get("Authors"))
            countries = _split_multi(row.get("Countries_of_affiliation"))

            if doi not in seen_dois:
                seen_dois.add(doi)
                cur.execute(
                    """
                    INSERT INTO studies(doi, title, year, journal, is_author_submitter, authors_json, countries_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doi,
                        row.get("Title", "").strip(),
                        _parse_int(row.get("Year")),
                        row.get("Journal", "").strip() or None,
                        row.get("Is_the_author_the_submitter", "").strip() or None,
                        json.dumps(authors),
                        json.dumps(countries),
                    ),
                )
                for author in authors:
                    cur.execute(
                        "INSERT OR IGNORE INTO study_authors(doi, author) VALUES (?, ?)",
                        (doi, author),
                    )
                for country in countries:
                    cur.execute(
                        "INSERT OR IGNORE INTO study_countries(doi, country) VALUES (?, ?)",
                        (doi, country),
                    )

            cur.execute(
                """
                INSERT INTO experiments(
                    experiment_id, doi, type_of_experiment, theory_driven,
                    type_of_consciousness, is_reporting, ncc_results_summary,
                    paradigms_notes, sample_notes, tasks_notes, stimuli_notes,
                    consciousness_measures_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    doi,
                    row.get("Type_of_experiment", "").strip() or None,
                    row.get("Is_the_experiment_theory_driven", "").strip() or None,
                    row.get("Type_of_consciousness", "").strip() or None,
                    row.get("is_reporting", "").strip() or None,
                    row.get("NCC_results_summary", "").strip(),
                    row.get("Paradigms_notes", "").strip(),
                    row.get("Sample_notes", "").strip(),
                    row.get("Tasks_notes", "").strip(),
                    row.get("Stimuli_notes", "").strip(),
                    row.get("Consciousness_measures_notes", "").strip(),
                ),
            )

            for tech in _split_multi(row.get("Techniques")):
                cur.execute(
                    "INSERT OR IGNORE INTO experiment_techniques(experiment_id, technique) VALUES (?, ?)",
                    (exp_id, tech),
                )

            for paradigm in _split_multi(row.get("Experiment_paradigm")):
                family = paradigm_parent_map.get(paradigm, paradigm)
                cur.execute(
                    "INSERT OR IGNORE INTO experiment_paradigms(experiment_id, paradigm, paradigm_family) VALUES (?, ?, ?)",
                    (exp_id, paradigm, family),
                )

            for theory in _split_multi(row.get("Driven_by_theories")):
                cur.execute(
                    "INSERT OR IGNORE INTO experiment_driven_theories(experiment_id, theory_code) VALUES (?, ?)",
                    (exp_id, canonical_theory_code(theory)),
                )

            for interp_raw in _split_multi(row.get("Support_or_Challenges_interpretations")):
                for theory_code, relation, raw_label in _parse_interpretation(interp_raw):
                    cur.execute(
                        """
                        INSERT OR IGNORE INTO experiment_interpretations(
                            experiment_id, theory_code, relation, raw_label
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (exp_id, theory_code, relation, raw_label),
                    )

            for sample_raw in _split_multi(row.get("Samples")):
                stype, total_n, inc_n = _parse_sample(sample_raw)
                cur.execute(
                    "INSERT INTO experiment_samples(experiment_id, sample_type, total_n, included_n) VALUES (?, ?, ?, ?)",
                    (exp_id, stype, total_n, inc_n),
                )

            for task in _split_multi(row.get("Tasks")):
                cur.execute(
                    "INSERT OR IGNORE INTO experiment_tasks(experiment_id, task) VALUES (?, ?)",
                    (exp_id, task),
                )

            for stim_raw in _split_multi(row.get("Stimuli")):
                cat, subcat, mod = _parse_stimulus(stim_raw)
                cur.execute(
                    "INSERT INTO experiment_stimuli(experiment_id, category, subcategory, modality) VALUES (?, ?, ?, ?)",
                    (exp_id, cat, subcat, mod),
                )

            for cm_raw in _split_multi(row.get("Consciousness_measures")):
                mtype, phase = _parse_consciousness_measure(cm_raw)
                cur.execute(
                    "INSERT INTO experiment_consciousness_measures(experiment_id, measure_type, phase) VALUES (?, ?, ?)",
                    (exp_id, mtype, phase),
                )

            for meas_raw in _split_multi(row.get("Measures")):
                mtype, notes = _parse_measure(meas_raw)
                cur.execute(
                    "INSERT INTO experiment_measures(experiment_id, measure_type, notes) VALUES (?, ?, ?)",
                    (exp_id, mtype, notes),
                )

            for tag_raw in _split_multi(row.get("NCC_findings")):
                tag = _parse_finding_tag(tag_raw)
                finding_tag_count += 1
                cur.execute(
                    """
                    INSERT INTO finding_tags(
                        experiment_id, tag_type, family, is_ncc, technique, notes,
                        atlas_tags_raw, onset, offset, analysis_type, direction,
                        band_lower_bound, band_higher_bound
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        exp_id,
                        tag["tag_type"],
                        tag["family"],
                        tag["is_ncc"],
                        tag["technique"],
                        tag["notes"],
                        " | ".join(tag["atlas_tags"]) if tag["atlas_tags"] else None,
                        tag["onset"],
                        tag["offset"],
                        tag["analysis_type"],
                        tag["direction"],
                        tag["band_lower_bound"],
                        tag["band_higher_bound"],
                    ),
                )
                ft_id = cur.lastrowid
                for atag in tag["atlas_tags"]:
                    cur.execute(
                        """
                        INSERT OR IGNORE INTO finding_tag_atlas_tags(
                            finding_tag_id, experiment_id, atlas_tag, is_ncc
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (ft_id, exp_id, atag, tag["is_ncc"]),
                    )

        for ex in excluded_studies:
            doi = (ex.get("DOI") or "").strip()
            if not doi:
                continue
            cur.execute(
                """
                INSERT OR REPLACE INTO excluded_studies(
                    doi, title, year, journal, exclusion_reason,
                    research_area, sub_research_area, authors_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doi,
                    ex.get("title"),
                    _parse_int(str(ex.get("year"))) if ex.get("year") is not None else None,
                    ex.get("abbreviated_source_title") or ex.get("source_title"),
                    ex.get("exclusion_reason"),
                    ex.get("research_area"),
                    ex.get("sub_research_area"),
                    json.dumps(ex.get("authors") or []),
                ),
            )

        summary = {
            "snapshot_date": snapshot_date,
            "fetched_at_utc": fetched_at_utc,
            "experiment_count": len(rows),
            "paper_count": len(seen_dois),
            "finding_tag_count": finding_tag_count,
            "excluded_study_count": len(excluded_studies),
            "api_reported_approved_experiments": studies_form.get("approved_experiments_count"),
            "source_endpoints": ENDPOINTS,
        }
        for k, v in summary.items():
            cur.execute(
                "INSERT OR REPLACE INTO snapshot_meta(key, value) VALUES (?, ?)",
                (k, json.dumps(v) if not isinstance(v, str) else v),
            )

        conn.commit()
        return summary
    finally:
        conn.close()


def sync_snapshot(data_dir: Path | str = DEFAULT_DATA_DIR, snapshot_date: str | None = None) -> dict[str, Any]:
    """Fetch live public ConTraSt endpoints, archive raw files, and build normalized SQLite DB."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    snap_date = snapshot_date or now_utc.strftime("%Y-%m-%d")
    fetched_at_utc = now_utc.isoformat()

    base = Path(data_dir)
    snap_dir = base / "snapshots" / snap_date
    snap_dir.mkdir(parents=True, exist_ok=True)

    csv_text = _http_get_text(ENDPOINTS["experiments_csv"])
    studies_form = _http_get_json(ENDPOINTS["studies_form"])
    graphs_config = _http_get_json(ENDPOINTS["graphs_config"])
    excluded_studies = _fetch_paginated_results(ENDPOINTS["excluded_studies"])

    (snap_dir / "experiments.csv").write_text(csv_text, encoding="utf-8")
    (snap_dir / "studies_form.json").write_text(json.dumps(studies_form, indent=2), encoding="utf-8")
    (snap_dir / "graphs_config.json").write_text(json.dumps(graphs_config, indent=2), encoding="utf-8")
    (snap_dir / "excluded_studies.json").write_text(json.dumps(excluded_studies, indent=2), encoding="utf-8")

    db_path = snap_dir / "contrast.db"
    summary = build_sqlite_from_raw(
        db_path=db_path,
        csv_text=csv_text,
        studies_form=studies_form,
        graphs_config=graphs_config,
        excluded_studies=excluded_studies,
        snapshot_date=snap_date,
        fetched_at_utc=fetched_at_utc,
    )
    summary["snapshot_dir"] = str(snap_dir)
    summary["db_path"] = str(db_path)

    (snap_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (base / "latest.json").write_text(
        json.dumps(
            {
                "snapshot_date": snap_date,
                "fetched_at_utc": fetched_at_utc,
                "db_path": str(db_path),
                "snapshot_dir": str(snap_dir),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary
