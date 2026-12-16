<img src="assets/icon.svg" width="64" height="64" alt="">

# ConTraSt Research Assistant

Natural-language research assistant and deterministic query engine for the [ConTraSt consciousness database](https://contrastdb.tau.ac.il/) (Mudrik Lab).

## Current Status (Stage 1 — Phase 1 Complete)

- **`contrast_assistant/sync.py`**: Syncs the public ConTraSt API endpoints (full approved experiment CSV export, `studies_form` controlled vocabulary, `graphs` config, and `excluded_studies`) into a dated local snapshot and normalized SQLite database (`data/snapshots/YYYY-MM-DD/contrast.db`).
- **`contrast_assistant/query.py`**: Vocabulary-validated, read-only query and aggregation functions (`find_experiments`, `get_experiment_details`, `get_study_details`, `summarize_breakdown`, `compare_groups`, `list_vocabulary`, `list_excluded_studies`) with distinct paper/experiment counts, explicit `atlas_scope` boundaries, and no double-counting of `both` reporting designs.
- **`tests/test_query_engine.py`**: Unit tests verifying all counts against verified ground truth.
- **`video_explainer/`**: Manim scripts and prompt (`contrast_db_video_prompt.md`) for the ConTraSt database architecture explainer video.

## Quickstart

Requires Python 3.10+ (standard library only for `contrast_assistant`).

```bash
# 1. Sync a live snapshot from contrastdb.tau.ac.il
python3 -m contrast_assistant sync

# 2. Run the verification test suite
python3 -m unittest discover -s tests -v

# 3. Example CLI queries
python3 -m contrast_assistant info
python3 -m contrast_assistant find --atlas-tag Insula --atlas-scope ncc_only
python3 -m contrast_assistant breakdown is_reporting
python3 -m contrast_assistant study 10.1371/journal.pbio.0030265
```
