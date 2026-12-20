<img src="assets/icon.svg" width="64" height="64" alt="">

# ConTraSt Research Assistant

Natural-language research assistant and deterministic query engine for the [ConTraSt consciousness database](https://contrastdb.tau.ac.il/) (Mudrik Lab).

## Current Status (Stage 1 — Phase 1 & Phase 2 Complete)

### Phase 1: Sync & Validated Query Engine
- **`contrast_assistant/sync.py`**: Syncs the public ConTraSt API endpoints (full approved experiment CSV export, `studies_form` controlled vocabulary, `graphs` config, and `excluded_studies`) into a dated local snapshot and normalized SQLite database (`data/snapshots/YYYY-MM-DD/contrast.db`).
- **`contrast_assistant/query.py`**: Vocabulary-validated, read-only query and aggregation functions covering all 12 ConTraSt website departments (`find_experiments`, `get_experiment_details`, `get_study_details`, `summarize_breakdown` with percentages & bar/pie support, `compare_groups`, `compare_theories_by_parameter`, `get_trends_over_time`, `get_timings`, `get_frequencies`, `list_vocabulary`, `list_excluded_studies`) with distinct paper/experiment counts, explicit `atlas_scope` boundaries, and filter-specific `both` reporting disclosure.
- **`tests/test_query_engine.py`**: Unit tests verifying counts and edge cases against verified ground truth.

### Phase 2: Model-Agnostic LLM Wrapper, Benchmark Suite & Local Demo Web UI
- **`contrast_assistant/llm.py`**: Zero-dependency clients for OpenAI-compatible APIs (OpenAI, OpenRouter), Anthropic, Gemini, native Ollama (`/api/chat` with configurable `num_ctx`, default `16384`), and an offline `MockLLMClient`.
- **`contrast_assistant/tools.py` & `contrast_assistant/prompts.py`**: Tool JSON schemas, safe `ToolDispatcher` with validation-error feedback and preview truncation guardrails, and grounded system prompt anchored to the active snapshot metadata.
- **`contrast_assistant/assistant.py` & `contrast_assistant/__main__.py`**: Stateful multi-turn `ResearchAssistant` loop with transcript saving, interactive `chat` CLI, and `web` demo server.
- **`contrast_assistant/web.py` & `contrast_assistant/charts.py`**: Dia-inspired **Contra** local demo web UI (`127.0.0.1:8765`, `--reload` supported) with deterministic ConTraSt graphs for all 12 departments (highlighted bars, donut/pie charts, 4-theory cross-tabs, multi-line annual/cumulative trend curves, ms timing & Hz frequency interval plots, cortical lobe breakdowns, and a Consciousness World Map), Hero Result cards, staggered roll-down Evidence drawers, and a built-in Eval Scorecard tab.
- **`eval/benchmark.py`, `eval/smoke_test.py` & `tests/test_assistant.py`**: 26-case, 4-metric evaluation benchmark (`tool_accuracy`, `count_accuracy`, `prose_faithfulness`, `scientific_judgment`), 8-case quick smoke test, and 19 offline unit tests.

### Supporting Assets
- **`video_explainer/`**: Manim scripts and prompt (`contrast_db_video_prompt.md`) for the ConTraSt database architecture explainer video.

## Quickstart

Requires Python 3.10+ (standard library only for `contrast_assistant`).

```bash
# 1. Sync a live snapshot from contrastdb.tau.ac.il
python3 -m contrast_assistant sync

# 2. Run the verification test suite
python3 -m unittest discover -s tests -v

# 3. Example CLI queries (no LLM required)
python3 -m contrast_assistant info
python3 -m contrast_assistant find --atlas-tag Insula --atlas-scope ncc_only
python3 -m contrast_assistant breakdown is_reporting
python3 -m contrast_assistant study 10.1371/journal.pbio.0030265

# 4. Run the 20-case, 4-metric benchmark (saves eval/results/latest.json for the web UI)
python3 eval/benchmark.py --mock --no-save
python3 eval/benchmark.py --provider ollama --model ministral-3:8b

# 5. Launch the local demo web UI (opens http://127.0.0.1:8765)
python3 -m contrast_assistant web --provider ollama --model ministral-3:8b --open

# Or use the terminal CLI chat:
python3 -m contrast_assistant chat --provider ollama --model ministral-3:8b --show-tools
# Cloud providers also supported (set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY):
python3 -m contrast_assistant web --provider openai --open
```
