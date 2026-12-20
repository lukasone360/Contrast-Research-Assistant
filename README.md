<img src="assets/icon.svg" width="64" height="64" alt="">

# ConTraSt Research Assistant

Natural-language research assistant and deterministic query engine for the [ConTraSt consciousness database](https://contrastdb.tau.ac.il/) (Mudrik Lab).

## Current Status (Stage 1 — Phase 1 & Phase 2 Complete)

### Phase 1: Sync & Validated Query Engine
- **`contrast_assistant/sync.py`**: Syncs the public ConTraSt API endpoints (full approved experiment CSV export, `studies_form` controlled vocabulary, `graphs` config, and `excluded_studies`) into a dated local snapshot and normalized SQLite database (`data/snapshots/YYYY-MM-DD/contrast.db`).
- **`contrast_assistant/query.py`**: Vocabulary-validated, read-only query and aggregation functions (`find_experiments`, `get_experiment_details`, `get_study_details`, `summarize_breakdown`, `compare_groups`, `list_vocabulary`, `list_excluded_studies`) with distinct paper/experiment counts, explicit `atlas_scope` boundaries, and no double-counting of `both` reporting designs.
- **`tests/test_query_engine.py`**: Unit tests verifying counts and edge cases against verified ground truth.

### Phase 2: Model-Agnostic LLM Wrapper & Smoke Test
- **`contrast_assistant/llm.py`**: Zero-dependency clients for OpenAI-compatible APIs (OpenAI, OpenRouter), Anthropic, Gemini, native Ollama (`/api/chat` with configurable `num_ctx`, default `16384`), and an offline `MockLLMClient`.
- **`contrast_assistant/tools.py` & `contrast_assistant/prompts.py`**: Tool JSON schemas, safe `ToolDispatcher` with validation-error feedback and preview truncation guardrails, and grounded system prompt anchored to the active snapshot metadata.
- **`contrast_assistant/assistant.py` & `contrast_assistant/__main__.py`**: Stateful multi-turn `ResearchAssistant` loop with transcript saving and interactive `chat` CLI (`python3 -m contrast_assistant chat`).
- **`eval/smoke_test.py` & `tests/test_assistant.py`**: 8-case end-to-end smoke test suite (runs offline with `--mock` or live against any supported local/cloud provider) plus offline unit tests.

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

# 4. Run the 8-case assistant smoke test (offline mock or live model)
python3 eval/smoke_test.py --mock
python3 eval/smoke_test.py --provider ollama --model ministral-3:8b --show-answers

# 5. Start an interactive research assistant session
python3 -m contrast_assistant chat --provider ollama --model ministral-3:8b --show-tools
# Or with a cloud provider (set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY):
python3 -m contrast_assistant chat --provider openai --show-tools
```
