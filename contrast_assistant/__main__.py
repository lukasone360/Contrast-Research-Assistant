"""CLI for syncing ConTraSt snapshots and running deterministic queries."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .assistant import ResearchAssistant
from .llm import create_client
from .query import ContrastDB, ValidationError
from .sync import sync_snapshot
from .web import run_web_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="contrast_assistant", description="ConTraSt snapshot sync & query CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="Fetch live public ConTraSt API endpoints and rebuild SQLite DB")
    p_sync.add_argument("--date", default=None, help="Override snapshot date folder (YYYY-MM-DD)")

    sub.add_parser("info", help="Show latest snapshot metadata")

    p_find = sub.add_parser("find", help="Search experiments")
    p_find.add_argument("--reporting", dest="is_reporting")
    p_find.add_argument("--include-both", action="store_true", dest="include_both_in_reporting")
    p_find.add_argument("--consciousness", dest="type_of_consciousness")
    p_find.add_argument("--theory-driven", dest="theory_driven")
    p_find.add_argument("--theory", dest="theory_interpretation")
    p_find.add_argument("--relation", dest="interpretation_relation")
    p_find.add_argument("--technique")
    p_find.add_argument("--paradigm")
    p_find.add_argument("--paradigm-family", dest="paradigm_family")
    p_find.add_argument("--atlas-tag", dest="atlas_tag")
    p_find.add_argument("--atlas-scope", default="ncc_only", dest="atlas_scope")
    p_find.add_argument("--text", dest="text_query")
    p_find.add_argument("--year-min", type=int, dest="year_min")
    p_find.add_argument("--year-max", type=int, dest="year_max")
    p_find.add_argument("--limit", type=int, default=10)

    p_break = sub.add_parser("breakdown", help="Group experiments by an axis")
    p_break.add_argument("group_by")
    p_break.add_argument("--reporting", dest="is_reporting")
    p_break.add_argument("--technique")
    p_break.add_argument("--atlas-tag", dest="atlas_tag")
    p_break.add_argument("--atlas-scope", default="ncc_only", dest="atlas_scope")

    p_exp = sub.add_parser("experiment", help="Get full details for one experiment ID")
    p_exp.add_argument("experiment_id", type=int)

    p_study = sub.add_parser("study", help="Get study details and all its experiments by DOI")
    p_study.add_argument("doi")

    p_vocab = sub.add_parser("vocab", help="List controlled vocabulary values")
    p_vocab.add_argument("category")
    p_vocab.add_argument("--search", default=None)

    p_chat = sub.add_parser("chat", help="Start an interactive LLM research assistant session")
    p_chat.add_argument("--provider", default="ollama", help="ollama | openai | anthropic | gemini | openrouter")
    p_chat.add_argument("--model", default=None, help="Override default model for the provider")
    p_chat.add_argument("--base-url", default=None, dest="base_url", help="Override API base URL")
    p_chat.add_argument("--show-tools", action="store_true", dest="show_tools", help="Print tool calls and counts")
    p_chat.add_argument("--save-transcript", default=None, dest="save_transcript", help="Save JSON transcript on exit")

    p_web = sub.add_parser("web", help="Start the local demo web UI in your browser")
    p_web.add_argument("--provider", default="ollama", help="ollama | openai | anthropic | gemini | openrouter")
    p_web.add_argument("--model", default=None, help="Override default model for the provider")
    p_web.add_argument("--base-url", default=None, dest="base_url", help="Override API base URL")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)
    p_web.add_argument("--open", action="store_true", dest="open_browser", help="Open browser automatically")
    p_web.add_argument("--reload", action="store_true", help="Auto-restart server when contrast_assistant/*.py changes")

    args = parser.parse_args(argv)

    if args.cmd == "sync":
        result = sync_snapshot(snapshot_date=args.date)
        print(json.dumps(result, indent=2))
        return 0

    try:
        with ContrastDB() as db:
            if args.cmd == "info":
                out = db.get_snapshot_info()
            elif args.cmd == "find":
                kwargs = {
                    k: v
                    for k, v in vars(args).items()
                    if k not in ("cmd",) and v is not None
                }
                out = db.find_experiments(**kwargs)
            elif args.cmd == "breakdown":
                kwargs = {
                    k: v
                    for k, v in vars(args).items()
                    if k not in ("cmd", "group_by") and v is not None
                }
                out = db.summarize_breakdown(args.group_by, **kwargs)
            elif args.cmd == "experiment":
                out = db.get_experiment_details(args.experiment_id)
            elif args.cmd == "study":
                out = db.get_study_details(args.doi)
            elif args.cmd == "vocab":
                out = db.list_vocabulary(args.category, search=args.search)
            elif args.cmd == "chat":
                try:
                    llm = create_client(args.provider, model=args.model, base_url=args.base_url)
                except ValueError as exc:
                    print(f"Configuration error: {exc}", file=sys.stderr)
                    return 2
                assistant = ResearchAssistant(db, llm)
                print(
                    f"ConTraSt Research Assistant ({args.provider}:{llm.model}, snapshot {db.snapshot_date}). "
                    "Type 'quit' or 'exit' to stop, '/reset' to clear history."
                )
                while True:
                    try:
                        q = input("\nYou> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print()
                        break
                    if not q:
                        continue
                    if q.lower() in ("quit", "exit"):
                        break
                    if q.lower() == "/reset":
                        assistant.reset()
                        print("Conversation reset.")
                        continue
                    print("  (thinking...)", flush=True)

                    def _print_trace(t):
                        if args.show_tools:
                            status = "ERROR" if t.is_error else "OK"
                            print(f"  [tool:{t.name} {status}] args={json.dumps(t.arguments)}", flush=True)

                    turn = assistant.ask(q, on_tool_call=_print_trace)
                    print(f"\nAssistant> {turn.answer}", flush=True)
                if args.save_transcript:
                    assistant.save_transcript(args.save_transcript)
                    print(f"Saved transcript to {args.save_transcript}")
                return 0
            elif args.cmd == "web":
                if args.reload and not os.environ.get("CONTRA_RELOAD_CHILD"):
                    pkg_dir = Path(__file__).resolve().parent
                    child_argv = [sys.executable, "-m", "contrast_assistant"] + [
                        a for a in (argv if argv is not None else sys.argv[1:]) if a != "--reload"
                    ]
                    env = {**os.environ, "CONTRA_RELOAD_CHILD": "1"}

                    def _snapshot_mtimes() -> dict[str, float]:
                        return {str(p): p.stat().st_mtime for p in pkg_dir.glob("*.py")}

                    last_mtimes = _snapshot_mtimes()
                    print("Auto-reload enabled (watching contrast_assistant/*.py)...", flush=True)
                    proc = subprocess.Popen(child_argv, env=env)
                    try:
                        while True:
                            time.sleep(0.75)
                            cur = _snapshot_mtimes()
                            if cur != last_mtimes:
                                print("\nCode changed — reloading Contra web server...", flush=True)
                                last_mtimes = cur
                                proc.terminate()
                                try:
                                    proc.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    proc.kill()
                                # Don't re-open a new browser tab on reload
                                reload_argv = [a for a in child_argv if a != "--open"]
                                proc = subprocess.Popen(reload_argv, env=env)
                            elif proc.poll() is not None:
                                return proc.returncode
                    except KeyboardInterrupt:
                        proc.terminate()
                        proc.wait(timeout=5)
                        return 0
                try:
                    llm = create_client(args.provider, model=args.model, base_url=args.base_url)
                except ValueError as exc:
                    print(f"Configuration error: {exc}", file=sys.stderr)
                    return 2
                run_web_server(
                    db,
                    llm,
                    provider=args.provider,
                    host=args.host,
                    port=args.port,
                    open_browser=args.open_browser,
                )
                return 0
            else:
                parser.error(f"Unknown command {args.cmd}")
            print(json.dumps(out, indent=2))
            return 0
    except ValidationError as exc:
        print(json.dumps({"error": "validation_error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
