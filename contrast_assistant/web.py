"""Contra — Dia-inspired, zero-dependency local demo web UI for the ConTraSt Research Assistant.

Start via:
    python3 -m contrast_assistant web --provider ollama --model ministral-3:8b --open
"""

from __future__ import annotations

import json
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .assistant import ResearchAssistant, ToolTrace
from .charts import build_visual_payload
from .llm import LLMClient
from .query import ContrastDB

ROOT_DIR = Path(__file__).resolve().parent.parent
ICON_PATH = ROOT_DIR / "assets" / "icon.svg"
CONTRA_MARK_PATH = ROOT_DIR / "assets" / "contra_mark.png"
CONTRAST_LOGO_PATH = ROOT_DIR / "assets" / "contrast_logo.png"
DEFAULT_EVAL_REPORT = ROOT_DIR / "eval" / "results" / "latest.json"

_TOOL_STATUS_COPY: dict[str, str] = {
    "find_experiments": "Going over matching experiments…",
    "summarize_breakdown": "Summarizing parameter distributions…",
    "compare_groups": "Weighing evidence across theories…",
    "compare_theories_by_parameter": "Comparing parameters across all four theories…",
    "get_trends_over_time": "Tracing publication trends across years…",
    "get_timings": "Measuring neural timing windows in milliseconds…",
    "get_frequencies": "Analyzing neural frequency bands in Hz…",
    "get_study_details": "Inspecting the paper's experiments…",
    "get_experiment_details": "Reading experiment coding details…",
    "list_vocabulary": "Checking ConTraSt's controlled vocabulary…",
    "list_excluded_studies": "Reviewing excluded studies…",
}


def _summarize_trace(trace: ToolTrace) -> str:
    res = trace.result
    if trace.is_error:
        return f"Retry needed ({res.get('error', 'error')})"
    if "theories" in res and "parameter" in res:
        return f"4 theories × {len(res.get('categories', []))} {res['parameter']} categories"
    if "series" in res and "years" in res:
        yr = res.get("year_range") or []
        span = f"{yr[0]}–{yr[1]}" if len(yr) == 2 else ""
        return f"{len(res['series'])} trend series ({span})"
    if "groups" in res and "unit" in res:
        return f"{len(res['groups'])} groups ({res.get('total_experiment_count', 0)} exp, {res['unit']})"
    if "experiment_count" in res and "paper_count" in res:
        return f"{res['experiment_count']} experiments · {res['paper_count']} papers"
    if "total_experiment_count" in res and "buckets" in res:
        return f"{len(res['buckets'])} groups ({res['total_experiment_count']} exp / {res['total_paper_count']} papers)"
    if "comparison" in res:
        return f"{len(res['comparison'])} theories compared"
    if "doi" in res and "experiment_count" in res:
        return f"DOI {res['doi']} ({res['experiment_count']} experiments)"
    if "experiment_id" in res:
        return f"Experiment #{res['experiment_id']}"
    if "returned" in res and "category" in res:
        return f"{res['returned']} terms in {res['category']}"
    if "excluded_studies" in res:
        return f"{res.get('count', len(res['excluded_studies']))} excluded studies"
    return "Done"


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Contra — ConTraSt Research Assistant</title>
<link rel="icon" type="image/png" href="/assets/contra_mark.png" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap" rel="stylesheet" />
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
  :root {
    --font: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --ink: #0f1117;
    --ink-2: #3b404d;
    --muted: #6c7280;
    --muted-2: #989fab;
    --surface: rgba(255, 255, 255, 0.9);
    --surface-solid: #ffffff;
    --surface-soft: rgba(248, 249, 252, 0.85);
    --border-a: rgba(15, 17, 23, 0.08);
    --border-a-strong: rgba(15, 17, 23, 0.14);
    --shadow-sm: 0 1px 2px rgba(15, 17, 23, 0.05), inset 0 1px 0 rgba(255, 255, 255, 0.85);
    --shadow-md: 0 1px 2px rgba(15, 17, 23, 0.04), 0 8px 24px -6px rgba(15, 17, 23, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.9);
    --shadow-lg: 0 1px 2px rgba(15, 17, 23, 0.05), 0 12px 32px -8px rgba(15, 17, 23, 0.10), 0 28px 64px -20px rgba(15, 17, 23, 0.09), inset 0 1px 0 rgba(255, 255, 255, 0.95);
    --spring: cubic-bezier(0.34, 1.56, 0.64, 1);
    --ease-out: cubic-bezier(0.22, 1, 0.36, 1);
  }

  *, *::before, *::after {
    box-sizing: border-box;
    font-family: var(--font);
  }

  html, body {
    margin: 0;
    padding: 0;
    height: 100%;
    color: var(--ink);
    background: #ffffff;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }

  /* Dia-inspired luminous white canvas with dreamy pastel perimeter aurora */
  .aurora-bg {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background:
      radial-gradient(60% 42% at 6% 4%, rgba(196, 188, 248, 0.44) 0%, rgba(210, 224, 255, 0.22) 38%, transparent 72%),
      radial-gradient(56% 40% at 94% 5%, rgba(196, 206, 255, 0.42) 0%, rgba(226, 204, 252, 0.20) 40%, transparent 72%),
      radial-gradient(62% 38% at 14% 100%, rgba(255, 166, 182, 0.50) 0%, rgba(255, 212, 186, 0.28) 44%, transparent 74%),
      radial-gradient(64% 38% at 88% 100%, rgba(255, 158, 178, 0.46) 0%, rgba(255, 208, 178, 0.26) 44%, transparent 74%),
      radial-gradient(70% 34% at 50% 96%, rgba(255, 234, 210, 0.42) 0%, transparent 70%),
      #ffffff;
    transition: opacity 0.6s var(--ease-out);
  }
  body.has-messages .aurora-bg {
    opacity: 0.58;
  }

  .app-shell {
    position: relative;
    z-index: 1;
    height: 100vh;
    display: flex;
    flex-direction: column;
  }

  /* Minimal floating top bar */
  header.topbar {
    height: 60px;
    padding: 0 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-shrink: 0;
  }
  .brand-mini {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    text-decoration: none;
    color: var(--ink);
    cursor: pointer;
    opacity: 0;
    transform: translateY(-4px);
    transition: opacity 0.35s var(--ease-out), transform 0.35s var(--ease-out);
  }
  body.has-messages .brand-mini,
  body.view-eval .brand-mini {
    opacity: 1;
    transform: translateY(0);
  }
  .brand-mini span {
    font-size: 16px;
    font-weight: 600;
    letter-spacing: -0.025em;
  }

  .top-center {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  /* Segmented control with squash-and-stretch sliding knob */
  .seg-control {
    position: relative;
    display: inline-flex;
    align-items: center;
    padding: 3px;
    border-radius: 999px;
    background: rgba(15, 17, 23, 0.045);
    border: 1px solid var(--border-a);
    box-shadow: inset 0 1px 2px rgba(15, 17, 23, 0.05);
    backdrop-filter: blur(12px);
  }
  .seg-knob {
    position: absolute;
    top: 3px;
    left: 3px;
    height: calc(100% - 6px);
    width: 72px;
    border-radius: 999px;
    background: #ffffff;
    border: 1px solid rgba(15, 17, 23, 0.07);
    box-shadow: 0 1px 3px rgba(15, 17, 23, 0.09), 0 4px 10px -2px rgba(15, 17, 23, 0.07), inset 0 1px 0 #fff;
    transition: transform 0.38s var(--spring), width 0.38s var(--spring);
    transform-origin: center;
    pointer-events: none;
  }
  .seg-knob.squashing {
    animation: knobStretch 0.34s var(--ease-out);
  }
  @keyframes knobStretch {
    0%   { scale: 1 1; }
    35%  { scale: 1.22 0.84; }
    72%  { scale: 0.96 1.04; }
    100% { scale: 1 1; }
  }
  .seg-btn {
    position: relative;
    z-index: 1;
    border: none;
    background: transparent;
    padding: 5px 15px;
    font-size: 13px;
    font-weight: 500;
    color: var(--muted);
    cursor: pointer;
    border-radius: 999px;
    transition: color 0.2s ease, transform 0.16s var(--spring);
  }
  .seg-btn.active { color: var(--ink); font-weight: 600; }
  .seg-btn:active { transform: scaleX(1.06) scaleY(0.92); }

  .top-actions {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .quiet-pill {
    font-size: 12px;
    color: var(--muted);
    padding: 5px 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid var(--border-a);
    box-shadow: var(--shadow-sm);
    backdrop-filter: blur(10px);
    white-space: nowrap;
  }

  /* Tactile buttons */
  .tactile-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    padding: 6px 13px;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ink-2);
    background: rgba(255, 255, 255, 0.86);
    border: 1px solid var(--border-a);
    border-radius: 999px;
    box-shadow: var(--shadow-sm);
    cursor: pointer;
    backdrop-filter: blur(10px);
    transition: transform 0.22s var(--spring), box-shadow 0.2s ease, border-color 0.2s ease, background 0.2s ease;
  }
  .tactile-btn:hover {
    background: #ffffff;
    border-color: var(--border-a-strong);
    box-shadow: var(--shadow-md);
    transform: translateY(-1px);
  }
  .tactile-btn:active {
    transform: translateY(1px) scaleX(1.04) scaleY(0.92);
    box-shadow: 0 1px 1px rgba(15, 17, 23, 0.06);
  }

  /* Main stage */
  main.stage {
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
    position: relative;
  }
  .hidden { display: none !important; }

  /* Chat view: centered landing -> smooth drop down on first message */
  #chat-view {
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    width: 100%;
    position: relative;
  }

  .chat-scroll {
    width: 100%;
    max-width: 820px;
    flex: 0 0 0px;
    opacity: 0;
    overflow-y: auto;
    padding: 0 20px;
    display: flex;
    flex-direction: column;
    gap: 20px;
    transition: flex-grow 0.55s var(--ease-out), opacity 0.4s ease, padding 0.45s var(--ease-out);
  }
  body.has-messages .chat-scroll {
    flex: 1 1 auto;
    opacity: 1;
    padding: 12px 20px 24px;
  }

  /* Landing hero (centered before first message) */
  .landing-spacer-top {
    flex: 1 1 auto;
    transition: flex-grow 0.55s var(--ease-out);
  }
  .landing-spacer-bottom {
    flex: 1.25 1 auto;
    transition: flex-grow 0.55s var(--ease-out);
  }
  body.has-messages .landing-spacer-top,
  body.has-messages .landing-spacer-bottom {
    flex: 0 0 0px;
  }

  .landing-hero {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    margin-bottom: 28px;
    max-width: 680px;
    padding: 0 20px;
    transition: opacity 0.35s var(--ease-out), transform 0.45s var(--ease-out), max-height 0.45s var(--ease-out), margin 0.45s var(--ease-out);
    max-height: 240px;
    overflow: hidden;
  }
  body.has-messages .landing-hero {
    opacity: 0;
    transform: translateY(-18px) scale(0.97);
    max-height: 0;
    margin-bottom: 0;
    pointer-events: none;
  }

  .contra-wordmark {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    margin-bottom: 16px;
  }
  .contra-wordmark span {
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: var(--ink);
  }
  .landing-hero h1 {
    margin: 0 0 10px;
    font-size: clamp(32px, 5vw, 48px);
    font-weight: 500;
    letter-spacing: -0.035em;
    line-height: 1.1;
    color: var(--ink);
  }
  .landing-hero p {
    margin: 0;
    font-size: 15px;
    color: var(--muted);
    font-weight: 400;
  }

  /* Floating Dia-style composer */
  .composer-wrap {
    width: 100%;
    max-width: 720px;
    padding: 0 20px;
    transition: max-width 0.5s var(--ease-out), padding 0.45s var(--ease-out);
    flex-shrink: 0;
  }
  body.has-messages .composer-wrap {
    max-width: 820px;
    padding: 8px 20px 18px;
  }

  .composer-card {
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid var(--border-a);
    border-radius: 22px;
    padding: 14px 14px 12px 18px;
    box-shadow: var(--shadow-lg);
    backdrop-filter: blur(18px);
    transition: border-color 0.2s ease, box-shadow 0.25s ease, transform 0.25s var(--spring);
  }
  .composer-card:focus-within {
    border-color: rgba(15, 17, 23, 0.16);
    box-shadow: 0 2px 4px rgba(15, 17, 23, 0.05), 0 16px 38px -8px rgba(15, 17, 23, 0.12), 0 32px 68px -20px rgba(15, 17, 23, 0.10), inset 0 1px 0 #fff;
  }
  .composer-top {
    display: flex;
    align-items: flex-start;
    gap: 10px;
  }
  .composer-icon {
    margin-top: 3px;
    color: var(--muted-2);
    flex-shrink: 0;
  }
  .composer-top textarea {
    flex: 1;
    border: none;
    outline: none;
    resize: none;
    background: transparent;
    font-size: 15.5px;
    line-height: 1.48;
    color: var(--ink);
    min-height: 26px;
    max-height: 150px;
    padding: 0;
  }
  .composer-top textarea::placeholder { color: var(--muted-2); }

  .composer-bottom {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 10px;
    padding-top: 6px;
  }
  .composer-hint {
    font-size: 12px;
    color: var(--muted-2);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .send-knob {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    border: none;
    background: var(--ink);
    color: #ffffff;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    box-shadow: 0 2px 6px rgba(15, 17, 23, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.22);
    transition: transform 0.24s var(--spring), background 0.18s ease, box-shadow 0.2s ease, opacity 0.2s ease;
  }
  .send-knob:hover:not(:disabled) {
    transform: scale(1.06);
    background: #1f2430;
    box-shadow: 0 4px 12px rgba(15, 17, 23, 0.26);
  }
  .send-knob:active:not(:disabled) {
    transform: scaleX(1.16) scaleY(0.84);
  }
  .send-knob:disabled {
    opacity: 0.35;
    cursor: not-allowed;
  }

  /* Starter suggestions below centered composer */
  .starter-strip {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    margin-top: 16px;
    transition: opacity 0.3s ease, max-height 0.4s var(--ease-out), margin 0.4s var(--ease-out);
    max-height: 120px;
    overflow: hidden;
  }
  body.has-messages .starter-strip {
    opacity: 0;
    max-height: 0;
    margin-top: 0;
    pointer-events: none;
  }
  .starter-chip {
    background: rgba(255, 255, 255, 0.8);
    border: 1px solid var(--border-a);
    border-radius: 999px;
    padding: 7px 14px;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ink-2);
    cursor: pointer;
    box-shadow: var(--shadow-sm);
    backdrop-filter: blur(10px);
    transition: transform 0.24s var(--spring), background 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .starter-chip:hover {
    background: #ffffff;
    border-color: var(--border-a-strong);
    box-shadow: var(--shadow-md);
    transform: translateY(-1.5px);
  }
  .starter-chip:active {
    transform: translateY(1px) scaleX(1.05) scaleY(0.91);
  }

  /* Messages */
  .msg {
    display: flex;
    flex-direction: column;
    gap: 10px;
    animation: msgEnter 0.36s var(--ease-out) both;
  }
  @keyframes msgEnter {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  .msg.user { align-items: flex-end; }
  .msg.assistant { align-items: stretch; }

  .user-bubble {
    background: var(--ink);
    color: #ffffff;
    padding: 11px 16px;
    border-radius: 18px 18px 5px 18px;
    font-size: 14.5px;
    line-height: 1.5;
    max-width: 78%;
    box-shadow: 0 2px 8px rgba(15, 17, 23, 0.14), inset 0 1px 0 rgba(255, 255, 255, 0.14);
  }

  /* Claude-style thinking pill with spinning brain */
  .thinking-pill {
    align-self: flex-start;
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 10px 16px;
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid var(--border-a);
    border-radius: 999px;
    box-shadow: var(--shadow-md);
    backdrop-filter: blur(14px);
    animation: msgEnter 0.28s var(--ease-out) both;
  }
  .brain-spinner {
    width: 20px;
    height: 20px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--ink);
    animation: brainOrbit 2.4s cubic-bezier(0.45, 0.05, 0.55, 0.95) infinite;
  }
  @keyframes brainOrbit {
    0%   { transform: rotate(0deg) scale(1); }
    25%  { transform: rotate(90deg) scale(1.08, 0.94); }
    50%  { transform: rotate(180deg) scale(0.95, 1.07); }
    75%  { transform: rotate(270deg) scale(1.06, 0.95); }
    100% { transform: rotate(360deg) scale(1); }
  }
  .thinking-label {
    font-size: 13.5px;
    font-weight: 500;
    color: var(--ink-2);
    background: linear-gradient(90deg, var(--ink) 0%, var(--muted-2) 50%, var(--ink) 100%);
    background-size: 200% 100%;
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmerText 2.2s linear infinite;
  }
  @keyframes shimmerText {
    0%   { background-position: 100% 0; }
    100% { background-position: -100% 0; }
  }

  /* Assistant response container */
  .assistant-stack {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  /* 1. HERO RESULT CARD — pops right to the user's face */
  .hero-card {
    background: rgba(255, 255, 255, 0.95);
    border: 1px solid var(--border-a);
    border-radius: 20px;
    padding: 20px 22px;
    box-shadow: var(--shadow-md);
    backdrop-filter: blur(14px);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .hero-lead {
    font-size: 22px;
    font-weight: 600;
    line-height: 1.38;
    letter-spacing: -0.025em;
    color: var(--ink);
  }
  .hero-num {
    font-size: 27px;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--ink);
  }
  .hero-sep { color: var(--muted); font-weight: 400; font-size: 18px; margin: 0 3px; }
  .hero-tags {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
    margin-top: 2px;
  }
  .sem-tag {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    border: 1px solid transparent;
  }
  .sem-tag .sem-k { font-weight: 400; opacity: 0.72; }
  .sem-tag.rose    { background: rgba(244, 63, 94, 0.09);  color: #be123c; border-color: rgba(244, 63, 94, 0.18); }
  .sem-tag.amber   { background: rgba(245, 158, 11, 0.11); color: #b45309; border-color: rgba(245, 158, 11, 0.22); }
  .sem-tag.indigo  { background: rgba(99, 102, 241, 0.10); color: #4338ca; border-color: rgba(99, 102, 241, 0.20); }
  .sem-tag.emerald { background: rgba(16, 185, 129, 0.10); color: #047857; border-color: rgba(16, 185, 129, 0.20); }
  .sem-tag.sky     { background: rgba(14, 165, 233, 0.10); color: #0369a1; border-color: rgba(14, 165, 233, 0.20); }
  .sem-tag.violet  { background: rgba(139, 92, 246, 0.10); color: #6d28d9; border-color: rgba(139, 92, 246, 0.20); }
  .sem-tag.slate   { background: rgba(15, 23, 42, 0.06);   color: #334155; border-color: rgba(15, 23, 42, 0.11); }

  .hero-both-note {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    color: #92400e;
    background: rgba(254, 243, 199, 0.65);
    border: 1px solid rgba(217, 119, 6, 0.18);
    border-radius: 10px;
    padding: 7px 12px;
    line-height: 1.4;
  }
  .hero-stats-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 2px;
  }
  .mini-stat {
    background: rgba(15, 17, 23, 0.035);
    border: 1px solid var(--border-a);
    border-radius: 10px;
    padding: 6px 11px;
    font-size: 12.5px;
  }
  .mini-stat strong { color: var(--ink); font-weight: 600; margin-right: 5px; }
  .mini-stat span { color: var(--muted); }

  /* 2. CONTRAST VISUAL CHART CARD */
  .chart-card {
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid var(--border-a);
    border-radius: 18px;
    padding: 16px 20px 14px;
    box-shadow: var(--shadow-md);
    backdrop-filter: blur(14px);
  }
  .chart-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }
  .chart-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--ink);
    letter-spacing: -0.01em;
  }
  .chart-sub {
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }

  /* Tactile squash-and-stretch toggle switch knob on chart */
  .switch-wrap {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }
  .switch-track {
    position: relative;
    width: 38px;
    height: 22px;
    border-radius: 999px;
    background: rgba(15, 17, 23, 0.12);
    border: 1px solid rgba(15, 17, 23, 0.08);
    box-shadow: inset 0 1px 2px rgba(15, 17, 23, 0.12);
    transition: background 0.25s ease;
  }
  .switch-track.on { background: var(--ink); }
  .switch-knob {
    position: absolute;
    top: 2px;
    left: 2px;
    width: 16px;
    height: 16px;
    border-radius: 999px;
    background: #ffffff;
    box-shadow: 0 1px 3px rgba(15, 17, 23, 0.25);
    transition: transform 0.34s var(--spring), width 0.2s var(--ease-out);
  }
  .switch-wrap:active .switch-knob {
    width: 21px;
    transform: scaleY(0.86);
  }
  .switch-track.on .switch-knob {
    transform: translateX(16px);
  }
  .switch-wrap:active .switch-track.on .switch-knob {
    transform: translateX(11px) scaleY(0.86);
  }

  .chart-svg-wrap {
    width: 100%;
    overflow-x: auto;
  }
  .plotly-box {
    width: 100%;
    min-height: 320px;
  }
  .plotly-pie-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px;
    width: 100%;
  }
  .plotly-mini-pie {
    min-height: 240px;
    background: rgba(248, 249, 252, 0.55);
    border: 1px solid var(--border-a);
    border-radius: 12px;
  }
  .chart-svg {
    width: 100%;
    display: block;
    overflow: visible;
  }
  .bar-rect {
    transition: width 0.45s var(--ease-out), opacity 0.2s ease;
    cursor: default;
  }
  .bar-row:hover .bar-rect { opacity: 0.86; }
  .study-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px;
  }
  .study-exp-card {
    background: rgba(248, 249, 252, 0.9);
    border: 1px solid var(--border-a);
    border-radius: 12px;
    padding: 11px 13px;
    box-shadow: var(--shadow-sm);
  }

  /* 3. CONCISE PROSE CARD */
  .prose-card {
    background: rgba(255, 255, 255, 0.86);
    border: 1px solid var(--border-a);
    border-radius: 16px;
    padding: 14px 18px;
    font-size: 14.5px;
    line-height: 1.62;
    color: var(--ink-2);
    box-shadow: var(--shadow-sm);
  }
  .prose-card h1, .prose-card h2, .prose-card h3 {
    margin: 10px 0 5px;
    font-size: 14.5px;
    font-weight: 600;
    color: var(--ink);
  }
  .prose-card h1:first-child, .prose-card h2:first-child, .prose-card h3:first-child { margin-top: 0; }
  .prose-card p { margin: 6px 0; }
  .prose-card p:first-child { margin-top: 0; }
  .prose-card p:last-child { margin-bottom: 0; }
  .prose-card ul { margin: 6px 0; padding-left: 20px; }
  .prose-card li { margin: 3px 0; }
  .prose-card strong { color: var(--ink); font-weight: 600; }
  .prose-card code {
    background: rgba(15, 17, 23, 0.055);
    padding: 1px 6px;
    border-radius: 5px;
    font-size: 13px;
    color: var(--ink);
  }
  .prose-card a { color: #3730a3; text-decoration: underline; text-underline-offset: 2px; }
  .prose-card table {
    border-collapse: collapse;
    width: 100%;
    margin: 10px 0;
    font-size: 13px;
  }
  .prose-card th, .prose-card td {
    border: 1px solid var(--border-a);
    padding: 6px 9px;
    text-align: left;
  }
  .prose-card th { background: rgba(15, 17, 23, 0.035); font-weight: 600; color: var(--ink); }

  /* 4. STAGGERED ROLL-DOWN EVIDENCE & TOOL CALLS LIST */
  .evidence-acc {
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid var(--border-a);
    border-radius: 14px;
    box-shadow: var(--shadow-sm);
    overflow: hidden;
  }
  .evidence-trigger {
    width: 100%;
    border: none;
    background: transparent;
    padding: 10px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    transition: background 0.18s ease, color 0.18s ease, transform 0.18s var(--spring);
  }
  .evidence-trigger:hover { background: rgba(15, 17, 23, 0.03); color: var(--ink); }
  .evidence-trigger:active { transform: scaleY(0.96); }
  .evidence-chev {
    transition: transform 0.34s var(--spring);
    display: inline-flex;
  }
  .evidence-acc.open .evidence-chev { transform: rotate(180deg); }

  .evidence-panel {
    display: grid;
    grid-template-rows: 0fr;
    opacity: 0;
    transition: grid-template-rows 0.42s var(--ease-out), opacity 0.32s ease;
  }
  .evidence-acc.open .evidence-panel {
    grid-template-rows: 1fr;
    opacity: 1;
  }
  .evidence-panel-inner {
    overflow: hidden;
  }
  .evidence-list {
    padding: 4px 12px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    border-top: 1px solid var(--border-a);
  }
  .evidence-row {
    background: #ffffff;
    border: 1px solid var(--border-a);
    border-radius: 11px;
    padding: 10px 12px;
    box-shadow: var(--shadow-sm);
    opacity: 0;
    transform: translateY(-8px);
  }
  .evidence-acc.open .evidence-row {
    animation: rowDrop 0.38s var(--spring) forwards;
    animation-delay: calc(var(--i, 0) * 60ms);
  }
  @keyframes rowDrop {
    from { opacity: 0; transform: translateY(-8px) scale(0.985); }
    to   { opacity: 1; transform: translateY(0) scale(1); }
  }
  .ev-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 6px;
  }
  .ev-fn { font-size: 12.5px; font-weight: 600; color: var(--ink); }
  .ev-badge {
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
  }
  .ev-badge.ok  { background: rgba(16, 185, 129, 0.12); color: #047857; }
  .ev-badge.err { background: rgba(239, 68, 68, 0.12); color: #b91c1c; }
  .ev-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 5px; }
  .ev-chip {
    font-size: 11.5px;
    padding: 2px 8px;
    border-radius: 6px;
    background: rgba(15, 17, 23, 0.045);
    border: 1px solid var(--border-a);
    color: var(--ink-2);
  }
  .ev-note {
    font-size: 12px;
    color: #92400e;
    background: rgba(254, 243, 199, 0.55);
    border: 1px solid rgba(217, 119, 6, 0.16);
    border-radius: 7px;
    padding: 5px 8px;
    margin-top: 5px;
  }
  .ev-dois {
    margin-top: 6px;
    font-size: 11.5px;
    color: var(--muted);
    line-height: 1.5;
  }
  .ev-dois a { color: #3730a3; text-decoration: none; }
  .ev-dois a:hover { text-decoration: underline; }
  pre.raw-json {
    background: #11131a;
    color: #e2e8f0;
    padding: 10px 12px;
    border-radius: 8px;
    font-size: 11.5px;
    overflow-x: auto;
    max-height: 240px;
    margin: 6px 0 0;
  }

  /* Eval view */
  #eval-view {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 14px 22px 32px;
  }
  .eval-inner { max-width: 960px; margin: 0 auto; }
  .metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(168px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .metric-card {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid var(--border-a);
    border-radius: 16px;
    padding: 14px 16px;
    box-shadow: var(--shadow-md);
  }
  .metric-card .label { font-size: 12px; color: var(--muted); font-weight: 600; }
  .metric-card .val { font-size: 26px; font-weight: 700; margin: 4px 0 2px; letter-spacing: -0.03em; }
  .metric-card .sub { font-size: 12px; color: var(--muted); }
  .eval-table {
    width: 100%;
    border-collapse: collapse;
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid var(--border-a);
    border-radius: 16px;
    overflow: hidden;
    font-size: 13px;
    box-shadow: var(--shadow-md);
  }
  .eval-table th, .eval-table td {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border-a);
    text-align: left;
    vertical-align: top;
  }
  .eval-table th {
    background: rgba(15, 17, 23, 0.03);
    font-weight: 600;
    font-size: 12px;
    color: var(--muted);
  }
</style>
</head>
<body>
<div class="aurora-bg" aria-hidden="true"></div>

<div class="app-shell">
  <header class="topbar">
    <div class="brand-mini" onclick="resetChat()" title="Back to start">
      <img src="/assets/contra_mark.png" alt="Contra" style="height:26px;width:auto;display:block;" />
      <span>Contra</span>
    </div>

    <div class="top-center">
      <div class="seg-control" id="seg-control">
        <div class="seg-knob" id="seg-knob"></div>
        <button class="seg-btn active" id="tab-chat" onclick="switchTab('chat')">Chat</button>
        <button class="seg-btn" id="tab-eval" onclick="switchTab('eval')">Eval</button>
      </div>
    </div>

    <div class="top-actions">
      <span class="quiet-pill" id="meta-pill">ConTraSt</span>
      <button class="tactile-btn" onclick="resetChat()">New chat</button>
      <button class="tactile-btn" onclick="exportTranscript()">Export</button>
    </div>
  </header>

  <main class="stage">
    <section id="chat-view">
      <div class="landing-spacer-top"></div>

      <div class="landing-hero">
        <div class="contra-wordmark">
          <img src="/assets/contra_mark.png" alt="Contra" style="height:38px;width:auto;display:block;" />
          <span>Contra</span>
        </div>
        <h1>Explore ConTraSt in plain language</h1>
        <p id="hero-sub">518 coded consciousness experiments · Mudrik Lab</p>
      </div>

      <div class="chat-scroll" id="messages"></div>

      <div class="composer-wrap">
        <div class="composer-card">
          <div class="composer-top">
            <svg class="composer-icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
              <circle cx="11" cy="11" r="7"></circle>
              <path d="m20 20-3.5-3.5"></path>
            </svg>
            <textarea id="input" rows="1" placeholder="Ask Contra about ConTraSt experiments, brain regions, theories, or DOIs…"></textarea>
          </div>
          <div class="composer-bottom">
            <span class="composer-hint" id="composer-hint">Grounded in SQLite · Interactive graphs included</span>
            <button class="send-knob" id="send-btn" onclick="sendMessage()" title="Send">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 19V5"></path>
                <path d="m5 12 7-7 7 7"></path>
              </svg>
            </button>
          </div>
        </div>

        <div class="starter-strip">
          <button class="starter-chip" onclick="askStarter(this)">Compare reporting designs across GNW, FOT, IIT, and HOT</button>
          <button class="starter-chip" onclick="askStarter(this)">When do neural correlates occur in ms for GNW vs FOT?</button>
          <button class="starter-chip" onclick="askStarter(this)">Show cumulative publication trends for the four theories over time</button>
          <button class="starter-chip" onclick="askStarter(this)">Which countries publish the most consciousness experiments?</button>
        </div>
      </div>

      <div class="landing-spacer-bottom"></div>
    </section>

    <section id="eval-view" class="hidden">
      <div class="eval-inner" id="eval-scroll">
        <p style="color:var(--muted);">Loading evaluation scorecard…</p>
      </div>
    </section>
  </main>
</div>

<script>
const sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
let busy = false;
let chartRegistry = {};
let chartSeq = 0;

const CONTRAST_PALETTE = [
  "#b8a958", "#89c492", "#74b3a7", "#6f9fb8", "#7486b8",
  "#9278b8", "#b97ca8", "#c97b84", "#cf9c74", "#c5ba78"
];

function positionSegKnob(activeBtn, animate) {
  const knob = document.getElementById("seg-knob");
  const parent = document.getElementById("seg-control");
  const pr = parent.getBoundingClientRect();
  const br = activeBtn.getBoundingClientRect();
  knob.style.width = br.width + "px";
  knob.style.transform = `translateX(${br.left - pr.left - 3}px)`;
  if (animate) {
    knob.classList.remove("squashing");
    void knob.offsetWidth;
    knob.classList.add("squashing");
  }
}

async function init() {
  positionSegKnob(document.getElementById("tab-chat"), false);
  window.addEventListener("resize", () => {
    const active = document.querySelector(".seg-btn.active");
    if (active) positionSegKnob(active, false);
  });
  const res = await fetch("/api/info");
  const info = await res.json();
  const s = info.snapshot;
  document.getElementById("meta-pill").textContent = `${s.experiment_count} exp · ${info.model}`;
  document.getElementById("hero-sub").textContent =
    `${s.experiment_count} coded experiments across ${s.paper_count} papers · Mudrik Lab`;
}

function switchTab(name) {
  const btnChat = document.getElementById("tab-chat");
  const btnEval = document.getElementById("tab-eval");
  btnChat.classList.toggle("active", name === "chat");
  btnEval.classList.toggle("active", name === "eval");
  positionSegKnob(name === "chat" ? btnChat : btnEval, true);
  document.body.classList.toggle("view-eval", name === "eval");
  document.getElementById("chat-view").classList.toggle("hidden", name !== "chat");
  document.getElementById("eval-view").classList.toggle("hidden", name !== "eval");
  if (name === "eval") loadEvalReport();
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(md) {
  let html = escapeHtml(md || "");
  html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  html = html.replace(/(^|[\s(>])(10\.\d{4,9}\/[-._;()/:A-Za-z0-9]+)/g, '$1<a href="https://doi.org/$2" target="_blank" rel="noopener">$2</a>');
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");

  const lines = html.split("\n");
  let out = [];
  let inUl = false;
  let inTable = false;

  const closeLists = () => { if (inUl) { out.push("</ul>"); inUl = false; } };
  const closeTable = () => { if (inTable) { out.push("</tbody></table>"); inTable = false; } };

  for (const line of lines) {
    const t = line.trim();
    if (t.startsWith("|") && t.endsWith("|")) {
      closeLists();
      const cells = t.slice(1, -1).split("|").map(c => c.trim());
      if (cells.every(c => /^:?-{2,}:?$/.test(c))) continue;
      if (!inTable) {
        out.push("<table><thead><tr>" + cells.map(c => `<th>${c}</th>`).join("") + "</tr></thead><tbody>");
        inTable = true;
      } else {
        out.push("<tr>" + cells.map(c => `<td>${c}</td>`).join("") + "</tr>");
      }
      continue;
    } else {
      closeTable();
    }
    if (/^###\s+/.test(t)) { closeLists(); out.push(`<h3>${t.slice(4)}</h3>`); continue; }
    if (/^##\s+/.test(t))  { closeLists(); out.push(`<h2>${t.slice(3)}</h2>`); continue; }
    if (/^#\s+/.test(t))   { closeLists(); out.push(`<h1>${t.slice(2)}</h1>`); continue; }
    if (/^[-*]\s+/.test(t)) {
      if (!inUl) { out.push("<ul>"); inUl = true; }
      out.push(`<li>${t.slice(2)}</li>`);
      continue;
    }
    if (t === "" || t === "---") {
      closeLists();
      continue;
    }
    closeLists();
    out.push(`<p>${t}</p>`);
  }
  closeLists();
  closeTable();
  return out.join("\n");
}

function renderHeroCard(hero) {
  if (!hero) return "";
  const tagsHtml = (hero.tags || []).map(t =>
    `<span class="sem-tag ${escapeHtml(t.tone)}"><span class="sem-k">${escapeHtml(t.key)}:</span> ${escapeHtml(t.value)}</span>`
  ).join("");

  if (hero.kind === "count") {
    const unit = hero.custom_unit
      ? `<span class="hero-num">${hero.experiment_count}</span> ${escapeHtml(hero.custom_unit)}`
      : `<span class="hero-num">${hero.experiment_count}</span> experiment${hero.experiment_count === 1 ? "" : "s"} <span class="hero-sep">across</span> <span class="hero-num">${hero.paper_count}</span> paper${hero.paper_count === 1 ? "" : "s"}`;
    const bothHtml = hero.both_note
      ? `<div class="hero-both-note"><span>◆</span><span>${escapeHtml(hero.both_note)}</span></div>`
      : "";
    return `
      <div class="hero-card">
        <div class="hero-lead">${unit}</div>
        ${tagsHtml ? `<div class="hero-tags">${tagsHtml}</div>` : ""}
        ${bothHtml}
      </div>`;
  }

  if (hero.kind === "comparison") {
    const stats = (hero.stats || []).map(s =>
      `<div class="mini-stat"><strong>${escapeHtml(s.label)}</strong><span>${escapeHtml(s.value)}</span></div>`
    ).join("");
    return `
      <div class="hero-card">
        <div class="hero-lead">${escapeHtml(hero.headline)}</div>
        <div class="hero-stats-row">${stats}</div>
      </div>`;
  }

  if (hero.kind === "breakdown") {
    const stats = (hero.stats || []).map(s =>
      `<div class="mini-stat"><strong>${escapeHtml(s.label)}</strong><span>${escapeHtml(s.value)}</span></div>`
    ).join("");
    return `
      <div class="hero-card">
        <div class="hero-lead">
          <span class="hero-num">${hero.top_count}</span> ${escapeHtml(hero.top_bucket)}
          <span class="hero-sep">·</span>
          <span style="font-size:17px;font-weight:500;color:var(--muted);">${hero.experiment_count} total experiments (${hero.paper_count} papers)</span>
        </div>
        ${tagsHtml ? `<div class="hero-tags">${tagsHtml}</div>` : ""}
        <div class="hero-stats-row">${stats}</div>
      </div>`;
  }

  if (hero.kind === "study") {
    return `
      <div class="hero-card">
        <div class="hero-lead">
          <span class="hero-num">${hero.experiment_count}</span> coded experiment${hero.experiment_count === 1 ? "" : "s"}
          <span class="hero-sep">in</span>
          <a href="https://doi.org/${encodeURIComponent(hero.doi)}" target="_blank" style="color:var(--ink);text-decoration-color:rgba(15,17,23,0.28);">${escapeHtml(hero.doi)}</a>
        </div>
        <div style="font-size:14px;color:var(--ink-2);">${escapeHtml(hero.title)}</div>
        ${tagsHtml ? `<div class="hero-tags">${tagsHtml}</div>` : ""}
      </div>`;
  }
  return "";
}

function buildBarSvg(items, highlightAxis) {
  const maxVal = Math.max(1, ...items.map(i => i.experiments));
  const rowH = 30;
  const labelW = 165;
  const barMaxW = 420;
  const rightPad = 78;
  const svgW = labelW + barMaxW + rightPad;
  const svgH = Math.max(46, items.length * rowH + 14);

  const rows = items.map((it, idx) => {
    const y = 6 + idx * rowH;
    const w = Math.max(it.experiments > 0 ? 6 : 2, Math.round((it.experiments / maxVal) * barMaxW));
    const fill = it.highlighted ? "#0f1117" : CONTRAST_PALETTE[idx % CONTRAST_PALETTE.length];
    const fillOpacity = it.highlighted ? "1" : "0.72";
    const lbl = it.label.length > 22 ? it.label.slice(0, 21) + "…" : it.label;
    const weight = it.highlighted ? "700" : "500";
    const textFill = it.highlighted ? "#0f1117" : "#4b5563";
    const pill = it.highlighted
      ? `<rect x="${labelW + w + 8}" y="${y + 3}" width="64" height="20" rx="10" fill="#0f1117"/>
         <text x="${labelW + w + 40}" y="${y + 17}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#ffffff">${it.experiments} exp</text>`
      : `<text x="${labelW + w + 8}" y="${y + 17}" font-size="12" font-weight="500" fill="#64748b">${it.experiments}</text>`;

    return `
      <g class="bar-row">
        <title>${escapeHtml(it.label)}: ${it.experiments} experiments (${it.papers} papers)</title>
        <text x="${labelW - 10}" y="${y + 17}" text-anchor="end" font-size="12.5" font-weight="${weight}" fill="${textFill}">${escapeHtml(lbl)}</text>
        <rect x="${labelW}" y="${y + 4}" width="${barMaxW}" height="18" rx="6" fill="rgba(15,17,23,0.035)"/>
        <rect class="bar-rect" x="${labelW}" y="${y + 4}" width="${w}" height="18" rx="6" fill="${fill}" fill-opacity="${fillOpacity}"/>
        ${pill}
      </g>`;
  }).join("");

  return `<svg class="chart-svg" viewBox="0 0 ${svgW} ${svgH}">${rows}</svg>`;
}

function buildGroupedTheorySvg(items) {
  const maxVal = Math.max(1, ...items.flatMap(i => [i.pro, i.challenges]));
  const rowH = 54;
  const labelW = 70;
  const barMaxW = 480;
  const rightPad = 92;
  const svgW = labelW + barMaxW + rightPad;
  const svgH = items.length * rowH + 30;

  const legend = `
    <g transform="translate(${labelW}, 6)">
      <rect x="0" y="0" width="11" height="11" rx="3" fill="#10b981"/>
      <text x="16" y="10" font-size="12" font-weight="500" fill="#374151">Supporting (Pro)</text>
      <rect x="136" y="0" width="11" height="11" rx="3" fill="#f43f5e"/>
      <text x="152" y="10" font-size="12" font-weight="500" fill="#374151">Challenging</text>
    </g>`;

  const rows = items.map((it, idx) => {
    const y = 30 + idx * rowH;
    const wPro = Math.max(4, Math.round((it.pro / maxVal) * barMaxW));
    const wCh  = Math.max(4, Math.round((it.challenges / maxVal) * barMaxW));
    return `
      <g class="bar-row">
        <title>${escapeHtml(it.label)} — Pro: ${it.pro} exp (${it.pro_papers} papers), Challenges: ${it.challenges} exp (${it.challenges_papers} papers)</title>
        <text x="${labelW - 12}" y="${y + 22}" text-anchor="end" font-size="13.5" font-weight="700" fill="#0f1117">${escapeHtml(it.label)}</text>
        <rect class="bar-rect" x="${labelW}" y="${y + 2}" width="${wPro}" height="15" rx="5" fill="#10b981" fill-opacity="0.88"/>
        <text x="${labelW + wPro + 8}" y="${y + 13.5}" font-size="11.5" font-weight="600" fill="#047857">${it.pro} pro</text>
        <rect class="bar-rect" x="${labelW}" y="${y + 21}" width="${wCh}" height="15" rx="5" fill="#f43f5e" fill-opacity="0.82"/>
        <text x="${labelW + wCh + 8}" y="${y + 32.5}" font-size="11.5" font-weight="600" fill="#be123c">${it.challenges} ch</text>
      </g>`;
  }).join("");

  return `<svg class="chart-svg" viewBox="0 0 ${svgW} ${svgH}">${legend}${rows}</svg>`;
}

function buildYearTrendSvg(items) {
  const maxVal = Math.max(1, ...items.map(i => i.experiments));
  const svgW = 640;
  const svgH = 160;
  const padL = 28, padR = 14, padT = 16, padB = 28;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const step = plotW / Math.max(1, items.length);
  const bw = Math.max(4, Math.min(18, step - 3));

  const bars = items.map((it, idx) => {
    const h = Math.max(2, Math.round((it.experiments / maxVal) * plotH));
    const x = padL + idx * step + (step - bw) / 2;
    const y = padT + plotH - h;
    const showLbl = items.length <= 12 || idx % Math.ceil(items.length / 8) === 0 || idx === items.length - 1;
    return `
      <g class="bar-row">
        <title>${escapeHtml(it.label)}: ${it.experiments} experiments (${it.papers} papers)</title>
        <rect class="bar-rect" x="${x}" y="${y}" width="${bw}" height="${h}" rx="3.5" fill="#4f46e5" fill-opacity="0.82"/>
        ${showLbl ? `<text x="${x + bw / 2}" y="${svgH - 8}" text-anchor="middle" font-size="10.5" fill="#64748b">${escapeHtml(it.label)}</text>` : ""}
      </g>`;
  }).join("");

  return `<svg class="chart-svg" viewBox="0 0 ${svgW} ${svgH}">${bars}</svg>`;
}

const SERIES_COLORS = ["#4f46e5", "#10b981", "#f59e0b", "#f43f5e", "#0ea5e9", "#8b5cf6", "#64748b", "#ec4899"];
const SUNBURST_INNER = ["#f3c6cc", "#e2b2df", "#c5b5e8", "#a9c3ef", "#9ad4e8", "#a9e5cf", "#e9d99a", "#f2c6a6"];
const SUNBURST_OUTER = ["#f8dce0", "#edd0eb", "#dbd1f2", "#c8daf6", "#bfe5f2", "#c9f0e2", "#f2e8bf", "#f7ddca"];

function _arcPath(cx, cy, r0, r1, a0, a1) {
  const sweep = a1 - a0;
  if (sweep >= Math.PI * 1.999) {
    return `M ${cx} ${cy - r1} A ${r1} ${r1} 0 1 1 ${cx - 0.01} ${cy - r1} Z M ${cx} ${cy - r0} A ${r0} ${r0} 0 1 0 ${cx - 0.01} ${cy - r0} Z`;
  }
  const large = sweep > Math.PI ? 1 : 0;
  const x0o = cx + r1 * Math.cos(a0), y0o = cy + r1 * Math.sin(a0);
  const x1o = cx + r1 * Math.cos(a1), y1o = cy + r1 * Math.sin(a1);
  const x1i = cx + r0 * Math.cos(a1), y1i = cy + r0 * Math.sin(a1);
  const x0i = cx + r0 * Math.cos(a0), y0i = cy + r0 * Math.sin(a0);
  return `M ${x0o.toFixed(1)} ${y0o.toFixed(1)} A ${r1} ${r1} 0 ${large} 1 ${x1o.toFixed(1)} ${y1o.toFixed(1)} L ${x1i.toFixed(1)} ${y1i.toFixed(1)} A ${r0} ${r0} 0 ${large} 0 ${x0i.toFixed(1)} ${y0i.toFixed(1)} Z`;
}

function buildSunburstSvg(sbItems) {
  const top = sbItems.slice(0, 8);
  const total = top.reduce((acc, p) => acc + p.total, 0) || 1;
  const cx = 195, cy = 185, rCenter = 20, rInner = 112, rOuter = 166;
  let angle = -Math.PI / 2;
  const parts = [];
  const legendRows = [];

  top.forEach((parent, pIdx) => {
    const pFrac = parent.total / total;
    const pSweep = Math.max(0.02, pFrac * Math.PI * 2);
    const pa0 = angle, pa1 = angle + pSweep;
    angle = pa1;
    const cIn = SUNBURST_INNER[pIdx % SUNBURST_INNER.length];
    const cOut = SUNBURST_OUTER[pIdx % SUNBURST_OUTER.length];

    // Inner ring wedge (parameter level, e.g. fMRI, EEG)
    parts.push(
      `<path class="bar-rect" d="${_arcPath(cx, cy, rCenter, rInner, pa0, pa1)}" fill="${cIn}" stroke="#ffffff" stroke-width="1.3">` +
      `<title>${escapeHtml(parent.label)}: ${parent.total} theory-coded experiments</title></path>`
    );

    if (pSweep >= 0.22) {
      const midA = (pa0 + pa1) / 2;
      const rTxt = rCenter + (rInner - rCenter) * 0.56;
      const tx = cx + rTxt * Math.cos(midA), ty = cy + rTxt * Math.sin(midA);
      const shortLbl = parent.label.length > 15 ? parent.label.slice(0, 14) + "…" : parent.label;
      parts.push(
        `<text x="${tx.toFixed(1)}" y="${(ty + 4).toFixed(1)}" text-anchor="middle" font-size="${pSweep > 0.6 ? 13 : 10.5}" font-weight="600" fill="#1e293b" pointer-events="none">${escapeHtml(shortLbl)}</text>`
      );
    }

    // Outer ring wedges (theory combinations per parameter level)
    let cAngle = pa0;
    (parent.children || []).forEach(child => {
      const cSweep = (child.experiments / parent.total) * pSweep;
      const ca0 = cAngle, ca1 = cAngle + cSweep;
      cAngle = ca1;
      parts.push(
        `<path class="bar-rect" d="${_arcPath(cx, cy, rInner + 1.5, rOuter, ca0, ca1)}" fill="${cOut}" stroke="#ffffff" stroke-width="1.1">` +
        `<title>${escapeHtml(parent.label)} → ${escapeHtml(child.theory_combo)}: ${child.experiments} exp (${child.papers} papers)</title></path>`
      );
      if (cSweep >= 0.16) {
        const midC = (ca0 + ca1) / 2;
        const rCTxt = rInner + (rOuter - rInner) * 0.52;
        const tx = cx + rCTxt * Math.cos(midC), ty = cy + rCTxt * Math.sin(midC);
        const comboShort = child.theory_combo.length > 11 ? child.theory_combo.slice(0, 10) + "…" : child.theory_combo;
        parts.push(
          `<text x="${tx.toFixed(1)}" y="${(ty - 1).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155" pointer-events="none">${escapeHtml(comboShort)}</text>` +
          `<text x="${tx.toFixed(1)}" y="${(ty + 10).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="500" fill="#475569" pointer-events="none">${child.experiments}</text>`
        );
      }
    });

    const ly = 26 + pIdx * 36;
    const topCombos = (parent.children || []).slice(0, 3).map(c => `${c.theory_combo} ${c.experiments}`).join(" · ");
    legendRows.push(
      `<g transform="translate(384, ${ly})">
        <rect x="0" y="2" width="12" height="12" rx="3.5" fill="${cIn}" stroke="rgba(15,17,23,0.12)"/>
        <text x="19" y="12" font-size="12.5" font-weight="600" fill="#0f1117">${escapeHtml(parent.label)} (${parent.total})</text>
        <text x="19" y="26" font-size="11" fill="#64748b">${escapeHtml(topCombos)}</text>
      </g>`
    );
  });

  return `
    <svg class="chart-svg" viewBox="0 0 640 370">
      ${parts.join("")}
      <circle cx="${cx}" cy="${cy}" r="${rCenter - 1}" fill="#ffffff"/>
      ${legendRows.join("")}
    </svg>`;
}

function buildPieSvg(items) {
  const top = items.slice(0, 8);
  const total = top.reduce((acc, i) => acc + i.experiments, 0) || 1;
  const cx = 110, cy = 104, r = 74, innerR = 44;
  let angle = -Math.PI / 2;
  const slices = top.map((it, idx) => {
    const frac = it.experiments / total;
    const sweep = Math.max(0.01, frac * Math.PI * 2);
    const a0 = angle, a1 = angle + sweep;
    angle = a1;
    const x0 = cx + r * Math.cos(a0), y0 = cy + r * Math.sin(a0);
    const x1 = cx + r * Math.cos(a1), y1 = cy + r * Math.sin(a1);
    const ix1 = cx + innerR * Math.cos(a1), iy1 = cy + innerR * Math.sin(a1);
    const ix0 = cx + innerR * Math.cos(a0), iy0 = cy + innerR * Math.sin(a0);
    const large = sweep > Math.PI ? 1 : 0;
    const color = it.highlighted ? "#0f1117" : SERIES_COLORS[idx % SERIES_COLORS.length];
    const d = frac >= 0.999
      ? `M ${cx} ${cy - r} A ${r} ${r} 0 1 1 ${cx - 0.01} ${cy - r} M ${cx} ${cy - innerR} A ${innerR} ${innerR} 0 1 0 ${cx - 0.01} ${cy - innerR} Z`
      : `M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 ${large} 1 ${x1.toFixed(1)} ${y1.toFixed(1)} L ${ix1.toFixed(1)} ${iy1.toFixed(1)} A ${innerR} ${innerR} 0 ${large} 0 ${ix0.toFixed(1)} ${iy0.toFixed(1)} Z`;
    const pct = it.percentage !== undefined ? it.percentage : (frac * 100).toFixed(1);
    return `<path class="bar-rect" d="${d}" fill="${color}" fill-opacity="0.88" stroke="#fff" stroke-width="1.5"><title>${escapeHtml(it.label)}: ${it.experiments} exp (${pct}%)</title></path>`;
  }).join("");

  const legend = top.map((it, idx) => {
    const y = 24 + idx * 24;
    const color = it.highlighted ? "#0f1117" : SERIES_COLORS[idx % SERIES_COLORS.length];
    const lbl = it.label.length > 26 ? it.label.slice(0, 25) + "…" : it.label;
    const pct = it.percentage !== undefined ? it.percentage : ((it.experiments / total) * 100).toFixed(1);
    return `
      <g transform="translate(224, ${y})">
        <rect x="0" y="0" width="11" height="11" rx="3" fill="${color}"/>
        <text x="18" y="10" font-size="12.5" font-weight="600" fill="#0f1117">${escapeHtml(lbl)}</text>
        <text x="260" y="10" text-anchor="end" font-size="12" fill="#64748b">${it.experiments} exp · ${pct}%</text>
      </g>`;
  }).join("");

  const svgH = Math.max(212, 36 + top.length * 24);
  return `
    <svg class="chart-svg" viewBox="0 0 510 ${svgH}">
      ${slices}
      <text x="${cx}" y="${cy - 2}" text-anchor="middle" font-size="20" font-weight="700" fill="#0f1117">${total}</text>
      <text x="${cx}" y="${cy + 14}" text-anchor="middle" font-size="11" fill="#64748b">sum</text>
      ${legend}
    </svg>`;
}

function buildTheoryMatrixSvg(chart, pctMode) {
  const theories = chart.theories || [];
  const cats = chart.categories || [];
  const labelW = 68, barMaxW = 470, rightPad = 82;
  const svgW = labelW + barMaxW + rightPad;
  const maxTot = Math.max(1, ...theories.map(t => t.breakdown.reduce((a, b) => a + b.experiments, 0)));

  const legendItems = cats.slice(0, 8).map((c, idx) => {
    const col = idx % 4, row = Math.floor(idx / 4);
    const x = labelW + col * 135, y = 4 + row * 18;
    const shortC = c.length > 15 ? c.slice(0, 14) + "…" : c;
    return `<g transform="translate(${x}, ${y})"><rect width="10" height="10" rx="2.5" fill="${SERIES_COLORS[idx % SERIES_COLORS.length]}"/><text x="15" y="9.5" font-size="11.5" font-weight="500" fill="#374151">${escapeHtml(shortC)}</text></g>`;
  }).join("");
  const topOffset = 18 + Math.ceil(Math.min(cats.length, 8) / 4) * 18;
  const rowH = 40;
  const svgH = topOffset + theories.length * rowH + 10;

  const rows = theories.map((th, rIdx) => {
    const y = topOffset + rIdx * rowH;
    const sumExp = th.breakdown.reduce((a, b) => a + b.experiments, 0) || 1;
    let x = labelW;
    const segs = th.breakdown.map((b, cIdx) => {
      if (!b.experiments) return "";
      const w = pctMode
        ? Math.max(2, (b.experiments / sumExp) * barMaxW)
        : Math.max(2, (b.experiments / maxTot) * barMaxW);
      const rect = `<rect class="bar-rect" x="${x.toFixed(1)}" y="${y + 4}" width="${w.toFixed(1)}" height="22" rx="4" fill="${SERIES_COLORS[cIdx % SERIES_COLORS.length]}" fill-opacity="0.88" stroke="#fff" stroke-width="1"><title>${escapeHtml(th.theory)} · ${escapeHtml(b.category)}: ${b.experiments} exp (${b.percentage}%)</title></rect>`;
      const sharePct = Math.round((b.experiments / sumExp) * 100);
      const lbl = w >= 38
        ? `<text x="${(x + w / 2).toFixed(1)}" y="${y + 19}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#fff">${pctMode ? sharePct + "%" : b.experiments}</text>`
        : "";
      x += w;
      return rect + lbl;
    }).join("");
    return `
      <g>
        <text x="${labelW - 10}" y="${y + 19}" text-anchor="end" font-size="13" font-weight="700" fill="#0f1117">${escapeHtml(th.theory)}</text>
        <rect x="${labelW}" y="${y + 4}" width="${barMaxW}" height="22" rx="5" fill="rgba(15,17,23,0.035)"/>
        ${segs}
        <text x="${labelW + barMaxW + 8}" y="${y + 19}" font-size="11.5" font-weight="500" fill="#64748b">${th.total_experiments} exp</text>
      </g>`;
  }).join("");

  return `<svg class="chart-svg" viewBox="0 0 ${svgW} ${svgH}">${legendItems}${rows}</svg>`;
}

function buildMultiLineSvg(chart, cumulativeMode) {
  const years = chart.years || [];
  const series = chart.series || [];
  if (!years.length || !series.length) return "";
  const svgW = 640, svgH = 228;
  const padL = 42, padR = 22, padT = 34, padB = 30;
  const plotW = svgW - padL - padR, plotH = svgH - padT - padB;
  const key = cumulativeMode ? "cumulative" : "annual";
  const maxVal = Math.max(1, ...series.flatMap(s => s[key]));

  const xAt = idx => padL + (years.length === 1 ? plotW / 2 : (idx / (years.length - 1)) * plotW);
  const yAt = val => padT + plotH - (val / maxVal) * plotH;

  const grid = [0, 0.25, 0.5, 0.75, 1].map(f => {
    const val = Math.round(maxVal * f);
    const y = yAt(val);
    return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${svgW - padR}" y2="${y.toFixed(1)}" stroke="rgba(15,17,23,0.07)" stroke-dasharray="3 3"/><text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#94a3b8">${val}</text>`;
  }).join("");

  const xLabels = years.map((yr, idx) => {
    const show = years.length <= 10 || idx % Math.ceil(years.length / 7) === 0 || idx === years.length - 1;
    if (!show) return "";
    return `<text x="${xAt(idx).toFixed(1)}" y="${svgH - 8}" text-anchor="middle" font-size="10.5" fill="#64748b">${yr}</text>`;
  }).join("");

  const legend = series.map((s, idx) => {
    const x = padL + idx * 116;
    const color = SERIES_COLORS[idx % SERIES_COLORS.length];
    return `<g transform="translate(${x}, 8)"><rect width="12" height="4" y="4" rx="2" fill="${color}"/><text x="17" y="10" font-size="11.5" font-weight="600" fill="#1f2937">${escapeHtml(s.name)} (${s.total})</text></g>`;
  }).join("");

  const lines = series.map((s, idx) => {
    const color = SERIES_COLORS[idx % SERIES_COLORS.length];
    const vals = s[key];
    const pts = vals.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");
    const dots = vals.map((v, i) =>
      `<circle cx="${xAt(i).toFixed(1)}" cy="${yAt(v).toFixed(1)}" r="3.2" fill="${color}" stroke="#fff" stroke-width="1.2"><title>${escapeHtml(s.name)} (${years[i]}): ${v} ${cumulativeMode ? "cumulative" : ""} exp</title></circle>`
    ).join("");
    return `<polyline fill="none" stroke="${color}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" points="${pts}"/>${dots}`;
  }).join("");

  return `<svg class="chart-svg" viewBox="0 0 ${svgW} ${svgH}">${legend}${grid}${xLabels}${lines}</svg>`;
}

function buildIntervalRangeSvg(chart) {
  const groups = chart.groups || [];
  if (!groups.length) return "";
  const unit = chart.unit || "ms";
  const labelW = 148, plotW = 390, rightPad = 112;
  const svgW = labelW + plotW + rightPad;
  const rowH = 34;
  const padT = 26, padB = 26;
  const svgH = padT + groups.length * rowH + padB;

  const rawMin = Math.min(0, ...groups.map(g => g.min));
  const loBound = unit === "ms" ? Math.max(-100, Math.floor(rawMin / 50) * 50) : 0;
  const hiBound = Math.max(...groups.map(g => g.max), unit === "ms" ? 600 : 100);
  const span = Math.max(1, hiBound - loBound);
  const xAt = v => labelW + Math.max(0, Math.min(1, (v - loBound) / span)) * plotW;

  const ticks = [0, 0.25, 0.5, 0.75, 1].map(f => {
    const v = Math.round(loBound + f * span);
    const x = xAt(v);
    return `<line x1="${x.toFixed(1)}" y1="${padT - 6}" x2="${x.toFixed(1)}" y2="${svgH - padB}" stroke="rgba(15,17,23,0.07)" stroke-dasharray="3 3"/><text x="${x.toFixed(1)}" y="${svgH - 8}" text-anchor="middle" font-size="10.5" fill="#64748b">${v} ${unit}</text>`;
  }).join("");

  const rows = groups.map((g, idx) => {
    const y = padT + idx * rowH;
    const color = SERIES_COLORS[idx % SERIES_COLORS.length];
    const xMin = xAt(g.min), xMax = xAt(g.max);
    const xS = xAt(g.start_med), xE = Math.max(xS + 5, xAt(g.end_med));
    const lbl = g.label.length > 20 ? g.label.slice(0, 19) + "…" : g.label;
    return `
      <g class="bar-row">
        <title>${escapeHtml(g.label)}: median ${g.start_med}–${g.end_med} ${unit} (full span ${g.min}–${g.max} ${unit}, ${g.experiments} exp / ${g.papers} papers)</title>
        <text x="${labelW - 10}" y="${y + 18}" text-anchor="end" font-size="12.5" font-weight="600" fill="#0f1117">${escapeHtml(lbl)}</text>
        <line x1="${xMin.toFixed(1)}" y1="${y + 14}" x2="${xMax.toFixed(1)}" y2="${y + 14}" stroke="rgba(15,17,23,0.22)" stroke-width="2" stroke-linecap="round"/>
        <rect class="bar-rect" x="${xS.toFixed(1)}" y="${y + 6}" width="${(xE - xS).toFixed(1)}" height="16" rx="8" fill="${color}" fill-opacity="0.88"/>
        <circle cx="${xS.toFixed(1)}" cy="${y + 14}" r="3.2" fill="#0f1117"/>
        <circle cx="${xE.toFixed(1)}" cy="${y + 14}" r="3.2" fill="#0f1117"/>
        <text x="${labelW + plotW + 10}" y="${y + 18}" font-size="11.5" font-weight="500" fill="#475569">${g.start_med}–${g.end_med} ${unit} (${g.experiments})</text>
      </g>`;
  }).join("");

  return `<svg class="chart-svg" viewBox="0 0 ${svgW} ${svgH}">${ticks}${rows}</svg>`;
}

function buildWorldMapSvg(points) {
  const svgW = 640, svgH = 310;
  const proj = (lon, lat) => [((lon + 180) / 360) * svgW, ((90 - lat) / 180) * svgH];
  const maxVal = Math.max(1, ...points.map(p => p.experiments));

  // Minimalist stylized continent silhouettes (equirectangular)
  const continents = [
    "M56,54 L132,36 L195,52 L176,102 L144,128 L122,124 L94,96 Z", // N. America
    "M172,140 L218,154 L232,196 L204,254 L182,248 L166,184 Z",    // S. America
    "M286,44 L378,38 L398,74 L350,86 L296,82 Z",                   // Europe
    "M288,92 L366,94 L394,142 L366,222 L322,220 L294,154 Z",       // Africa
    "M384,38 L554,48 L568,108 L508,142 L434,132 L392,92 Z",        // Asia
    "M508,184 L574,186 L584,232 L526,236 Z",                       // Australia
  ].map(d => `<path d="${d}" fill="rgba(15,17,23,0.055)" stroke="rgba(15,17,23,0.09)" stroke-width="1"/>`).join("");

  const bubbles = points.map((p, idx) => {
    const [x, y] = proj(p.lon, p.lat);
    const r = 4 + Math.sqrt(p.experiments / maxVal) * 20;
    const isTop = idx < 5;
    const color = isTop ? "#4f46e5" : "#0ea5e9";
    return `
      <g class="bar-row">
        <title>${escapeHtml(p.label)}: ${p.experiments} experiments (${p.papers} papers)</title>
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}" fill="${color}" fill-opacity="${isTop ? 0.55 : 0.38}" stroke="${color}" stroke-width="1.3"/>
        ${isTop ? `<text x="${x.toFixed(1)}" y="${(y + 3.5).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f1117">${p.experiments}</text>` : ""}
      </g>`;
  }).join("");

  return `
    <svg class="chart-svg" viewBox="0 0 ${svgW} ${svgH}" style="background:rgba(248,250,252,0.75);border-radius:12px;border:1px solid var(--border-a);">
      ${continents}
      ${bubbles}
    </svg>`;
}

function renderChartCard(chart) {
  if (!chart) return "";
  const cid = "chart_" + (++chartSeq);
  const initView = chart.default_view || (chart.type === "world_map" ? "map" : "bar");
  chartRegistry[cid] = {
    chart,
    websiteMode: false,
    pieMode: initView === "pie",
    lobeMode: false,
    pctMode: true,
    cumulativeMode: !!chart.default_cumulative,
    mapMode: chart.type === "world_map",
  };

  let controls = [];
  if (chart.has_website_toggle) {
    controls.push(`
      <label class="switch-wrap" onclick="toggleChartOpt('${cid}', 'websiteMode')">
        <span>Website 'both'</span>
        <span class="switch-track" id="${cid}_websiteMode"><span class="switch-knob"></span></span>
      </label>`);
  }
  if (chart.has_lobe_toggle) {
    controls.push(`
      <label class="switch-wrap" onclick="toggleChartOpt('${cid}', 'lobeMode')">
        <span>Lobes view</span>
        <span class="switch-track" id="${cid}_lobeMode"><span class="switch-knob"></span></span>
      </label>`);
  }
  if (chart.type === "bar" && chart.supports_pie) {
    const pieLabel = chart.has_sunburst ? "Sunburst pie" : "Pie chart";
    controls.push(`
      <label class="switch-wrap" onclick="toggleChartOpt('${cid}', 'pieMode')">
        <span>${pieLabel}</span>
        <span class="switch-track ${initView === 'pie' ? 'on' : ''}" id="${cid}_pieMode"><span class="switch-knob"></span></span>
      </label>`);
  }
  if (chart.type === "theory_matrix") {
    controls.push(`
      <label class="switch-wrap" onclick="toggleChartOpt('${cid}', 'pctMode')">
        <span>4-Pie View</span>
        <span class="switch-track on" id="${cid}_pctMode"><span class="switch-knob"></span></span>
      </label>`);
  }
  if (chart.type === "multi_line") {
    controls.push(`
      <label class="switch-wrap" onclick="toggleChartOpt('${cid}', 'cumulativeMode')">
        <span>Cumulative</span>
        <span class="switch-track ${chart.default_cumulative ? 'on' : ''}" id="${cid}_cumulativeMode"><span class="switch-knob"></span></span>
      </label>`);
  }
  if (chart.type === "world_map") {
    controls.push(`
      <label class="switch-wrap" onclick="toggleChartOpt('${cid}', 'mapMode')">
        <span>World map</span>
        <span class="switch-track on" id="${cid}_mapMode"><span class="switch-knob"></span></span>
      </label>`);
  }

  const bodyHtml = `<div class="chart-svg-wrap" id="${cid}_svg" data-plotly-cid="${cid}"></div>`;

  return `
    <div class="chart-card">
      <div class="chart-head">
        <div>
          <div class="chart-title">${escapeHtml(chart.title)}</div>
          <div class="chart-sub">${escapeHtml(chart.subtitle || "")}</div>
        </div>
        <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">${controls.join("")}</div>
      </div>
      ${bodyHtml}
    </div>`;
}

function renderChartBodyHtml(entry) {
  const c = entry.chart;
  if (c.type === "bar") {
    if (entry.pieMode && c.has_sunburst && !entry.lobeMode) {
      const sb = (entry.websiteMode && c.sunburst_website_items) ? c.sunburst_website_items : c.sunburst_items;
      return buildSunburstSvg(sb);
    }
    let items = c.items;
    if (entry.lobeMode && c.lobe_items) items = c.lobe_items;
    else if (entry.websiteMode && c.website_items) items = c.website_items;
    return entry.pieMode ? buildPieSvg(items) : buildBarSvg(items, c.axis);
  }
  if (c.type === "grouped_bar") return buildGroupedTheorySvg(c.items);
  if (c.type === "year_trend") return buildYearTrendSvg(c.items);
  if (c.type === "theory_matrix") return buildTheoryMatrixSvg(c, entry.pctMode);
  if (c.type === "multi_line") return buildMultiLineSvg(c, entry.cumulativeMode);
  if (c.type === "interval_range") return buildIntervalRangeSvg(c);
  if (c.type === "world_map") return entry.mapMode ? buildWorldMapSvg(c.points || []) : buildBarSvg(c.items || [], "country");
  if (c.type === "study_experiments") {
    const cards = (c.items || []).map(e => {
      const tone = e.raw_reporting === "no_report" ? "emerald" : (e.raw_reporting === "report" ? "indigo" : "amber");
      return `
        <div class="study-exp-card">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <strong style="font-size:13.5px;">Exp #${e.experiment_id}</strong>
            <span class="sem-tag ${tone}" style="padding:2px 8px;font-size:11.5px;">${escapeHtml(e.is_reporting)}</span>
          </div>
          <div style="font-size:12px;color:var(--muted);">
            ${escapeHtml((e.techniques || []).join(", "))} · ${escapeHtml(e.consciousness)} · ${escapeHtml(e.theory_driven)}
          </div>
        </div>`;
    }).join("");
    return `<div class="study-strip">${cards}</div>`;
  }
  return "";
}

// Exact color palette from Mudrik-Lab/ContrastFront (src/Utils/Colors.jsx)
const CONTRAST_DESIGNER_COLORS = [
  "#FFCFD2", "#F1C0E8", "#CFBAF0", "#A3C4F3", "#90DBF4", "#8EECF5", "#98F5E1", "#B9FBC0",
  "#E6E2A6", "#EAC6A7", "#EDA6AA", "#D79FCD", "#B199D5", "#85A6D6", "#75BCD4", "#73CCD5",
  "#7BD6C3", "#96E39E", "#D2CC7F", "#D7A77F", "#DB7C82", "#BD7DB2", "#9379BB", "#6789B9",
  "#5A9DB4", "#58ACB5", "#5FB8A5", "#72CC7C", "#BDB759", "#C48957", "#CA535A", "#A45C96",
  "#7458A0", "#496B9B", "#3E7F94", "#3D8D94", "#429986", "#4FB459", "#B3AC46", "#BB7A43"
];
const CONTRAST_BAR_COLORS = [
  "#BDB759", "#96E39E", "#7BD6C3", "#75BCD4", "#6789B9", "#85A6D6", "#9379BB", "#BD7DB2",
  "#DB7C82", "#D7A77F", "#D2CC7F", "#72CC7C", "#5FB8A5", "#58ACB5", "#5A9DB4"
];

function hexToRgba(hex, alpha) {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

const PLOTLY_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
};

const PLOTLY_FONT = { family: "IBM Plex Sans, -apple-system, sans-serif", color: "#0f1117" };

function mountPlotlyChart(cid) {
  const entry = chartRegistry[cid];
  const el = document.getElementById(cid + "_svg");
  if (!entry || !el) return;
  const c = entry.chart;

  // Fallback to inline SVG if Plotly CDN is unavailable (offline)
  if (typeof window.Plotly === "undefined" || c.type === "study_experiments") {
    el.innerHTML = renderChartBodyHtml(entry);
    return;
  }

  el.innerHTML = "";

  // 1. Parameters Distribution Pie — exact 2-ring concentric Plotly pie from ContrastFront/ParametersDistributionPie.jsx
  if (c.type === "bar" && entry.pieMode && c.has_sunburst && !entry.lobeMode) {
    const sb = (entry.websiteMode && c.sunburst_website_items) ? c.sunburst_website_items : c.sunburst_items;
    const values1 = [], labels1 = [], colors1 = [];
    const values2 = [], labels2 = [], outsideColors = [];
    sb.forEach((parent, idx) => {
      const col = CONTRAST_DESIGNER_COLORS[idx % CONTRAST_DESIGNER_COLORS.length];
      values1.push(parent.total);
      labels1.push(parent.label);
      colors1.push(col);
      (parent.children || []).forEach(ch => {
        values2.push(ch.experiments);
        labels2.push(`${ch.theory_combo}<br>(${parent.label})`);
        outsideColors.push(hexToRgba(col, 0.7));
      });
    });
    const div = document.createElement("div");
    div.className = "plotly-box";
    div.style.height = "460px";
    el.appendChild(div);
    Plotly.newPlot(div, [
      {
        direction: "clockwise",
        values: values1,
        labels: labels1,
        sort: false,
        type: "pie",
        textinfo: "label",
        textfont: { size: 15, family: PLOTLY_FONT.family, color: "#1e293b" },
        hovertemplate: "<b>%{label}</b>: %{value} exp<extra></extra>",
        textposition: "inside",
        insidetextorientation: "horizontal",
        hole: 0.1,
        domain: { x: [0, 1], y: [0.125, 0.875] },
        marker: { colors: colors1, line: { width: 1.2, color: "white" } },
      },
      {
        direction: "clockwise",
        values: values2,
        labels: labels2,
        text: values2.map((v, i) => labels2[i].split("<br>")[0] + "<br>" + v),
        sort: false,
        type: "pie",
        textinfo: "text",
        textfont: { size: 11, family: PLOTLY_FONT.family, color: "#1e293b" },
        hovertemplate: "<b>%{label}</b>: %{value} exp<extra></extra>",
        hole: 0.75,
        textposition: "inside",
        insidetextorientation: "horizontal",
        domain: { x: [0, 1], y: [0, 1] },
        marker: { colors: outsideColors, line: { width: 1, color: "white" } },
      },
    ], {
      font: PLOTLY_FONT,
      showlegend: false,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      margin: { t: 10, b: 10, l: 10, r: 10 },
      height: 460,
    }, PLOTLY_CONFIG);
    return;
  }

  // 2. Simple Donut Pie (when no sunburst or lobe view)
  if (c.type === "bar" && entry.pieMode) {
    const items = (entry.lobeMode && c.lobe_items) ? c.lobe_items : ((entry.websiteMode && c.website_items) ? c.website_items : c.items);
    const div = document.createElement("div");
    div.className = "plotly-box";
    div.style.height = "340px";
    el.appendChild(div);
    Plotly.newPlot(div, [{
      type: "pie",
      labels: items.map(i => i.label),
      values: items.map(i => i.experiments),
      hole: 0.42,
      marker: { colors: items.map((_, i) => CONTRAST_DESIGNER_COLORS[i % CONTRAST_DESIGNER_COLORS.length]), line: { color: "#fff", width: 1.5 } },
      textinfo: "label+percent",
      hovertemplate: "<b>%{label}</b><br>%{value} experiments (%{percent})<extra></extra>",
    }], {
      font: PLOTLY_FONT,
      paper_bgcolor: "rgba(0,0,0,0)",
      margin: { t: 14, b: 14, l: 14, r: 14 },
      height: 340,
    }, PLOTLY_CONFIG);
    return;
  }

  // 3. Free Queries, Journals & Parameter Distribution Bar — exact ContrastFront horizontal Plotly bar
  if (c.type === "bar") {
    const items = (entry.lobeMode && c.lobe_items) ? c.lobe_items : ((entry.websiteMode && c.website_items) ? c.website_items : c.items);
    const rev = [...items].reverse();
    const isJournal = c.axis === "journal";
    const colors = isJournal
      ? rev.map(() => "#4F8273")
      : rev.map((it, idx) => it.highlighted ? "#0f1117" : CONTRAST_BAR_COLORS[(rev.length - 1 - idx) % CONTRAST_BAR_COLORS.length]);
    const h = Math.max(260, rev.length * 32 + 70);
    const div = document.createElement("div");
    div.className = "plotly-box";
    div.style.height = h + "px";
    el.appendChild(div);
    Plotly.newPlot(div, [{
      type: "bar",
      orientation: "h",
      x: rev.map(i => i.experiments),
      y: rev.map(i => i.label),
      customdata: rev.map(i => i.papers),
      marker: { color: colors, line: { width: 0 } },
      hovertemplate: "(%{x}, %{y})<br>%{customdata} papers<extra></extra>",
    }], {
      font: PLOTLY_FONT,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      xaxis: { side: "top", title: { text: "Number of experiments", font: { size: 13 } }, gridcolor: "rgba(15,17,23,0.06)", zeroline: false },
      yaxis: { automargin: true, tickangle: -20, tickfont: { size: 12 } },
      margin: { t: 48, b: 16, l: 140, r: 24 },
      height: h,
    }, PLOTLY_CONFIG);
    return;
  }

  // 4. Theory Support Overview — exact ContrastFront TheoryGrandOverviewBar.jsx (Supports #58ACB5 vs Challenges #9379BB)
  if (c.type === "grouped_bar") {
    const rev = [...c.items].reverse();
    const div = document.createElement("div");
    div.className = "plotly-box";
    div.style.height = "300px";
    el.appendChild(div);
    Plotly.newPlot(div, [
      {
        type: "bar",
        orientation: "h",
        name: "Supports",
        x: rev.map(i => i.pro),
        y: rev.map(i => i.label),
        text: rev.map(i => i.pro),
        textposition: "inside",
        insidetextanchor: "middle",
        textfont: { size: 13, color: "white" },
        marker: { color: "#58ACB5" },
        hovertemplate: "<b>%{y}</b> — Supports: %{x} exp<extra></extra>",
      },
      {
        type: "bar",
        orientation: "h",
        name: "Challenges",
        x: rev.map(i => i.challenges),
        y: rev.map(i => i.label),
        text: rev.map(i => i.challenges),
        textposition: "inside",
        insidetextanchor: "middle",
        textfont: { size: 13, color: "white" },
        marker: { color: "#9379BB" },
        hovertemplate: "<b>%{y}</b> — Challenges: %{x} exp<extra></extra>",
      },
    ], {
      font: PLOTLY_FONT,
      barmode: "group",
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      legend: { orientation: "h", x: 0.5, xanchor: "center", y: 1.16 },
      xaxis: { gridcolor: "rgba(15,17,23,0.06)" },
      yaxis: { automargin: true, tickfont: { size: 13, weight: 600 } },
      margin: { t: 44, b: 30, l: 64, r: 20 },
      height: 300,
    }, PLOTLY_CONFIG);
    return;
  }

  // 5. Theories Comparison — exact ContrastFront TheoriesComparison.jsx (4 side-by-side Plotly pies OR stacked bars)
  if (c.type === "theory_matrix") {
    const catColor = {};
    (c.categories || []).forEach((cat, idx) => { catColor[cat] = CONTRAST_DESIGNER_COLORS[idx % CONTRAST_DESIGNER_COLORS.length]; });
    if (entry.pctMode) {
      const grid = document.createElement("div");
      grid.className = "plotly-pie-grid";
      el.appendChild(grid);
      (c.theories || []).forEach(th => {
        const sub = document.createElement("div");
        sub.className = "plotly-mini-pie";
        grid.appendChild(sub);
        const nonZero = th.breakdown.filter(b => b.experiments > 0);
        Plotly.newPlot(sub, [{
          type: "pie",
          labels: nonZero.map(b => b.category),
          values: nonZero.map(b => b.experiments),
          marker: { colors: nonZero.map(b => catColor[b.category]), line: { color: "#fff", width: 1.2 } },
          textinfo: "label+value",
          textposition: "inside",
          textfont: { size: 11, color: "#1e293b" },
          hovertemplate: `<b>${escapeHtml(th.theory)} · %{label}</b><br>%{value} exp (%{percent})<extra></extra>`,
        }], {
          font: PLOTLY_FONT,
          title: { text: `${th.theory} (${th.total_experiments} exp)`, font: { size: 14 } },
          showlegend: false,
          paper_bgcolor: "rgba(0,0,0,0)",
          margin: { t: 38, b: 10, l: 10, r: 10 },
          height: 240,
        }, { responsive: true, displayModeBar: false });
      });
    } else {
      const div = document.createElement("div");
      div.className = "plotly-box";
      div.style.height = "300px";
      el.appendChild(div);
      const traces = (c.categories || []).map(cat => ({
        type: "bar",
        name: cat,
        x: (c.theories || []).map(th => th.theory),
        y: (c.theories || []).map(th => {
          const hit = th.breakdown.find(b => b.category === cat);
          return hit ? hit.experiments : 0;
        }),
        marker: { color: catColor[cat] },
      }));
      Plotly.newPlot(div, traces, {
        font: PLOTLY_FONT,
        barmode: "group",
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        legend: { orientation: "h", y: -0.22 },
        yaxis: { title: "Experiments", gridcolor: "rgba(15,17,23,0.06)" },
        margin: { t: 18, b: 64, l: 48, r: 16 },
        height: 300,
      }, PLOTLY_CONFIG);
    }
    return;
  }

  // 6. Trends Over Time — exact ContrastFront AcrossTheYears.jsx (Plotly scatter lines+markers)
  if (c.type === "multi_line" || c.type === "year_trend") {
    const div = document.createElement("div");
    div.className = "plotly-box";
    div.style.height = "320px";
    el.appendChild(div);
    const traces = c.type === "multi_line"
      ? (c.series || []).map((s, idx) => ({
          type: "scatter",
          mode: "lines+markers",
          name: `${s.name} (${s.total})`,
          x: c.years,
          y: entry.cumulativeMode ? s.cumulative : s.annual,
          line: { width: 2.5, color: SERIES_COLORS[idx % SERIES_COLORS.length] },
          marker: { size: 5 },
        }))
      : [{
          type: "bar",
          x: (c.items || []).map(i => i.label),
          y: (c.items || []).map(i => i.experiments),
          marker: { color: "#58ACB5" },
          hovertemplate: "%{x}: %{y} experiments<extra></extra>",
        }];
    Plotly.newPlot(div, traces, {
      font: PLOTLY_FONT,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      legend: { orientation: "h", x: 0.5, xanchor: "center", y: 1.15 },
      xaxis: { title: "Year", gridcolor: "rgba(15,17,23,0.05)" },
      yaxis: { title: entry.cumulativeMode ? "Cumulative experiments" : "Experiments", gridcolor: "rgba(15,17,23,0.06)" },
      margin: { t: 44, b: 44, l: 54, r: 18 },
      height: 320,
    }, PLOTLY_CONFIG);
    return;
  }

  // 7. Timings (ms) & Frequencies (Hz) — exact ContrastFront Timings.jsx / Frequencies.jsx Plotly scatter intervals
  if (c.type === "interval_range") {
    const groups = [...(c.groups || [])].reverse();
    const unit = c.unit || "ms";
    const h = Math.max(260, groups.length * 36 + 70);
    const div = document.createElement("div");
    div.className = "plotly-box";
    div.style.height = h + "px";
    el.appendChild(div);
    const traces = [];
    groups.forEach((g, idx) => {
      const col = SERIES_COLORS[(groups.length - 1 - idx) % SERIES_COLORS.length];
      // Min-max span whisker
      traces.push({
        type: "scatter",
        mode: "lines",
        x: [g.min, g.max],
        y: [g.label, g.label],
        line: { width: 2, color: "rgba(15,17,23,0.22)" },
        hoverinfo: "skip",
        showlegend: false,
      });
      // Median onset-offset interval bar (matching ConTraSt Timings/Frequencies scatter lines)
      traces.push({
        type: "scatter",
        mode: "lines+markers",
        x: [g.start_med, g.end_med],
        y: [g.label, g.label],
        line: { width: 7, color: col },
        marker: { size: 7, color: col, line: { color: "#fff", width: 1.2 } },
        hovertemplate: `<b>${escapeHtml(g.label)}</b><br>Median: ${g.start_med}–${g.end_med} ${unit}<br>Full span: ${g.min}–${g.max} ${unit}<br>${g.experiments} exp (${g.papers} papers)<extra></extra>`,
        showlegend: false,
      });
    });
    Plotly.newPlot(div, traces, {
      font: PLOTLY_FONT,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      xaxis: { title: unit === "ms" ? "Time window (ms)" : "Frequency band (Hz)", gridcolor: "rgba(15,17,23,0.06)" },
      yaxis: { automargin: true },
      margin: { t: 18, b: 44, l: 145, r: 24 },
      height: h,
    }, PLOTLY_CONFIG);
    return;
  }

  // 8. Consciousness World Map — exact ContrastFront WorldMap.jsx Plotly choropleth!
  if (c.type === "world_map") {
    if (!entry.mapMode) {
      const rev = [...(c.items || [])].reverse();
      const h = Math.max(280, rev.length * 28 + 60);
      const div = document.createElement("div");
      div.className = "plotly-box";
      div.style.height = h + "px";
      el.appendChild(div);
      Plotly.newPlot(div, [{
        type: "bar",
        orientation: "h",
        x: rev.map(i => i.experiments),
        y: rev.map(i => i.label),
        marker: { color: "#7458A0" },
        hovertemplate: "<b>%{y}</b>: %{x} experiments<extra></extra>",
      }], {
        font: PLOTLY_FONT,
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        xaxis: { side: "top", title: "Number of experiments", gridcolor: "rgba(15,17,23,0.06)" },
        yaxis: { automargin: true },
        margin: { t: 46, b: 16, l: 150, r: 20 },
        height: h,
      }, PLOTLY_CONFIG);
      return;
    }
    const pts = c.points || [];
    const div = document.createElement("div");
    div.className = "plotly-box";
    div.style.height = "380px";
    el.appendChild(div);
    Plotly.newPlot(div, [{
      type: "choropleth",
      locationmode: "country names",
      locations: pts.map(p => p.label === "Türkiye" ? "Turkey" : p.label),
      z: pts.map(p => p.experiments),
      text: pts.map(p => `${p.label}: ${p.experiments} experiments (${p.papers} papers)`),
      hoverinfo: "text",
      colorscale: [
        [0.0, "rgb(100, 56, 110)"],
        [0.25, "rgb(88, 58, 136)"],
        [0.5, "rgb(161, 113, 240)"],
        [0.75, "rgb(194, 123, 255)"],
        [1.0, "rgb(252, 208, 255)"],
      ],
      reversescale: true,
      zmin: 0,
      colorbar: { len: 0.55, orientation: "h", x: 0.5, y: -0.05, title: "# of experiments" },
    }], {
      font: PLOTLY_FONT,
      geo: {
        scope: "world",
        showframe: false,
        showcoastlines: true,
        showcountries: true,
        showland: true,
        showocean: true,
        oceancolor: "#eef6fc",
        landcolor: "#f1f5f9",
        countrycolor: "#ffffff",
        coastlinecolor: "#cbd5e1",
        projection: { type: "equirectangular" },
      },
      paper_bgcolor: "rgba(0,0,0,0)",
      margin: { t: 6, b: 36, l: 6, r: 6 },
      height: 380,
    }, PLOTLY_CONFIG);
    return;
  }
}

function toggleChartOpt(cid, prop) {
  const entry = chartRegistry[cid];
  if (!entry) return;
  entry[prop] = !entry[prop];
  const track = document.getElementById(cid + "_" + prop);
  if (track) track.classList.toggle("on", entry[prop]);
  mountPlotlyChart(cid);
}

function renderEvidenceAccordion(traces, elapsed) {
  if (!traces || !traces.length) return "";
  const aid = "ev_" + (++chartSeq);
  const rows = traces.map((t, idx) => {
    const chips = Object.entries(t.arguments || {})
      .map(([k, v]) => `<span class="ev-chip">${escapeHtml(k)}: ${escapeHtml(String(v))}</span>`)
      .join("");
    const notes = ((t.result && t.result.boundary_notes) || [])
      .map(n => `<div class="ev-note">${escapeHtml(n)}</div>`).join("");
    const dois = ((t.result && t.result.matching_dois) || []).slice(0, 8);
    const doiHtml = dois.length
      ? `<div class="ev-dois">DOIs: ${dois.map(d => `<a href="https://doi.org/${encodeURIComponent(d)}" target="_blank">${escapeHtml(d)}</a>`).join(" · ")}</div>`
      : "";
    return `
      <div class="evidence-row" style="--i:${idx}">
        <div class="ev-head">
          <span class="ev-fn">${escapeHtml(t.name)}</span>
          <span class="ev-badge ${t.is_error ? 'err' : 'ok'}">${escapeHtml(t.summary || (t.is_error ? 'Retry' : 'OK'))}</span>
        </div>
        <div class="ev-chips">${chips || '<span class="ev-chip">all experiments</span>'}</div>
        ${notes}
        ${doiHtml}
        <details style="margin-top:6px;">
          <summary style="cursor:pointer;font-size:11.5px;color:var(--muted);">Raw JSON</summary>
          <pre class="raw-json">${escapeHtml(JSON.stringify(t.result, null, 2))}</pre>
        </details>
      </div>`;
  }).join("");

  return `
    <div class="evidence-acc" id="${aid}">
      <button class="evidence-trigger" type="button" onclick="document.getElementById('${aid}').classList.toggle('open')">
        <span>Evidence &amp; Tool Calls (${traces.length})${elapsed ? " · " + elapsed + "s" : ""}</span>
        <span class="evidence-chev">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="m6 9 6 6 6-6"/></svg>
        </span>
      </button>
      <div class="evidence-panel">
        <div class="evidence-panel-inner">
          <div class="evidence-list">${rows}</div>
        </div>
      </div>
    </div>`;
}

function createThinkingPill() {
  const el = document.createElement("div");
  el.className = "thinking-pill";
  el.innerHTML = `
    <span class="brain-spinner" aria-hidden="true">
      <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">
        <path d="M9.5 3A3.5 3.5 0 0 0 6 6.5a3.5 3.5 0 0 0-2 3.2A3.5 3.5 0 0 0 5.5 16a3.5 3.5 0 0 0 4 4.5V3Z"/>
        <path d="M14.5 3A3.5 3.5 0 0 1 18 6.5a3.5 3.5 0 0 1 2 3.2A3.5 3.5 0 0 1 18.5 16a3.5 3.5 0 0 1-4 4.5V3Z"/>
        <path d="M9.5 8.5c-1.2 0-2 .8-2 2"/>
        <path d="M14.5 8.5c1.2 0 2 .8 2 2"/>
      </svg>
    </span>
    <span class="thinking-label">Querying the ConTraSt database…</span>`;
  return el;
}

function askStarter(btn) {
  document.getElementById("input").value = btn.textContent.trim();
  sendMessage();
}

async function sendMessage() {
  if (busy) return;
  const input = document.getElementById("input");
  const text = input.value.trim();
  if (!text) return;

  document.body.classList.add("has-messages");
  input.value = "";
  input.style.height = "auto";
  busy = true;
  document.getElementById("send-btn").disabled = true;

  const box = document.getElementById("messages");
  const userWrap = document.createElement("div");
  userWrap.className = "msg user";
  userWrap.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
  box.appendChild(userWrap);

  const thinking = createThinkingPill();
  box.appendChild(thinking);
  box.scrollTop = box.scrollHeight;

  const labelEl = thinking.querySelector(".thinking-label");
  const ambientPhases = [
    "Querying the ConTraSt database…",
    "Going over matching experiments…",
    "Cross-checking papers & boundaries…",
  ];
  let phaseIdx = 0;
  const phaseTimer = setInterval(() => {
    phaseIdx = (phaseIdx + 1) % ambientPhases.length;
    if (labelEl) labelEl.textContent = ambientPhases[phaseIdx];
  }, 2600);

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: text }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const chunks = buf.split("\n\n");
      buf = chunks.pop();
      for (const chunk of chunks) {
        let ev = "message";
        let dataLine = "";
        for (const line of chunk.split("\n")) {
          if (line.startsWith("event:")) ev = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);
        if (ev === "status" && payload.label && labelEl) {
          labelEl.textContent = payload.label;
        } else if (ev === "tool" && payload.status_label && labelEl) {
          labelEl.textContent = payload.status_label;
        } else if (ev === "answer") {
          clearInterval(phaseTimer);
          thinking.remove();
          const wrap = document.createElement("div");
          wrap.className = "msg assistant";
          const heroHtml = renderHeroCard(payload.hero);
          const chartHtml = renderChartCard(payload.chart);
          const proseHtml = payload.answer ? `<div class="prose-card">${renderMarkdown(payload.answer)}</div>` : "";
          const evHtml = renderEvidenceAccordion(payload.tool_traces, payload.elapsed_s);
          wrap.innerHTML = `<div class="assistant-stack">${heroHtml}${chartHtml}${proseHtml}${evHtml}</div>`;
          box.appendChild(wrap);
          wrap.querySelectorAll("[data-plotly-cid]").forEach(node => mountPlotlyChart(node.getAttribute("data-plotly-cid")));
          box.scrollTop = box.scrollHeight;
        } else if (ev === "error") {
          clearInterval(phaseTimer);
          thinking.remove();
          const wrap = document.createElement("div");
          wrap.className = "msg assistant";
          wrap.innerHTML = `<div class="prose-card" style="color:#b91c1c;border-color:rgba(239,68,68,0.25);">Error: ${escapeHtml(payload.error)}</div>`;
          box.appendChild(wrap);
        }
      }
    }
  } catch (err) {
    clearInterval(phaseTimer);
    thinking.remove();
    const wrap = document.createElement("div");
    wrap.className = "msg assistant";
    wrap.innerHTML = `<div class="prose-card" style="color:#b91c1c;">Connection error: ${escapeHtml(err.message)}</div>`;
    box.appendChild(wrap);
  } finally {
    clearInterval(phaseTimer);
    busy = false;
    document.getElementById("send-btn").disabled = false;
    input.focus();
  }
}

async function resetChat() {
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
  document.getElementById("messages").innerHTML = "";
  document.body.classList.remove("has-messages");
  switchTab("chat");
  document.getElementById("input").focus();
}

function exportTranscript() {
  window.location.href = `/api/transcript?session_id=${encodeURIComponent(sessionId)}`;
}

async function loadEvalReport() {
  const container = document.getElementById("eval-scroll");
  const res = await fetch("/api/eval");
  if (!res.ok) {
    container.innerHTML = `
      <div class="hero-card">
        <div class="hero-lead" style="font-size:18px;">No benchmark report saved yet</div>
        <div style="font-size:13.5px;color:var(--muted);">Run <code>python3 eval/benchmark.py --provider ollama --model ministral-3:8b</code> to populate this scorecard.</div>
      </div>`;
    return;
  }
  const rep = await res.json();
  const m = rep.metrics;
  const pct = x => (x * 100).toFixed(1) + "%";
  const badge = ok => `<span class="ev-badge ${ok ? 'ok' : 'err'}">${ok ? 'PASS' : 'FAIL'}</span>`;

  const rows = rep.cases.map(c => {
    const fails = Object.entries(c.metrics)
      .filter(([, v]) => !v.passed)
      .map(([k, v]) => `<div><strong>${escapeHtml(k)}:</strong> ${escapeHtml(v.detail)}</div>`)
      .join("");
    return `
      <tr>
        <td><strong>${escapeHtml(c.case_id)}</strong><div style="font-size:11.5px;color:var(--muted);">${escapeHtml(c.category)}</div></td>
        <td>
          <div>${escapeHtml(c.description)}</div>
          ${fails ? `<div style="margin-top:4px;font-size:12px;color:#b91c1c;">${fails}</div>` : ""}
          <details style="margin-top:4px;">
            <summary style="cursor:pointer;font-size:11.5px;color:var(--muted);">Inspect answer (${c.elapsed_s}s)</summary>
            <div style="margin-top:6px;padding:8px 10px;background:rgba(15,17,23,0.03);border-radius:8px;font-size:12.5px;">
              <div><strong>Prompt:</strong> ${c.prompts.map(escapeHtml).join(" → ")}</div>
              <div style="margin-top:6px;">${renderMarkdown((c.answers || []).join("\n\n"))}</div>
            </div>
          </details>
        </td>
        <td>${badge(c.metrics.tool_accuracy.passed)}</td>
        <td>${badge(c.metrics.count_accuracy.passed)}</td>
        <td>${badge(c.metrics.prose_faithfulness.passed)}</td>
        <td>${badge(c.metrics.scientific_judgment.passed)}</td>
      </tr>`;
  }).join("");

  container.innerHTML = `
    <div style="display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:14px;">
      <h2 style="margin:0;font-size:18px;letter-spacing:-0.02em;">Benchmark Scorecard — ${escapeHtml(rep.model_label)}</h2>
      <span style="font-size:12.5px;color:var(--muted);">Snapshot ${escapeHtml(rep.snapshot_date)} · ${rep.total_elapsed_s}s</span>
    </div>
    <div class="metric-grid">
      <div class="metric-card"><div class="label">Overall (all 4 pass)</div><div class="val">${pct(rep.overall_rate)}</div><div class="sub">${rep.overall_passed} / ${rep.total_cases} cases</div></div>
      <div class="metric-card"><div class="label">1. Tool Accuracy</div><div class="val">${pct(m.tool_accuracy.rate)}</div><div class="sub">${m.tool_accuracy.passed} / ${m.tool_accuracy.total}</div></div>
      <div class="metric-card"><div class="label">2. Count Accuracy</div><div class="val">${pct(m.count_accuracy.rate)}</div><div class="sub">${m.count_accuracy.passed} / ${m.count_accuracy.total}</div></div>
      <div class="metric-card"><div class="label">3. Prose Faithfulness</div><div class="val">${pct(m.prose_faithfulness.rate)}</div><div class="sub">${m.prose_faithfulness.passed} / ${m.prose_faithfulness.total}</div></div>
      <div class="metric-card"><div class="label">4. Scientific Judgment</div><div class="val">${pct(m.scientific_judgment.rate)}</div><div class="sub">${m.scientific_judgment.passed} / ${m.scientific_judgment.total}</div></div>
    </div>
    <table class="eval-table">
      <thead><tr><th>Case</th><th>Question &amp; Diagnostics</th><th>Tool</th><th>Count</th><th>Faithful</th><th>Judgment</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

const textarea = document.getElementById("input");
textarea.addEventListener("input", () => {
  textarea.style.height = "auto";
  textarea.style.height = Math.min(150, textarea.scrollHeight) + "px";
});
textarea.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
init();
</script>
</body>
</html>
"""


class WebAppState:
    def __init__(self, db: ContrastDB, llm: LLMClient, provider: str, eval_report_path: Path = DEFAULT_EVAL_REPORT):
        self.db = db
        self.llm = llm
        self.provider = provider
        self.eval_report_path = eval_report_path
        self._sessions: dict[str, tuple[ResearchAssistant, threading.Lock]] = {}
        self._global_lock = threading.Lock()

    def get_session(self, session_id: str) -> tuple[ResearchAssistant, threading.Lock]:
        with self._global_lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = (ResearchAssistant(self.db, self.llm), threading.Lock())
            return self._sessions[session_id]

    def reset_session(self, session_id: str) -> None:
        with self._global_lock:
            if session_id in self._sessions:
                asst, lock = self._sessions[session_id]
                with lock:
                    asst.reset()


def make_handler(state: WebAppState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/assets/icon.svg" and ICON_PATH.exists():
                raw = ICON_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/assets/contra_mark.png" and CONTRA_MARK_PATH.exists():
                raw = CONTRA_MARK_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/assets/contrast_logo.png" and CONTRAST_LOGO_PATH.exists():
                raw = CONTRAST_LOGO_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/info":
                self._send_json(
                    {
                        "name": "Contra",
                        "provider": state.provider,
                        "model": state.llm.model,
                        "snapshot": state.db.get_snapshot_info(),
                        "has_eval_report": state.eval_report_path.exists(),
                    }
                )
                return

            if path == "/api/eval":
                if not state.eval_report_path.exists():
                    self._send_json({"error": "No benchmark report found."}, status=404)
                    return
                raw = state.eval_report_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/transcript":
                qs = urllib.parse.parse_qs(parsed.query)
                sid = (qs.get("session_id") or ["default"])[0]
                asst, lock = state.get_session(sid)
                with lock:
                    out = {
                        "name": "Contra",
                        "model": state.llm.model,
                        "provider": state.provider,
                        "snapshot": state.db.get_snapshot_info(),
                        "turns": [t.to_dict() for t in asst.turns],
                    }
                self._send_json(
                    out,
                    extra_headers={"Content-Disposition": f'attachment; filename="contra_transcript_{sid}.json"'},
                )
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if parsed.path == "/api/reset":
                sid = str(body.get("session_id") or "default")
                state.reset_session(sid)
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/chat":
                sid = str(body.get("session_id") or "default")
                message = str(body.get("message") or "").strip()
                if not message:
                    self._send_json({"error": "Empty message"}, status=400)
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def send_sse(event: str, data: dict[str, Any]) -> None:
                    chunk = f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()

                asst, lock = state.get_session(sid)
                t0 = time.monotonic()
                try:
                    send_sse("status", {"label": "Querying the ConTraSt database…"})
                    with lock:
                        def _on_tool(tr: ToolTrace) -> None:
                            send_sse(
                                "tool",
                                {
                                    "name": tr.name,
                                    "status_label": _TOOL_STATUS_COPY.get(tr.name, "Synthesizing the evidence…"),
                                    "is_error": tr.is_error,
                                    "summary": _summarize_trace(tr),
                                },
                            )
                            send_sse("status", {"label": "Synthesizing the evidence…"})

                        turn = asst.ask(message, on_tool_call=_on_tool)
                    visual = build_visual_payload(state.db, turn.tool_traces)
                    elapsed = round(time.monotonic() - t0, 2)
                    send_sse(
                        "answer",
                        {
                            "answer": turn.answer,
                            "hero": visual["hero"],
                            "chart": visual["chart"],
                            "rounds": turn.rounds,
                            "elapsed_s": elapsed,
                            "tool_traces": [
                                {
                                    "name": tr.name,
                                    "arguments": tr.arguments,
                                    "is_error": tr.is_error,
                                    "summary": _summarize_trace(tr),
                                    "result": tr.result,
                                }
                                for tr in turn.tool_traces
                            ],
                        },
                    )
                except Exception as exc:
                    send_sse("error", {"error": f"{type(exc).__name__}: {exc}"})
                return

            self._send_json({"error": "Not found"}, status=404)

    return Handler


def _bind_server(host: str, port: int, handler: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, int]:
    """Bind to `port`, automatically advancing to the next free port if busy."""
    if port == 0:
        server = ThreadingHTTPServer((host, 0), handler)
        return server, server.server_address[1]
    for candidate in range(port, port + 25):
        try:
            server = ThreadingHTTPServer((host, candidate), handler)
            return server, candidate
        except OSError as exc:
            if exc.errno in (48, 98):  # EADDRINUSE on macOS / Linux
                continue
            raise
    server = ThreadingHTTPServer((host, 0), handler)
    return server, server.server_address[1]


def run_web_server(
    db: ContrastDB,
    llm: LLMClient,
    *,
    provider: str,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    eval_report_path: Path = DEFAULT_EVAL_REPORT,
) -> None:
    state = WebAppState(db, llm, provider=provider, eval_report_path=eval_report_path)
    server, actual_port = _bind_server(host, port, make_handler(state))
    url = f"http://{host}:{actual_port}"
    if actual_port != port:
        print(f"Port {port} is already in use; bound to {actual_port} instead.")
    print(f"Contra Web UI ({provider}:{llm.model}, snapshot {db.snapshot_date})")
    print(f"Serving at {url}  (Press Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server.")
    finally:
        server.server_close()
