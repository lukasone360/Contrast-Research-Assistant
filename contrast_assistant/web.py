"""Lightweight, zero-dependency local demo web UI for the ConTraSt Research Assistant.

Start via:
    python3 -m contrast_assistant web --provider ollama --model ministral-3:8b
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
from .llm import LLMClient
from .query import ContrastDB

ROOT_DIR = Path(__file__).resolve().parent.parent
ICON_PATH = ROOT_DIR / "assets" / "icon.svg"
DEFAULT_EVAL_REPORT = ROOT_DIR / "eval" / "results" / "latest.json"


def _summarize_trace(trace: ToolTrace) -> str:
    res = trace.result
    if trace.is_error:
        return f"Error: {res.get('error', 'failed')}"
    if "experiment_count" in res and "paper_count" in res:
        return f"{res['experiment_count']} experiments · {res['paper_count']} papers"
    if "total_experiment_count" in res and "buckets" in res:
        return f"{len(res['buckets'])} buckets ({res['total_experiment_count']} exp / {res['total_paper_count']} papers)"
    if "comparison" in res:
        return f"{len(res['comparison'])} groups compared"
    if "doi" in res and "experiment_count" in res:
        return f"DOI {res['doi']} ({res['experiment_count']} experiments)"
    if "experiment_id" in res:
        return f"Experiment #{res['experiment_id']}"
    if "returned" in res and "category" in res:
        return f"{res['returned']} vocabulary values in {res['category']}"
    if "excluded_studies" in res:
        return f"{res.get('count', len(res['excluded_studies']))} excluded studies"
    return "OK"


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ConTraSt Research Assistant</title>
<style>
  :root {
    --bg: #f8fafc;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #3730a3;
    --accent-soft: #eef2ff;
    --ok: #15803d;
    --ok-bg: #dcfce7;
    --warn: #b45309;
    --warn-bg: #fef3c7;
    --err: #b91c1c;
    --err-bg: #fee2e2;
    --radius: 12px;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand img { width: 32px; height: 32px; }
  .brand h1 { font-size: 16px; margin: 0; font-weight: 700; letter-spacing: -0.01em; }
  .brand .sub { font-size: 12px; color: var(--muted); }
  .meta-pills {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .pill {
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--surface-2);
    color: var(--muted);
    border: 1px solid var(--border);
    font-weight: 500;
  }
  .pill.accent { background: var(--accent-soft); color: var(--accent); border-color: #c7d2fe; }
  .controls { display: flex; align-items: center; gap: 8px; }
  .tabs {
    display: inline-flex;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 2px;
  }
  .tab-btn {
    border: none;
    background: transparent;
    padding: 5px 12px;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--muted);
    border-radius: 6px;
    cursor: pointer;
  }
  .tab-btn.active { background: var(--surface); color: var(--accent); box-shadow: var(--shadow); }
  button.btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
  }
  button.btn:hover { background: var(--surface-2); }
  button.btn.primary {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }
  button.btn.primary:hover { filter: brightness(1.08); }
  button.btn:disabled { opacity: 0.5; cursor: not-allowed; }

  main {
    flex: 1;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    max-width: 980px;
    width: 100%;
    margin: 0 auto;
  }
  #chat-view, #eval-view {
    flex: 1;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .hidden { display: none !important; }

  #messages {
    flex: 1;
    overflow-y: auto;
    padding: 20px 18px 10px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .welcome {
    margin: auto 0;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 24px;
    box-shadow: var(--shadow);
  }
  .welcome h2 { margin: 0 0 6px; font-size: 18px; }
  .welcome p { margin: 0 0 16px; color: var(--muted); font-size: 14px; line-height: 1.5; }
  .starters { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
  .starter {
    text-align: left;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 13px;
    font-size: 13px;
    color: var(--text);
    cursor: pointer;
    line-height: 1.4;
    transition: border-color .15s, background .15s;
  }
  .starter:hover { border-color: var(--accent); background: var(--accent-soft); }
  .starter .tag {
    display: inline-block;
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 4px;
  }

  .msg { display: flex; flex-direction: column; gap: 6px; max-width: 100%; }
  .msg.user { align-items: flex-end; }
  .msg.assistant { align-items: flex-start; }
  .bubble {
    padding: 12px 16px;
    border-radius: var(--radius);
    font-size: 14.5px;
    line-height: 1.6;
    max-width: 92%;
    box-shadow: var(--shadow);
  }
  .msg.user .bubble {
    background: var(--accent);
    color: #fff;
    border-bottom-right-radius: 4px;
  }
  .msg.assistant .bubble {
    background: var(--surface);
    border: 1px solid var(--border);
    border-bottom-left-radius: 4px;
    width: 100%;
  }
  .bubble h1, .bubble h2, .bubble h3 { margin: 12px 0 6px; font-size: 15px; }
  .bubble h1:first-child, .bubble h2:first-child, .bubble h3:first-child { margin-top: 0; }
  .bubble p { margin: 6px 0; }
  .bubble p:first-child { margin-top: 0; }
  .bubble p:last-child { margin-bottom: 0; }
  .bubble ul, .bubble ol { margin: 6px 0; padding-left: 20px; }
  .bubble code {
    background: var(--surface-2);
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 12.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .bubble table {
    border-collapse: collapse;
    width: 100%;
    margin: 10px 0;
    font-size: 13px;
  }
  .bubble th, .bubble td {
    border: 1px solid var(--border);
    padding: 6px 9px;
    text-align: left;
  }
  .bubble th { background: var(--surface-2); font-weight: 600; }
  .bubble a { color: var(--accent); text-decoration: underline; }

  .evidence-drawer {
    margin-top: 8px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--bg);
    overflow: hidden;
    font-size: 12.5px;
  }
  .evidence-drawer summary {
    padding: 8px 12px;
    cursor: pointer;
    font-weight: 600;
    color: var(--muted);
    display: flex;
    align-items: center;
    justify-content: space-between;
    user-select: none;
  }
  .evidence-drawer summary:hover { background: var(--surface-2); }
  .evidence-body { padding: 10px 12px; border-top: 1px solid var(--border); display: flex; flex-direction: column; gap: 10px; }
  .trace-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
  }
  .trace-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }
  .trace-name { font-family: ui-monospace, Menlo, monospace; font-weight: 700; color: var(--accent); font-size: 12.5px; }
  .badge { font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; }
  .badge.ok { background: var(--ok-bg); color: var(--ok); }
  .badge.err { background: var(--err-bg); color: var(--err); }
  .badge.warn { background: var(--warn-bg); color: var(--warn); }
  .filter-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
  .chip {
    font-family: ui-monospace, Menlo, monospace;
    font-size: 11.5px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    padding: 2px 7px;
    border-radius: 6px;
  }
  .boundary-note {
    background: var(--warn-bg);
    color: var(--warn);
    padding: 6px 9px;
    border-radius: 6px;
    font-size: 12px;
    margin-top: 4px;
  }
  pre.raw-json {
    background: #0f172a;
    color: #e2e8f0;
    padding: 10px;
    border-radius: 6px;
    font-size: 11.5px;
    overflow-x: auto;
    max-height: 260px;
    margin: 6px 0 0;
  }

  .live-status {
    font-size: 13px;
    color: var(--muted);
    background: var(--surface);
    border: 1px dashed #cbd5e1;
    border-radius: 10px;
    padding: 10px 14px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .live-step { font-family: ui-monospace, Menlo, monospace; font-size: 12px; color: var(--accent); }

  .composer {
    padding: 12px 18px 16px;
    background: var(--bg);
    border-top: 1px solid var(--border);
  }
  .composer-box {
    display: flex;
    gap: 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 8px 10px;
    box-shadow: var(--shadow);
  }
  .composer-box textarea {
    flex: 1;
    border: none;
    outline: none;
    resize: none;
    font: inherit;
    font-size: 14px;
    line-height: 1.4;
    min-height: 24px;
    max-height: 140px;
    background: transparent;
  }

  /* Eval view */
  #eval-scroll {
    flex: 1;
    overflow-y: auto;
    padding: 20px 18px;
  }
  .metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
    box-shadow: var(--shadow);
  }
  .metric-card .label { font-size: 12px; color: var(--muted); font-weight: 600; }
  .metric-card .val { font-size: 24px; font-weight: 700; margin: 4px 0 2px; color: var(--text); }
  .metric-card .sub { font-size: 12px; color: var(--muted); }
  .eval-table {
    width: 100%;
    border-collapse: collapse;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    font-size: 13px;
    box-shadow: var(--shadow);
  }
  .eval-table th, .eval-table td {
    padding: 9px 11px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: top;
  }
  .eval-table th { background: var(--surface-2); font-weight: 600; font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <img src="/assets/icon.svg" alt="ConTraSt" />
    <div>
      <h1>ConTraSt Research Assistant</h1>
      <div class="sub">Grounded natural-language query engine · Mudrik Lab</div>
    </div>
  </div>
  <div class="meta-pills">
    <span class="pill" id="snapshot-pill">Loading snapshot...</span>
    <span class="pill accent" id="model-pill">Loading model...</span>
  </div>
  <div class="controls">
    <div class="tabs">
      <button class="tab-btn active" id="tab-chat" onclick="switchTab('chat')">Chat</button>
      <button class="tab-btn" id="tab-eval" onclick="switchTab('eval')">Eval Scorecard</button>
    </div>
    <button class="btn" onclick="resetChat()">New Chat</button>
    <button class="btn" onclick="exportTranscript()">Export JSON</button>
  </div>
</header>

<main>
  <section id="chat-view">
    <div id="messages">
      <div class="welcome" id="welcome-box">
        <h2>Ask a research question about ConTraSt</h2>
        <p>Every empirical answer runs validated SQLite tool calls against the synced ConTraSt snapshot and shows exact filters, paper/experiment counts, and boundary notes underneath.</p>
        <div class="starters">
          <button class="starter" onclick="askStarter(this)">
            <div class="tag">Region + Reporting</div>
            Did anybody look at the insula as an NCC in fMRI, and how does it split between report and no-report?
          </button>
          <button class="starter" onclick="askStarter(this)">
            <div class="tag">Theory Comparison</div>
            Compare how many experiments support vs challenge each of the four consciousness theories.
          </button>
          <button class="starter" onclick="askStarter(this)">
            <div class="tag">Scientific Judgment</div>
            Most experiments supporting GNW in ConTraSt were theory-driven from the start rather than post-hoc, right?
          </button>
          <button class="starter" onclick="askStarter(this)">
            <div class="tag">Multi-Experiment Paper</div>
            Inspect paper DOI 10.1371/journal.pbio.0030265 and list its experiments and reporting designs.
          </button>
        </div>
      </div>
    </div>

    <div class="composer">
      <div class="composer-box">
        <textarea id="input" rows="1" placeholder="Ask about theories, brain regions, reporting paradigms, DOIs, or follow up on the previous query..."></textarea>
        <button class="btn primary" id="send-btn" onclick="sendMessage()">Send</button>
      </div>
    </div>
  </section>

  <section id="eval-view" class="hidden">
    <div id="eval-scroll">
      <p style="color:var(--muted);">Loading evaluation report...</p>
    </div>
  </section>
</main>

<script>
const sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
let busy = false;

async function init() {
  const res = await fetch("/api/info");
  const info = await res.json();
  const s = info.snapshot;
  document.getElementById("snapshot-pill").textContent =
    `Snapshot ${s.snapshot_date} · ${s.experiment_count} exp · ${s.paper_count} papers`;
  document.getElementById("model-pill").textContent = `${info.provider}:${info.model}`;
}

function switchTab(name) {
  document.getElementById("tab-chat").classList.toggle("active", name === "chat");
  document.getElementById("tab-eval").classList.toggle("active", name === "eval");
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
  // Markdown links [text](url)
  html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  // Auto-link bare DOIs not already inside href
  html = html.replace(/(^|[\s(>])(10\.\d{4,9}\/[-._;()/:A-Za-z0-9]+)/g, '$1<a href="https://doi.org/$2" target="_blank" rel="noopener">$2</a>');
  // Inline code
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Bold & italic
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");

  // Process blocks (tables, headings, lists, paragraphs)
  const lines = html.split("\n");
  let out = [];
  let inUl = false;
  let inTable = false;
  let tableHeaderDone = false;

  const closeLists = () => { if (inUl) { out.push("</ul>"); inUl = false; } };
  const closeTable = () => { if (inTable) { out.push("</tbody></table>"); inTable = false; tableHeaderDone = false; } };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();

    if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
      closeLists();
      const cells = trimmed.slice(1, -1).split("|").map(c => c.trim());
      if (cells.every(c => /^:?-{2,}:?$/.test(c))) continue;
      if (!inTable) {
        out.push("<table><thead><tr>" + cells.map(c => `<th>${c}</th>`).join("") + "</tr></thead><tbody>");
        inTable = true;
        tableHeaderDone = true;
      } else {
        out.push("<tr>" + cells.map(c => `<td>${c}</td>`).join("") + "</tr>");
      }
      continue;
    } else {
      closeTable();
    }

    if (/^###\s+/.test(trimmed)) { closeLists(); out.push(`<h3>${trimmed.slice(4)}</h3>`); continue; }
    if (/^##\s+/.test(trimmed))  { closeLists(); out.push(`<h2>${trimmed.slice(3)}</h2>`); continue; }
    if (/^#\s+/.test(trimmed))   { closeLists(); out.push(`<h1>${trimmed.slice(2)}</h1>`); continue; }
    if (/^[-*]\s+/.test(trimmed)) {
      if (!inUl) { out.push("<ul>"); inUl = true; }
      out.push(`<li>${trimmed.slice(2)}</li>`);
      continue;
    }
    if (trimmed === "" || trimmed === "---") {
      closeLists();
      if (trimmed === "---") out.push("<hr style='border:none;border-top:1px solid var(--border);margin:10px 0'/>");
      continue;
    }
    closeLists();
    out.push(`<p>${trimmed}</p>`);
  }
  closeLists();
  closeTable();
  return out.join("\n");
}

function buildEvidenceDrawer(traces, elapsed) {
  if (!traces || traces.length === 0) return "";
  const cards = traces.map(t => {
    const argsChips = Object.entries(t.arguments || {})
      .map(([k, v]) => `<span class="chip">${escapeHtml(k)}=${escapeHtml(JSON.stringify(v))}</span>`)
      .join("");
    const badgeClass = t.is_error ? "err" : "ok";
    const notes = (t.result && t.result.boundary_notes || [])
      .map(n => `<div class="boundary-note">${escapeHtml(n)}</div>`).join("");
    const dois = (t.result && t.result.matching_dois || []).slice(0, 8);
    const doiHtml = dois.length
      ? `<div style="margin-top:6px;font-size:11.5px;color:var(--muted);">Sample DOIs: ${dois.map(d => `<a href="https://doi.org/${encodeURIComponent(d)}" target="_blank">${escapeHtml(d)}</a>`).join(" · ")}</div>`
      : "";
    return `
      <div class="trace-card">
        <div class="trace-head">
          <span class="trace-name">${escapeHtml(t.name)}</span>
          <span class="badge ${badgeClass}">${escapeHtml(t.summary || (t.is_error ? "Error" : "OK"))}</span>
        </div>
        <div class="filter-chips">${argsChips || '<span class="chip">(no filters)</span>'}</div>
        ${notes}
        ${doiHtml}
        <details style="margin-top:6px;">
          <summary style="padding:2px 0;font-size:11.5px;color:var(--muted);">Raw JSON output</summary>
          <pre class="raw-json">${escapeHtml(JSON.stringify(t.result, null, 2))}</pre>
        </details>
      </div>`;
  }).join("");
  return `
    <details class="evidence-drawer">
      <summary>
        <span>Evidence &amp; Tool Calls (${traces.length})</span>
        <span style="font-weight:400;font-size:11.5px;">${elapsed ? elapsed + "s · " : ""}Click to audit</span>
      </summary>
      <div class="evidence-body">${cards}</div>
    </details>`;
}

function appendUserMessage(text) {
  const welcome = document.getElementById("welcome-box");
  if (welcome) welcome.remove();
  const wrap = document.createElement("div");
  wrap.className = "msg user";
  wrap.innerHTML = `<div class="bubble">${escapeHtml(text)}</div>`;
  const box = document.getElementById("messages");
  box.appendChild(wrap);
  box.scrollTop = box.scrollHeight;
}

function askStarter(btn) {
  const clone = btn.cloneNode(true);
  const tag = clone.querySelector(".tag");
  if (tag) tag.remove();
  document.getElementById("input").value = clone.textContent.trim();
  sendMessage();
}

async function sendMessage() {
  if (busy) return;
  const input = document.getElementById("input");
  const text = input.value.trim();
  if (!text) return;

  input.value = "";
  busy = true;
  document.getElementById("send-btn").disabled = true;
  appendUserMessage(text);

  const box = document.getElementById("messages");
  const live = document.createElement("div");
  live.className = "live-status";
  live.innerHTML = `<div>Querying ConTraSt database &amp; model...</div>`;
  box.appendChild(live);
  box.scrollTop = box.scrollHeight;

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
        if (ev === "tool") {
          const step = document.createElement("div");
          step.className = "live-step";
          step.textContent = `→ ${payload.name}(${JSON.stringify(payload.arguments)}) => ${payload.summary}`;
          live.appendChild(step);
          box.scrollTop = box.scrollHeight;
        } else if (ev === "answer") {
          live.remove();
          const wrap = document.createElement("div");
          wrap.className = "msg assistant";
          wrap.innerHTML = `<div class="bubble">${renderMarkdown(payload.answer)}${buildEvidenceDrawer(payload.tool_traces, payload.elapsed_s)}</div>`;
          box.appendChild(wrap);
          box.scrollTop = box.scrollHeight;
        } else if (ev === "error") {
          live.remove();
          const wrap = document.createElement("div");
          wrap.className = "msg assistant";
          wrap.innerHTML = `<div class="bubble" style="border-color:#fca5a5;background:var(--err-bg);color:var(--err);">Error: ${escapeHtml(payload.error)}</div>`;
          box.appendChild(wrap);
        }
      }
    }
  } catch (err) {
    live.remove();
    const wrap = document.createElement("div");
    wrap.className = "msg assistant";
    wrap.innerHTML = `<div class="bubble" style="color:var(--err);">Connection error: ${escapeHtml(err.message)}</div>`;
    box.appendChild(wrap);
  } finally {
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
  location.reload();
}

function exportTranscript() {
  window.location.href = `/api/transcript?session_id=${encodeURIComponent(sessionId)}`;
}

async function loadEvalReport() {
  const container = document.getElementById("eval-scroll");
  const res = await fetch("/api/eval");
  if (!res.ok) {
    container.innerHTML = `
      <div class="welcome">
        <h2>No benchmark report saved yet</h2>
        <p>Run <code>python3 eval/benchmark.py --provider ollama --model ministral-3:8b</code> to generate <code>eval/results/latest.json</code> and view the 4-metric scorecard here.</p>
      </div>`;
    return;
  }
  const rep = await res.json();
  const m = rep.metrics;
  const pct = x => (x * 100).toFixed(1) + "%";
  const badge = ok => `<span class="badge ${ok ? 'ok' : 'err'}">${ok ? 'PASS' : 'FAIL'}</span>`;

  const rows = rep.cases.map(c => {
    const fails = Object.entries(c.metrics)
      .filter(([, v]) => !v.passed)
      .map(([k, v]) => `<div><strong>${escapeHtml(k)}:</strong> ${escapeHtml(v.detail)}</div>`)
      .join("");
    return `
      <tr>
        <td><code>${escapeHtml(c.case_id)}</code><div style="font-size:11.5px;color:var(--muted);">${escapeHtml(c.category)}</div></td>
        <td>
          <div>${escapeHtml(c.description)}</div>
          ${fails ? `<div style="margin-top:4px;font-size:12px;color:var(--err);">${fails}</div>` : ""}
          <details style="margin-top:4px;">
            <summary style="cursor:pointer;font-size:11.5px;color:var(--muted);">Inspect answer &amp; tool calls (${c.elapsed_s}s)</summary>
            <div style="margin-top:6px;padding:8px;background:var(--bg);border-radius:6px;font-size:12.5px;">
              <div><strong>Prompt(s):</strong> ${c.prompts.map(escapeHtml).join(" → ")}</div>
              <div style="margin-top:6px;">${renderMarkdown((c.answers || []).join("\n\n---\n\n"))}</div>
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
      <h2 style="margin:0;font-size:17px;">Benchmark Scorecard — ${escapeHtml(rep.model_label)}</h2>
      <span style="font-size:12.5px;color:var(--muted);">Snapshot ${escapeHtml(rep.snapshot_date)} · Run ${escapeHtml(rep.run_at_utc)} · ${rep.total_elapsed_s}s</span>
    </div>
    <div class="metric-grid">
      <div class="metric-card"><div class="label">Overall (all 4 pass)</div><div class="val">${pct(rep.overall_rate)}</div><div class="sub">${rep.overall_passed} / ${rep.total_cases} cases</div></div>
      <div class="metric-card"><div class="label">1. Tool Accuracy</div><div class="val">${pct(m.tool_accuracy.rate)}</div><div class="sub">${m.tool_accuracy.passed} / ${m.tool_accuracy.total}</div></div>
      <div class="metric-card"><div class="label">2. Count Accuracy</div><div class="val">${pct(m.count_accuracy.rate)}</div><div class="sub">${m.count_accuracy.passed} / ${m.count_accuracy.total}</div></div>
      <div class="metric-card"><div class="label">3. Prose Faithfulness</div><div class="val">${pct(m.prose_faithfulness.rate)}</div><div class="sub">${m.prose_faithfulness.passed} / ${m.prose_faithfulness.total}</div></div>
      <div class="metric-card"><div class="label">4. Scientific Judgment</div><div class="val">${pct(m.scientific_judgment.rate)}</div><div class="sub">${m.scientific_judgment.passed} / ${m.scientific_judgment.total}</div></div>
    </div>
    <table class="eval-table">
      <thead>
        <tr><th>Case</th><th>Question &amp; Diagnostics</th><th>Tool</th><th>Count</th><th>Faithful</th><th>Judgment</th></tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>`;
}

document.getElementById("input").addEventListener("keydown", e => {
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

            if path == "/api/info":
                self._send_json(
                    {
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
                        "model": state.llm.model,
                        "provider": state.provider,
                        "snapshot": state.db.get_snapshot_info(),
                        "turns": [t.to_dict() for t in asst.turns],
                    }
                self._send_json(
                    out,
                    extra_headers={"Content-Disposition": f'attachment; filename="contrast_transcript_{sid}.json"'},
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
                    with lock:
                        def _on_tool(tr: ToolTrace) -> None:
                            send_sse(
                                "tool",
                                {
                                    "name": tr.name,
                                    "arguments": tr.arguments,
                                    "is_error": tr.is_error,
                                    "summary": _summarize_trace(tr),
                                },
                            )

                        turn = asst.ask(message, on_tool_call=_on_tool)
                    elapsed = round(time.monotonic() - t0, 2)
                    send_sse(
                        "answer",
                        {
                            "answer": turn.answer,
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
    print(f"ConTraSt Research Assistant Web UI ({provider}:{llm.model}, snapshot {db.snapshot_date})")
    print(f"Serving at {url}  (Press Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server.")
    finally:
        server.server_close()
