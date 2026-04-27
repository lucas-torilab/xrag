"""Chunk browser: generate a self-contained HTML viewer for chunks.json."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_chunk_review_html(chunks: list[dict[str, Any]], title: str = "Chunk Browser") -> str:
    """Render chunks as a self-contained interactive HTML browser.

    Args:
        chunks: Flat list of chunk dicts (any chunker).
        title: Page title / header label.

    Returns:
        Full HTML string — write to a .html file and open in a browser.
    """
    chunks_json = json.dumps(chunks, ensure_ascii=False)
    return _HTML_TEMPLATE.replace("__TITLE__", html.escape(title)).replace(
        "__CHUNKS_JSON__", chunks_json
    )


def load_chunks(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load chunks.json, flatten if dict-keyed, return (chunks, inferred_title).

    Args:
        path: Path to chunks.json.

    Returns:
        Tuple of (flat chunk list, title string).
    """
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        chunks = [c for v in raw.values() for c in v]
    else:
        chunks = raw

    doc_ids = list({c.get("doc_id", "") for c in chunks if c.get("doc_id")})
    strategies = list({c.get("chunk_strategy", "") for c in chunks if c.get("chunk_strategy")})
    label = " · ".join(filter(None, doc_ids[:2] + strategies[:1]))
    return chunks, label or path.stem


# ---------------------------------------------------------------------------
# HTML template — vanilla JS, zero external deps, fully self-contained
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>__TITLE__</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px;
  background:#f5f5f5;color:#1a1a1a;height:100vh;display:flex;flex-direction:column}

/* ── top bar ── */
#topbar{background:#1e1e2e;color:#cdd6f4;padding:8px 14px;display:flex;
  align-items:center;gap:12px;flex-shrink:0;flex-wrap:wrap}
#topbar h1{font-size:14px;font-weight:600;white-space:nowrap}
#topbar .stats{font-size:12px;opacity:.7;white-space:nowrap}
#search{flex:1;min-width:160px;max-width:300px;padding:4px 8px;border:1px solid #45475a;
  border-radius:4px;background:#313244;color:#cdd6f4;font-size:12px;outline:none}
#search::placeholder{color:#6c7086}
#search:focus{border-color:#89b4fa}
.filters{display:flex;gap:6px;flex-wrap:wrap}
.filter-btn{padding:3px 10px;border-radius:12px;border:1px solid transparent;
  font-size:11px;font-weight:600;cursor:pointer;opacity:.55;transition:opacity .15s}
.filter-btn.active{opacity:1}
.filter-btn.section{background:#3b4261;border-color:#7aa2f7;color:#7aa2f7}
.filter-btn.table  {background:#3d2e2e;border-color:#f7768e;color:#f7768e}
.filter-btn.text   {background:#2e3d2e;border-color:#9ece6a;color:#9ece6a}

/* ── main layout ── */
#main{display:flex;flex:1;overflow:hidden}

/* ── list panel ── */
#list-panel{width:340px;flex-shrink:0;background:#fff;border-right:1px solid #e0e0e0;
  display:flex;flex-direction:column;overflow:hidden}
#list-scroll{flex:1;overflow-y:auto}
.chunk-row{padding:8px 12px;border-bottom:1px solid #f0f0f0;cursor:pointer;
  display:flex;align-items:flex-start;gap:8px;transition:background .1s}
.chunk-row:hover{background:#f7f7f7}
.chunk-row.selected{background:#eff6ff;border-left:3px solid #3b82f6}
.chunk-row .idx{font-size:11px;color:#aaa;width:28px;flex-shrink:0;padding-top:1px;text-align:right}
.chunk-row .body{flex:1;min-width:0}
.chunk-row .heading{font-size:12px;font-weight:500;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis;color:#1a1a1a}
.chunk-row .meta{font-size:11px;color:#888;margin-top:2px;display:flex;gap:6px}
.badge{display:inline-block;padding:1px 6px;border-radius:3px;font-size:10px;
  font-weight:700;letter-spacing:.3px;flex-shrink:0;margin-top:1px}
.badge.section{background:#dbeafe;color:#1d4ed8}
.badge.table  {background:#fee2e2;color:#b91c1c}
.badge.text   {background:#dcfce7;color:#15803d}
.badge.unknown{background:#f3f4f6;color:#6b7280}
#list-count{padding:6px 12px;font-size:11px;color:#888;border-top:1px solid #e0e0e0;
  background:#fafafa;flex-shrink:0}

/* ── detail panel ── */
#detail-panel{flex:1;overflow-y:auto;padding:20px 24px;background:#fafafa}
#detail-panel.empty{display:flex;align-items:center;justify-content:center;color:#aaa;
  font-size:14px}

/* ── detail components ── */
.detail-header{margin-bottom:16px}
.detail-id{font-family:'SF Mono',Consolas,monospace;font-size:11px;color:#6b7280;
  margin-bottom:6px;word-break:break-all}
.detail-title{font-size:16px;font-weight:600;color:#1a1a1a;margin-bottom:4px}
.detail-meta-row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
.meta-chip{padding:2px 8px;border-radius:10px;font-size:11px;background:#f3f4f6;color:#374151}

.breadcrumb{display:flex;flex-wrap:wrap;gap:0;align-items:center;margin-bottom:16px;
  font-size:12px;background:#f0f4ff;border-radius:6px;padding:8px 12px;
  border:1px solid #dbeafe}
.breadcrumb span{color:#1d4ed8;font-weight:500}
.breadcrumb .sep{color:#93c5fd;margin:0 4px}

.section-label{font-size:11px;font-weight:700;letter-spacing:.6px;color:#6b7280;
  text-transform:uppercase;margin-bottom:6px}
.content-box{background:#fff;border:1px solid #e5e7eb;border-radius:6px;padding:14px;
  white-space:pre-wrap;font-size:13px;line-height:1.6;word-break:break-word;margin-bottom:20px}
.content-box.table-render{overflow-x:auto;padding:0}
.content-box.table-render table{border-collapse:collapse;font-size:12px;width:100%}
.content-box.table-render td,.content-box.table-render th{
  border:1px solid #e5e7eb;padding:5px 10px;text-align:left;vertical-align:top}
.content-box.table-render tr:nth-child(even){background:#f9fafb}
.content-box.table-render tr:first-child td{background:#f3f4f6;font-weight:600}

.pre-post{font-size:12px;color:#6b7280;background:#f9fafb;border:1px solid #e5e7eb;
  border-radius:6px;padding:10px 12px;white-space:pre-wrap;word-break:break-word;
  margin-bottom:16px}

.enrich-box{background:#fffbeb;border:1px solid #fde68a;border-radius:6px;
  padding:10px 12px;font-size:12px;line-height:1.55;color:#78350f;
  margin-bottom:16px;word-break:break-word}
.enrich-box ul{padding-left:18px;margin:0}
.enrich-box li{margin-bottom:3px}
.enrich-box .kw{display:inline-block;background:#fef3c7;border:1px solid #fde68a;
  border-radius:3px;padding:1px 6px;margin:2px 4px 2px 0;font-size:11px}
.section-label.enrich{color:#b45309}

.meta-table{width:100%;border-collapse:collapse;font-size:12px;margin-bottom:20px}
.meta-table td{padding:5px 10px;border:1px solid #e5e7eb;vertical-align:top;
  word-break:break-all}
.meta-table td:first-child{background:#f9fafb;font-weight:600;white-space:nowrap;
  color:#374151;width:140px}

kbd{background:#f3f4f6;border:1px solid #d1d5db;border-radius:3px;padding:1px 5px;
  font-size:11px;font-family:monospace}
</style>
</head>
<body>

<div id="topbar">
  <h1>__TITLE__</h1>
  <span class="stats" id="stats-label"></span>
  <input id="search" type="search" placeholder="Search heading / content…" autocomplete="off"/>
  <div class="filters">
    <button class="filter-btn section active" data-type="section">section</button>
    <button class="filter-btn table active"   data-type="table">table</button>
    <button class="filter-btn text active"    data-type="text">text</button>
  </div>
  <span style="font-size:11px;opacity:.5"><kbd>↑</kbd><kbd>↓</kbd> navigate</span>
</div>

<div id="main">
  <div id="list-panel">
    <div id="list-scroll"></div>
    <div id="list-count"></div>
  </div>
  <div id="detail-panel" class="empty">← select a chunk</div>
</div>

<script>
const CHUNKS = __CHUNKS_JSON__;

// ── state ──────────────────────────────────────────────────────────────────
let filtered = [];
let selectedIdx = -1;  // index into filtered[]
const activeTypes = new Set(['section','table','text']);
let searchQuery = '';

// ── helpers ────────────────────────────────────────────────────────────────
function esc(s){ return String(s??'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;') }
function badge(type){ const t=String(type||'unknown').toLowerCase(); return `<span class="badge ${t}">${esc(t)}</span>` }

function headingLabel(c){
  const hp = c.heading_path;
  if(Array.isArray(hp) && hp.length) return hp[hp.length-1];
  if(typeof hp==='string' && hp) return hp;
  return c.content ? c.content.slice(0,60) : '(no heading)';
}

function charsLabel(c){ return ((c.content||'').length + ' ch') }

// ── filter + render list ───────────────────────────────────────────────────
function applyFilters(){
  const q = searchQuery.toLowerCase();
  filtered = CHUNKS.filter(c => {
    const t = (c.chunk_type||'unknown').toLowerCase();
    if(!activeTypes.has(t)) return false;
    if(!q) return true;
    const label = headingLabel(c).toLowerCase();
    const content = (c.content||'').toLowerCase();
    return label.includes(q) || content.includes(q);
  });
}

function renderList(){
  applyFilters();
  const scroll = document.getElementById('list-scroll');
  const count  = document.getElementById('list-count');
  const stats  = document.getElementById('stats-label');

  // stats
  const totByType = {};
  CHUNKS.forEach(c=>{ const t=(c.chunk_type||'unknown').toLowerCase(); totByType[t]=(totByType[t]||0)+1; });
  stats.textContent = Object.entries(totByType).map(([t,n])=>`${n} ${t}`).join(' · ');
  count.textContent = `${filtered.length} of ${CHUNKS.length} chunks`;

  scroll.innerHTML = filtered.map((c,i) => {
    const t = (c.chunk_type||'unknown').toLowerCase();
    const pg = c.page_number != null ? `p.${c.page_number}` : '';
    const sel = (i===selectedIdx) ? ' selected' : '';
    return `<div class="chunk-row${sel}" data-i="${i}" onclick="selectChunk(${i})">
      <span class="idx">${CHUNKS.indexOf(c)}</span>
      <div class="body">
        <div class="heading">${esc(headingLabel(c))}</div>
        <div class="meta">${badge(t)}<span>${charsLabel(c)}</span>${pg?`<span>${pg}</span>`:''}</div>
      </div>
    </div>`;
  }).join('');

  // keep selected visible
  if(selectedIdx>=0){
    const el = scroll.querySelector(`[data-i="${selectedIdx}"]`);
    if(el) el.scrollIntoView({block:'nearest'});
  }
}

// ── detail panel ───────────────────────────────────────────────────────────
function selectChunk(i){
  selectedIdx = i;
  const c = filtered[i];
  if(!c){ return; }

  // update list highlight
  document.querySelectorAll('.chunk-row').forEach(r => r.classList.toggle('selected', +r.dataset.i===i));
  const el = document.querySelector(`.chunk-row[data-i="${i}"]`);
  if(el) el.scrollIntoView({block:'nearest'});

  const panel = document.getElementById('detail-panel');
  panel.classList.remove('empty');

  // breadcrumb
  const hp = Array.isArray(c.heading_path) ? c.heading_path : (c.heading_path ? [c.heading_path] : []);
  const breadcrumb = hp.length
    ? `<div class="breadcrumb">${hp.map(esc).join('<span class="sep">›</span>')}</div>`
    : '';

  // table render
  let tableSection = '';
  if(c.table_html){
    tableSection = `<div class="section-label">Table (rendered)</div>
      <div class="content-box table-render">${c.table_html}</div>`;
  }

  // pre / post text
  let prePost = '';
  if(c.pre_text || c.post_text){
    prePost = (c.pre_text ? `<div class="section-label">Pre-text</div><div class="pre-post">${esc(c.pre_text)}</div>` : '')
             + (c.post_text ? `<div class="section-label">Post-text</div><div class="pre-post">${esc(c.post_text)}</div>` : '');
  }

  // enrichment fields (LLM-derived, set during chunk prepare)
  let enrich = '';
  if(c.summary_kwd && String(c.summary_kwd).trim()){
    enrich += `<div class="section-label enrich">Summary (LLM)</div>
      <div class="enrich-box">${esc(c.summary_kwd)}</div>`;
  }
  if(Array.isArray(c.question_kwd) && c.question_kwd.length){
    enrich += `<div class="section-label enrich">Generated questions (LLM)</div>
      <div class="enrich-box"><ul>${c.question_kwd.map(q=>`<li>${esc(q)}</li>`).join('')}</ul></div>`;
  }
  if(Array.isArray(c.important_kwd) && c.important_kwd.length){
    enrich += `<div class="section-label enrich">Keywords (LLM)</div>
      <div class="enrich-box">${c.important_kwd.map(k=>`<span class="kw">${esc(k)}</span>`).join('')}</div>`;
  }

  // content
  const contentLabel = c.chunk_type === 'table' ? 'Table text (plain)' : 'Content';
  const contentSection = c.content
    ? `<div class="section-label">${contentLabel}</div><div class="content-box">${esc(c.content)}</div>`
    : '';

  // metadata rows
  const skipKeys = new Set(['chunk_id','chunk_type','heading_path','content','table_html','pre_text','post_text','source_element_ids','summary_kwd','question_kwd','important_kwd']);
  const metaRows = Object.entries(c)
    .filter(([k]) => !skipKeys.has(k))
    .map(([k,v]) => {
      const val = Array.isArray(v)||typeof v==='object' ? JSON.stringify(v) : String(v??'—');
      return `<tr><td>${esc(k)}</td><td>${esc(val)}</td></tr>`;
    }).join('');

  panel.innerHTML = `
    <div class="detail-header">
      <div class="detail-id">${esc(c.chunk_id||'')}</div>
      <div class="detail-title">${esc(headingLabel(c))}</div>
      <div class="detail-meta-row">
        ${badge(c.chunk_type)}
        ${c.page_number!=null ? `<span class="meta-chip">page ${c.page_number}</span>` : ''}
        <span class="meta-chip">${charsLabel(c)}</span>
        ${c.chunk_strategy ? `<span class="meta-chip">${esc(c.chunk_strategy)}</span>` : ''}
      </div>
    </div>
    ${breadcrumb}
    ${tableSection}
    ${prePost}
    ${enrich}
    ${contentSection}
    <div class="section-label" style="margin-bottom:6px">Metadata</div>
    <table class="meta-table">${metaRows}</table>
  `;
}

// ── keyboard nav ───────────────────────────────────────────────────────────
document.addEventListener('keydown', e => {
  if(e.target.id==='search') return;
  if(e.key==='ArrowDown'){ e.preventDefault(); selectChunk(Math.min(selectedIdx+1, filtered.length-1)); }
  if(e.key==='ArrowUp')  { e.preventDefault(); selectChunk(Math.max(selectedIdx-1, 0)); }
});

// ── wire up controls ───────────────────────────────────────────────────────
document.querySelectorAll('.filter-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const t = btn.dataset.type;
    if(activeTypes.has(t)) activeTypes.delete(t); else activeTypes.add(t);
    btn.classList.toggle('active', activeTypes.has(t));
    selectedIdx = -1;
    renderList();
    document.getElementById('detail-panel').classList.add('empty');
    document.getElementById('detail-panel').innerHTML = '← select a chunk';
  });
});

document.getElementById('search').addEventListener('input', e => {
  searchQuery = e.target.value;
  selectedIdx = -1;
  renderList();
});

// ── init ──────────────────────────────────────────────────────────────────
renderList();
if(filtered.length) selectChunk(0);
</script>
</body>
</html>
"""
