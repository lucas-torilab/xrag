"""Eval dataset browser: generate a self-contained HTML viewer for a testset.

Used by ``rag-cli eval review --input <testset.jsonl>`` to audit a QA
dataset (generated or curated) before wiring it into ``eval run``. The
viewer lets you scan questions, drill into answer + evidence + metadata,
and sanity-check the distribution by difficulty / reasoning_type / doc_id.

Pass ``--chunks chunks.json`` to inline-resolve ``evidence_chunk_ids``
to the actual chunk content — the most useful audit feature, since you
can see whether the cited evidence really answers the question.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def generate_dataset_review_html(
    items: list[dict[str, Any]],
    title: str = "Eval Dataset",
    chunks_by_id: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Render testset items as a self-contained interactive HTML browser.

    Args:
        items: Flat list of QA dicts (LLM-generated or curated). Each
            item is expected to carry at least ``question`` and
            ``answer``; all other fields are surfaced in the detail
            view as available.
        title: Page title / header label.
        chunks_by_id: Optional ``{chunk_id: chunk_dict}`` map. When
            supplied, evidence_chunk_ids in the detail view resolve to
            their heading and content excerpts; otherwise only the IDs
            are shown.

    Returns:
        Full HTML string — write to a .html file and open in a browser.
    """
    items_json = json.dumps(items, ensure_ascii=False)
    chunks_json = json.dumps(chunks_by_id or {}, ensure_ascii=False)
    return (
        _HTML_TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__ITEMS_JSON__", items_json)
        .replace("__CHUNKS_JSON__", chunks_json)
    )


def load_dataset(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load a testset file (JSONL or JSON array) and return (items, title).

    Both shapes are accepted because the LLM dataset generator writes
    JSONL but a curated testset might be a single-array JSON file.

    Args:
        path: Path to the testset file.

    Returns:
        Tuple of (flat list of QA item dicts, inferred title string).
    """
    text = path.read_text()
    items: list[dict[str, Any]]
    stripped = text.lstrip()
    if stripped.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError(f"{path}: expected a JSON array of items")
        items = payload
    else:
        items = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc

    doc_ids = sorted({i.get("doc_id", "") for i in items if i.get("doc_id")})
    label_parts = [path.stem, f"{len(items)} items"]
    if doc_ids:
        label_parts.append(" + ".join(doc_ids[:2]))
        if len(doc_ids) > 2:
            label_parts[-1] += f" +{len(doc_ids) - 2}"
    return items, " · ".join(label_parts)


def load_chunks_index(path: Path) -> dict[str, dict[str, Any]]:
    """Load a chunks.json into a ``{chunk_id: chunk}`` map.

    Args:
        path: Path to chunks.json (list or doc_id-keyed mapping).

    Returns:
        Dict keyed by chunk_id.
    """
    raw = json.loads(path.read_text())
    flat: list[dict[str, Any]]
    if isinstance(raw, dict):
        flat = [c for v in raw.values() for c in v]
    else:
        flat = raw
    return {c.get("chunk_id", ""): c for c in flat if c.get("chunk_id")}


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

/* ── filter rows (under top bar) ── */
#filterbar{background:#181825;color:#a6adc8;padding:6px 14px;display:flex;
  flex-direction:column;gap:4px;flex-shrink:0;border-bottom:1px solid #313244}
.filter-row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.filter-label{font-size:10px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;
  color:#7f849c;width:90px;flex-shrink:0}
.filter-btn{padding:2px 9px;border-radius:11px;border:1px solid transparent;
  font-size:11px;font-weight:600;cursor:pointer;opacity:.45;transition:opacity .15s;
  background:#313244;color:#cdd6f4}
.filter-btn.active{opacity:1}
.filter-btn .ct{opacity:.6;font-weight:500;margin-left:4px}

/* difficulty palette */
.filter-btn.diff-easy   {background:#2a3f30;border-color:#9ece6a;color:#9ece6a}
.filter-btn.diff-medium {background:#3f3a2a;border-color:#e0af68;color:#e0af68}
.filter-btn.diff-hard   {background:#3f2a30;border-color:#f7768e;color:#f7768e}

/* generic chip palette (auto-assigned) */
.filter-btn.p0{background:#2e3a5f;border-color:#7aa2f7;color:#7aa2f7}
.filter-btn.p1{background:#3a2e5f;border-color:#bb9af7;color:#bb9af7}
.filter-btn.p2{background:#2e5f5a;border-color:#7dcfff;color:#7dcfff}
.filter-btn.p3{background:#5f3a2e;border-color:#ff9e64;color:#ff9e64}
.filter-btn.p4{background:#3f2e5f;border-color:#c0caf5;color:#c0caf5}
.filter-btn.p5{background:#2e5f3a;border-color:#73daca;color:#73daca}

/* validation status */
.filter-btn.val-valid  {background:#2a3f30;border-color:#9ece6a;color:#9ece6a}
.filter-btn.val-invalid{background:#3f2a30;border-color:#f7768e;color:#f7768e}
.filter-btn.val-other  {background:#3a3a4a;border-color:#a6adc8;color:#a6adc8}

/* ── main layout ── */
#main{display:flex;flex:1;overflow:hidden}

/* ── list panel ── */
#list-panel{width:380px;flex-shrink:0;background:#fff;border-right:1px solid #e0e0e0;
  display:flex;flex-direction:column;overflow:hidden}
#list-scroll{flex:1;overflow-y:auto}
.qa-row{padding:10px 12px;border-bottom:1px solid #f0f0f0;cursor:pointer;
  display:flex;align-items:flex-start;gap:8px;transition:background .1s}
.qa-row:hover{background:#f7f7f7}
.qa-row.selected{background:#eff6ff;border-left:3px solid #3b82f6}
.qa-row .idx{font-size:11px;color:#aaa;width:24px;flex-shrink:0;padding-top:2px;text-align:right}
.qa-row .body{flex:1;min-width:0}
.qa-row .question-text{font-size:12px;font-weight:500;color:#1a1a1a;line-height:1.35;
  display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.qa-row .meta{font-size:10px;color:#888;margin-top:4px;display:flex;gap:5px;align-items:center;flex-wrap:wrap}
.qa-row .ev-dot{font-size:10px;color:#9ca3af}
.qa-row .ev-dot.has-ev{color:#15803d;font-weight:700}

.badge{display:inline-block;padding:1px 6px;border-radius:3px;font-size:10px;
  font-weight:700;letter-spacing:.3px;flex-shrink:0}
.badge.diff-easy   {background:#dcfce7;color:#15803d}
.badge.diff-medium {background:#fef3c7;color:#a16207}
.badge.diff-hard   {background:#fee2e2;color:#b91c1c}
.badge.diff-other  {background:#f3f4f6;color:#6b7280}
.badge.p0{background:#dbeafe;color:#1d4ed8}
.badge.p1{background:#ede9fe;color:#6d28d9}
.badge.p2{background:#cffafe;color:#0e7490}
.badge.p3{background:#ffedd5;color:#c2410c}
.badge.p4{background:#e5e7eb;color:#374151}
.badge.p5{background:#d1fae5;color:#065f46}
.badge.val-valid  {background:#dcfce7;color:#15803d}
.badge.val-invalid{background:#fee2e2;color:#b91c1c}
.badge.val-other  {background:#f3f4f6;color:#6b7280}

#list-count{padding:6px 12px;font-size:11px;color:#888;border-top:1px solid #e0e0e0;
  background:#fafafa;flex-shrink:0}

/* ── detail panel ── */
#detail-panel{flex:1;overflow-y:auto;padding:24px 28px;background:#fafafa}
#detail-panel.empty{display:flex;align-items:center;justify-content:center;color:#aaa;
  font-size:14px}

.detail-id{font-family:'SF Mono',Consolas,monospace;font-size:11px;color:#6b7280;
  margin-bottom:8px;word-break:break-all}
.detail-question{font-size:18px;font-weight:600;color:#0f172a;line-height:1.4;margin-bottom:14px}
.detail-meta-row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:18px}
.meta-chip{padding:2px 9px;border-radius:11px;font-size:11px;background:#e5e7eb;color:#374151}
.meta-chip.muted{background:#f3f4f6;color:#9ca3af}

.section-label{font-size:11px;font-weight:700;letter-spacing:.6px;color:#6b7280;
  text-transform:uppercase;margin-bottom:6px;margin-top:18px}
.section-label:first-child{margin-top:0}

.answer-box{background:#fff;border:1px solid #d1d5db;border-left:4px solid #3b82f6;
  border-radius:6px;padding:12px 14px;font-size:14px;line-height:1.5;
  white-space:pre-wrap;word-break:break-word}

.evidence-list{display:flex;flex-direction:column;gap:8px}
.evidence-item{background:#fff;border:1px solid #e5e7eb;border-radius:6px;padding:10px 12px;
  font-size:12px}
.evidence-item .ev-id{font-family:'SF Mono',Consolas,monospace;font-size:10px;
  color:#6b7280;margin-bottom:4px;word-break:break-all}
.evidence-item .ev-heading{font-size:12px;font-weight:600;color:#0f172a;margin-bottom:4px}
.evidence-item .ev-content{color:#374151;line-height:1.5;white-space:pre-wrap;
  word-break:break-word;font-size:12px}
.evidence-item .ev-truncated{color:#9ca3af;font-style:italic;font-size:11px}
.evidence-item.missing{border-color:#fecaca;background:#fef2f2}
.evidence-item.missing .ev-id{color:#b91c1c}

.element-ids{display:flex;flex-wrap:wrap;gap:4px}
.element-ids code{background:#f3f4f6;color:#4b5563;padding:1px 6px;border-radius:3px;
  font-size:10px;font-family:'SF Mono',Consolas,monospace}

.meta-table{width:100%;border-collapse:collapse;font-size:12px}
.meta-table td{padding:5px 10px;border:1px solid #e5e7eb;vertical-align:top;
  word-break:break-all}
.meta-table td:first-child{background:#f9fafb;font-weight:600;white-space:nowrap;
  color:#374151;width:160px}

kbd{background:#f3f4f6;border:1px solid #d1d5db;border-radius:3px;padding:1px 5px;
  font-size:11px;font-family:monospace}
</style>
</head>
<body>

<div id="topbar">
  <h1>__TITLE__</h1>
  <span class="stats" id="stats-label"></span>
  <input id="search" type="search" placeholder="Search question / answer…" autocomplete="off"/>
  <span style="font-size:11px;opacity:.5"><kbd>↑</kbd><kbd>↓</kbd> navigate</span>
</div>
<div id="filterbar"></div>

<div id="main">
  <div id="list-panel">
    <div id="list-scroll"></div>
    <div id="list-count"></div>
  </div>
  <div id="detail-panel" class="empty">← select a question</div>
</div>

<script>
const ITEMS = __ITEMS_JSON__;
const CHUNKS_BY_ID = __CHUNKS_JSON__;
const HAS_CHUNKS = Object.keys(CHUNKS_BY_ID).length > 0;

// ── helpers ────────────────────────────────────────────────────────────────
function esc(s){ return String(s??'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;') }
function arr(x){ return Array.isArray(x) ? x : [] }
function meta(item, key, fallback=''){
  return (item.metadata && item.metadata[key] != null) ? item.metadata[key] : fallback;
}
function diffClass(d){ return ['easy','medium','hard'].includes(d) ? `diff-${d}` : 'diff-other' }
function valClass(v){
  if(v === 'valid') return 'val-valid';
  if(v === 'invalid') return 'val-invalid';
  return 'val-other';
}

// Map an arbitrary string value to a color class p0..p5 (stable hash).
function paletteClass(value){
  if(!value) return 'diff-other';
  let h = 0;
  for(let i = 0; i < value.length; i++){ h = (h * 31 + value.charCodeAt(i)) | 0 }
  return `p${Math.abs(h) % 6}`;
}

// ── distribution + filter setup ────────────────────────────────────────────
function tally(items, getter){
  const counts = new Map();
  for(const it of items){
    const v = getter(it);
    if(v == null || v === '') continue;
    counts.set(v, (counts.get(v) || 0) + 1);
  }
  return [...counts.entries()].sort((a,b) => b[1] - a[1]);
}

const DIFF_VALUES        = tally(ITEMS, i => i.difficulty);
const REASONING_VALUES   = tally(ITEMS, i => i.reasoning_type);
const DOC_VALUES         = tally(ITEMS, i => i.doc_id);
const VALIDATION_VALUES  = tally(ITEMS, i => meta(i, 'validation_status'));

// Filter state — Set per dimension; empty Set = "no filter applied" (everything passes).
const filterState = {
  difficulty:        new Set(DIFF_VALUES.map(([v]) => v)),
  reasoning_type:    new Set(REASONING_VALUES.map(([v]) => v)),
  doc_id:            new Set(DOC_VALUES.map(([v]) => v)),
  validation_status: new Set(VALIDATION_VALUES.map(([v]) => v)),
};
let evidenceFilter = 'all';   // 'all' | 'has' | 'none'
let searchQuery = '';

function buildFilterRow(label, dimension, values, classFor){
  if(values.length === 0) return '';
  const buttons = values.map(([v, n]) => {
    const cls = classFor(v);
    const active = filterState[dimension].has(v) ? ' active' : '';
    return `<button class="filter-btn ${cls}${active}" data-dim="${dimension}" data-val="${esc(v)}">${esc(v)}<span class="ct">${n}</span></button>`;
  }).join('');
  return `<div class="filter-row"><span class="filter-label">${esc(label)}</span>${buttons}</div>`;
}

function buildEvidenceRow(){
  const total      = ITEMS.length;
  const hasCount   = ITEMS.filter(i => arr(i.evidence_chunk_ids).length > 0).length;
  const noneCount  = total - hasCount;
  const opts = [
    {id: 'all',  label: 'all',          n: total},
    {id: 'has',  label: 'has evidence', n: hasCount},
    {id: 'none', label: 'no evidence',  n: noneCount},
  ];
  const buttons = opts.map(o => {
    const active = (evidenceFilter === o.id) ? ' active' : '';
    return `<button class="filter-btn p4${active}" data-dim="evidence" data-val="${o.id}">${o.label}<span class="ct">${o.n}</span></button>`;
  }).join('');
  return `<div class="filter-row"><span class="filter-label">evidence</span>${buttons}</div>`;
}

function renderFilterBar(){
  const bar = document.getElementById('filterbar');
  bar.innerHTML =
    buildFilterRow('difficulty',  'difficulty',        DIFF_VALUES,       diffClass) +
    buildFilterRow('reasoning',   'reasoning_type',    REASONING_VALUES,  paletteClass) +
    (DOC_VALUES.length > 1
      ? buildFilterRow('doc_id',  'doc_id',            DOC_VALUES,        paletteClass)
      : '') +
    (VALIDATION_VALUES.length > 0
      ? buildFilterRow('validation', 'validation_status', VALIDATION_VALUES, valClass)
      : '') +
    buildEvidenceRow();

  bar.querySelectorAll('.filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const dim = btn.dataset.dim;
      const val = btn.dataset.val;
      if(dim === 'evidence'){
        evidenceFilter = val;
        renderFilterBar();
      } else {
        const set = filterState[dim];
        if(set.has(val)) set.delete(val); else set.add(val);
        btn.classList.toggle('active', set.has(val));
      }
      selectedIdx = -1;
      renderList();
      clearDetail();
    });
  });
}

// ── filter + render list ───────────────────────────────────────────────────
let filtered = [];
let selectedIdx = -1;

function passesFilters(it){
  const q = searchQuery.toLowerCase();
  if(q){
    const haystack = ((it.question || '') + ' ' + (it.answer || '')).toLowerCase();
    if(!haystack.includes(q)) return false;
  }
  if(it.difficulty && !filterState.difficulty.has(it.difficulty)) return false;
  if(it.reasoning_type && !filterState.reasoning_type.has(it.reasoning_type)) return false;
  if(it.doc_id && DOC_VALUES.length > 1 && !filterState.doc_id.has(it.doc_id)) return false;
  const vs = meta(it, 'validation_status');
  if(VALIDATION_VALUES.length > 0 && vs && !filterState.validation_status.has(vs)) return false;

  const evCount = arr(it.evidence_chunk_ids).length;
  if(evidenceFilter === 'has' && evCount === 0) return false;
  if(evidenceFilter === 'none' && evCount !== 0) return false;
  return true;
}

function renderList(){
  filtered = ITEMS.filter(passesFilters);
  const scroll = document.getElementById('list-scroll');
  const count  = document.getElementById('list-count');
  const stats  = document.getElementById('stats-label');

  // header stats: difficulty distribution + count
  const totByDiff = {};
  for(const it of ITEMS){
    const d = it.difficulty || 'other';
    totByDiff[d] = (totByDiff[d] || 0) + 1;
  }
  const diffSummary = ['easy','medium','hard']
    .filter(d => totByDiff[d])
    .map(d => `${totByDiff[d]} ${d}`)
    .join(' · ');
  stats.textContent = `${ITEMS.length} total · ${diffSummary}`;
  count.textContent = `${filtered.length} of ${ITEMS.length} shown`;

  scroll.innerHTML = filtered.map((it, i) => {
    const sel = (i === selectedIdx) ? ' selected' : '';
    const evCount = arr(it.evidence_chunk_ids).length;
    const evDot = evCount > 0
      ? `<span class="ev-dot has-ev" title="${evCount} evidence chunk(s)">◉ ${evCount}</span>`
      : `<span class="ev-dot" title="no evidence">○</span>`;
    const diffBadge = it.difficulty
      ? `<span class="badge ${diffClass(it.difficulty)}">${esc(it.difficulty)}</span>`
      : '';
    const reasonBadge = it.reasoning_type
      ? `<span class="badge ${paletteClass(it.reasoning_type)}">${esc(it.reasoning_type)}</span>`
      : '';
    return `<div class="qa-row${sel}" data-i="${i}" onclick="selectItem(${i})">
      <span class="idx">${ITEMS.indexOf(it)}</span>
      <div class="body">
        <div class="question-text">${esc(it.question || '(no question)')}</div>
        <div class="meta">${diffBadge}${reasonBadge}${evDot}</div>
      </div>
    </div>`;
  }).join('');

  if(selectedIdx >= 0){
    const el = scroll.querySelector(`[data-i="${selectedIdx}"]`);
    if(el) el.scrollIntoView({block: 'nearest'});
  }
}

// ── detail panel ───────────────────────────────────────────────────────────
function clearDetail(){
  const panel = document.getElementById('detail-panel');
  panel.classList.add('empty');
  panel.innerHTML = '← select a question';
}

function renderEvidence(chunkIds){
  if(chunkIds.length === 0){
    return `<div class="evidence-item missing"><div class="ev-id">(no evidence_chunk_ids)</div></div>`;
  }
  return chunkIds.map(id => {
    const c = CHUNKS_BY_ID[id];
    if(!c){
      const note = HAS_CHUNKS ? '(missing from chunks.json)' : '';
      return `<div class="evidence-item${HAS_CHUNKS ? ' missing' : ''}">
        <div class="ev-id">${esc(id)} ${note}</div>
      </div>`;
    }
    const heading = Array.isArray(c.heading_path) && c.heading_path.length
      ? c.heading_path.join(' › ')
      : (c.chunk_type || '');
    const content = (c.content || '').slice(0, 600);
    const truncated = (c.content || '').length > 600;
    const typeBadge = c.chunk_type
      ? `<span class="badge ${paletteClass(c.chunk_type)}" style="margin-right:4px">${esc(c.chunk_type)}</span>`
      : '';
    return `<div class="evidence-item">
      <div class="ev-id">${esc(id)}</div>
      <div class="ev-heading">${typeBadge}${esc(heading || '(no heading)')}</div>
      <div class="ev-content">${esc(content)}${truncated ? '<span class="ev-truncated"> … (truncated)</span>' : ''}</div>
    </div>`;
  }).join('');
}

function selectItem(i){
  selectedIdx = i;
  const it = filtered[i];
  if(!it) return;

  document.querySelectorAll('.qa-row').forEach(r => r.classList.toggle('selected', +r.dataset.i === i));
  const el = document.querySelector(`.qa-row[data-i="${i}"]`);
  if(el) el.scrollIntoView({block: 'nearest'});

  const panel = document.getElementById('detail-panel');
  panel.classList.remove('empty');

  const evIds = arr(it.evidence_chunk_ids);
  const elemIds = arr(it.evidence_element_ids);
  const pages = arr(it.page_numbers);
  const md = it.metadata || {};

  // Top chips: difficulty / reasoning / answer_type / doc / pages / validation
  const chips = [];
  if(it.difficulty){
    chips.push(`<span class="badge ${diffClass(it.difficulty)}">${esc(it.difficulty)}</span>`);
  }
  if(it.reasoning_type){
    chips.push(`<span class="badge ${paletteClass(it.reasoning_type)}">${esc(it.reasoning_type)}</span>`);
  }
  if(it.answer_type){
    chips.push(`<span class="meta-chip">type: ${esc(it.answer_type)}</span>`);
  }
  if(it.doc_id){
    chips.push(`<span class="meta-chip">${esc(it.doc_id)}</span>`);
  }
  if(pages.length){
    chips.push(`<span class="meta-chip">pages ${esc(pages.join(', '))}</span>`);
  }
  const vs = md.validation_status;
  if(vs){
    chips.push(`<span class="badge ${valClass(vs)}">${esc(vs)}</span>`);
  }

  // Metadata table — surface remaining fields
  const skipKeys = new Set(['example_id','question','answer','answer_type','difficulty',
    'reasoning_type','doc_id','evidence_chunk_ids','evidence_element_ids','page_numbers','metadata']);
  const metaRows = [];
  for(const [k, v] of Object.entries(it)){
    if(skipKeys.has(k)) continue;
    const val = (Array.isArray(v) || typeof v === 'object') ? JSON.stringify(v) : String(v ?? '—');
    metaRows.push(`<tr><td>${esc(k)}</td><td>${esc(val)}</td></tr>`);
  }
  for(const [k, v] of Object.entries(md)){
    const val = (Array.isArray(v) || typeof v === 'object') ? JSON.stringify(v) : String(v ?? '—');
    metaRows.push(`<tr><td>metadata.${esc(k)}</td><td>${esc(val)}</td></tr>`);
  }

  const elemSection = elemIds.length
    ? `<div class="section-label">Evidence elements (${elemIds.length})</div>
       <div class="element-ids">${elemIds.map(e => `<code>${esc(e)}</code>`).join('')}</div>`
    : '';

  panel.innerHTML = `
    <div class="detail-id">${esc(it.example_id || '')}</div>
    <div class="detail-question">${esc(it.question || '(no question)')}</div>
    <div class="detail-meta-row">${chips.join('')}</div>

    <div class="section-label">Answer</div>
    <div class="answer-box">${esc(it.answer || '(no answer)')}</div>

    <div class="section-label">Evidence chunks (${evIds.length})${HAS_CHUNKS ? '' : ' — pass --chunks to inline content'}</div>
    <div class="evidence-list">${renderEvidence(evIds)}</div>

    ${elemSection}

    ${metaRows.length ? `<div class="section-label">Metadata</div>
      <table class="meta-table">${metaRows.join('')}</table>` : ''}
  `;
}

// ── keyboard nav ───────────────────────────────────────────────────────────
document.addEventListener('keydown', e => {
  if(e.target.id === 'search') return;
  if(e.key === 'ArrowDown'){ e.preventDefault(); selectItem(Math.min(selectedIdx + 1, filtered.length - 1)); }
  if(e.key === 'ArrowUp')  { e.preventDefault(); selectItem(Math.max(selectedIdx - 1, 0)); }
});

// ── wire up search ────────────────────────────────────────────────────────
document.getElementById('search').addEventListener('input', e => {
  searchQuery = e.target.value;
  selectedIdx = -1;
  renderList();
  clearDetail();
});

// ── init ──────────────────────────────────────────────────────────────────
renderFilterBar();
renderList();
if(filtered.length) selectItem(0);
</script>
</body>
</html>
"""
