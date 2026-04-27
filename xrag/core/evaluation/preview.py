"""Eval-run preview: render a single run dir as an interactive React+JSX page.

Sibling of ``src/core/chunker/review.py`` and ``src/core/eval_dataset/review.py``
— same self-contained-HTML pattern, but uses React 18 + Babel standalone (via
unpkg) so the per-question detail view + fail-bucket pivot can be expressed in
JSX rather than imperative DOM. The bucket-assignment logic mirrors the Python
fail-case analysis written into the run dir's ``fail_cases.md`` so the page
stays consistent with the canonical taxonomy in CLAUDE.md.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def load_run(input_path: Path) -> dict[str, Any]:
    """Resolve an eval-run preview payload from a run dir, results JSON, or JSONL.

    Args:
        input_path: One of:
            * the run dir (``experiments/eval/<config-stem>-YYYYMMDD-HHMM/``),
            * ``eval_results.json`` inside it,
            * ``per_question.jsonl`` inside it.

    Returns:
        Dict with ``run_dir``, ``config`` (snapshot dict), ``scores``,
        ``per_question``, optional ``fail_cases_md``, and optional
        ``testset_index`` (question_id → reasoning_type/difficulty when the
        original testset is still on disk per ``config.eval_dataset_options``).
    """
    if input_path.is_dir():
        run_dir = input_path
    else:
        run_dir = input_path.parent

    eval_results_path = run_dir / "eval_results.json"
    per_q_path = run_dir / "per_question.jsonl"
    config_path = run_dir / "config.yml"
    fail_cases_path = run_dir / "fail_cases.md"

    eval_results: dict[str, Any] = {}
    if eval_results_path.exists():
        eval_results = json.loads(eval_results_path.read_text())

    config_snapshot: dict[str, Any] = {}
    if config_path.exists():
        try:
            import yaml  # local import keeps the module import-light

            config_snapshot = yaml.safe_load(config_path.read_text()) or {}
        except Exception:
            config_snapshot = {}

    per_question: list[dict[str, Any]] = []
    if per_q_path.exists():
        for line in per_q_path.read_text().splitlines():
            line = line.strip()
            if line:
                per_question.append(json.loads(line))

    fail_cases_md: str | None = None
    if fail_cases_path.exists():
        fail_cases_md = fail_cases_path.read_text()

    # Optional: join testset for reasoning_type/difficulty if still present.
    testset_index: dict[str, dict[str, Any]] = {}
    testset_path_str = (config_snapshot.get("eval_dataset_options") or {}).get("input")
    if testset_path_str:
        testset_path = Path(testset_path_str)
        if testset_path.exists():
            for line in testset_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                qid = row.get("example_id") or row.get("question_id")
                if qid:
                    testset_index[qid] = {
                        "reasoning_type": row.get("reasoning_type"),
                        "difficulty": row.get("difficulty"),
                    }

    return {
        "run_dir": str(run_dir),
        "config": config_snapshot,
        "scores": eval_results.get("scores", {}),
        "per_question": per_question,
        "fail_cases_md": fail_cases_md,
        "testset_index": testset_index,
    }


def generate_eval_preview_html(payload: dict[str, Any], title: str | None = None) -> str:
    """Render the run payload as a self-contained React+JSX page.

    Args:
        payload: Output of :func:`load_run`.
        title: Optional page title; defaults to the run dir basename.

    Returns:
        Full HTML string.
    """
    title_str = title or Path(payload["run_dir"]).name
    payload_json = json.dumps(payload, ensure_ascii=False, default=str)
    return _HTML_TEMPLATE.replace("__TITLE__", html.escape(title_str)).replace(
        "__PAYLOAD_JSON__", payload_json
    )


# --------------------------------------------------------------------------- #
# Self-contained HTML template — React 18 + Babel standalone via unpkg.
# JSX is compiled in-browser. The bucket logic mirrors the Python taxonomy
# in CLAUDE.md "Fail-case analysis" so the page agrees with fail_cases.md.
# --------------------------------------------------------------------------- #

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>__TITLE__</title>
<script crossorigin src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
<script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
<script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px;
  background:#0f1115;color:#e4e4e7;min-height:100vh}
a{color:#7aa2f7}
.container{max-width:1400px;margin:0 auto;padding:18px}
header h1{font-size:18px;font-weight:600;margin-bottom:4px}
header .meta{font-size:12px;color:#9ca3af;margin-bottom:14px}
.card{background:#1a1d24;border:1px solid #2a2e38;border-radius:8px;padding:14px 16px;margin-bottom:14px}
.card h2{font-size:13px;font-weight:600;color:#cbd5e1;margin-bottom:10px;
  text-transform:uppercase;letter-spacing:.06em}
.metric{background:#0f1115;border:1px solid #2a2e38;border-radius:6px;padding:8px 10px}
.metric .label{font-size:10px;color:#9ca3af;text-transform:uppercase;letter-spacing:.05em}
.metric .value{font-size:18px;font-weight:600;color:#e4e4e7;margin-top:2px;font-variant-numeric:tabular-nums}
.metric .desc{font-size:10px;color:#71778a;margin-top:5px;line-height:1.4}
.metric.judge{border-left:2px solid #a78bfa}
.metric.det{border-left:2px solid #7aa2f7}
.metric.lat{border-left:2px solid #fbbf24}
.metric-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
.bucket-row{display:flex;gap:8px;flex-wrap:wrap}
.bucket{padding:6px 10px;border-radius:6px;border:1px solid;font-size:12px;cursor:pointer;
  font-variant-numeric:tabular-nums;user-select:none}
.bucket.active{background:rgba(122,162,247,0.18)}
.bucket .n{font-weight:700;margin-right:6px;font-size:13px}
.bucket .real{color:#f87171;font-weight:600;margin-left:6px;font-size:10px}
.bucket .drag{color:#9ca3af;margin-left:6px;font-size:10px}
.b-refused{color:#94a3b8;border-color:#475569}
.b-rounded{color:#cbd5e1;border-color:#475569}
.b-hallucinated{color:#f87171;border-color:#7f1d1d}
.b-wrongcell{color:#f87171;border-color:#7f1d1d}
.b-retmiss{color:#fb923c;border-color:#9a3412}
.b-rankok{color:#94a3b8;border-color:#475569}
.b-rankwrong{color:#f87171;border-color:#7f1d1d}
.b-correct{color:#86efac;border-color:#166534}
.toolbar{display:flex;gap:10px;align-items:center;margin-bottom:10px;flex-wrap:wrap}
.toolbar input[type=text]{flex:1;min-width:240px;background:#0f1115;border:1px solid #2a2e38;
  border-radius:6px;padding:6px 10px;color:#e4e4e7;font-size:13px;outline:none}
.toolbar input[type=text]:focus{border-color:#7aa2f7}
.toolbar select{background:#0f1115;border:1px solid #2a2e38;border-radius:6px;
  padding:6px 8px;color:#e4e4e7;font-size:12px;outline:none}
.toolbar .count{font-size:12px;color:#9ca3af}
table{width:100%;border-collapse:collapse}
thead th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#9ca3af;
  text-align:left;padding:6px 8px;border-bottom:1px solid #2a2e38;font-weight:600}
tbody tr{border-bottom:1px solid #1f232c;cursor:pointer}
tbody tr:hover{background:#15181f}
tbody tr.expanded{background:#15181f}
tbody td{padding:8px;font-size:12px;vertical-align:top}
tbody td.q{max-width:360px;line-height:1.45}
.badge{display:inline-block;padding:1px 6px;border-radius:10px;font-size:10px;
  font-weight:600;border:1px solid currentColor}
.tag-pj{color:#7aa2f7}
.tag-f1{color:#a78bfa}
.tag-yes{color:#86efac}
.tag-no{color:#f87171}
.tag-cat{color:#fbbf24}
.detail{background:#0f1115;border-top:1px solid #2a2e38}
.detail-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:14px 16px}
.detail-block h3{font-size:11px;color:#9ca3af;text-transform:uppercase;
  letter-spacing:.05em;margin-bottom:6px}
.detail-block pre{background:#0a0c10;border:1px solid #1f232c;border-radius:4px;
  padding:8px;font-size:11px;line-height:1.5;white-space:pre-wrap;word-break:break-word;
  color:#cbd5e1;font-family:SFMono-Regular,Consolas,Monaco,monospace}
.detail-block ul{padding-left:18px;font-size:11px;color:#cbd5e1;font-family:SFMono-Regular,monospace}
.detail-block ul li{margin-bottom:2px}
.detail-block .cross{color:#fbbf24}
.detail-block .hit{color:#86efac}
.fail-md{font-size:12px;color:#cbd5e1;line-height:1.55;white-space:pre-wrap;
  font-family:SFMono-Regular,Consolas,Monaco,monospace;max-height:340px;overflow-y:auto;
  background:#0a0c10;padding:12px;border-radius:6px;border:1px solid #1f232c}
</style>
</head>
<body>
<div id="root"></div>
<script type="application/json" id="payload">__PAYLOAD_JSON__</script>
<script type="text/babel" data-presets="env,react">
const PAYLOAD = JSON.parse(document.getElementById('payload').textContent);

// ---------- Fail-bucket assignment (mirrors CLAUDE.md "Fail-case analysis") ----------
const REFUSAL_PATTERNS = [
  'does not provide', 'does not specify', 'context does not',
  'not contain', 'not available', 'not specified'
];
const refused = (ans) => {
  const a = (ans || '').toLowerCase();
  return REFUSAL_PATTERNS.some(p => a.includes(p));
};
const NUM_RE = /-?[\\d,]*\\d[\\d,]*\\.?\\d*/g;
const nums = (s) => {
  const out = [];
  for (const m of (s || '').matchAll(NUM_RE)) {
    const n = parseFloat(m[0].replaceAll(',', ''));
    if (!Number.isNaN(n)) out.push(n);
  }
  return out;
};

const BUCKETS = {
  refused:       {label: 'No-answer refused',       cls: 'b-refused',       drag: true},
  hallucinated:  {label: 'No-answer hallucinated',  cls: 'b-hallucinated',  drag: false},
  rounded:       {label: 'Numeric rounded (<1%)',   cls: 'b-rounded',       drag: true},
  wrongcell:     {label: 'Numeric wrong-cell',      cls: 'b-wrongcell',     drag: false},
  retmiss:       {label: 'Retrieval miss',          cls: 'b-retmiss',       drag: false},
  rankok:        {label: 'Rank>2, answered ok',     cls: 'b-rankok',        drag: true},
  rankwrong:     {label: 'Rank>2, answered wrong',  cls: 'b-rankwrong',     drag: false},
  correct:       {label: 'Correct',                 cls: 'b-correct',       drag: true},
};

const assignBucket = (r, meta) => {
  const cat = meta?.reasoning_type;
  const det = r.deterministic || {};
  if (cat === 'no_answer') return refused(r.answer) ? 'refused' : 'hallucinated';
  const er = det.element_recall ?? 0;
  const fr = det.first_evidence_rank;
  const nm = det.numeric_match;
  if (er === 0) return 'retmiss';
  if (r.answer_type === 'numeric' && nm === 0) {
    const gt = nums(r.ground_truth)[0];
    const pred = nums(r.answer);
    if (gt !== undefined && pred.some(p => Math.abs(p - gt) / Math.max(Math.abs(gt), 1) < 0.01)) {
      return 'rounded';
    }
    return 'wrongcell';
  }
  if (fr && fr > 2) {
    const wrong = (r.answer_type === 'numeric' && nm === 0) || det.substring_match === 0;
    return wrong ? 'rankwrong' : 'rankok';
  }
  return 'correct';
};

// ---------- Display helpers ----------
const docOf = (cid) => (cid || '').split(':')[0];
const isMissing = (x) => x === undefined || x === null || (typeof x === 'number' && Number.isNaN(x));
const fmtPct = (x) => isMissing(x) ? '—' : (Number(x) * 100).toFixed(1) + '%';
const fmtNum = (x) => isMissing(x) ? '—' : Number(x).toFixed(3);
const fmtMs  = (x) => isMissing(x) ? '—' : Math.round(Number(x)) + 'ms';

// [label, scores-key, formatter, group, description]
//   group ∈ 'judge' (RAGAS LLM judge) | 'det' (deterministic) | 'lat' (latency)
// Canonical retrieval KPIs (R@10, R@20, MRR@10) lead the grid. Remaining
// deterministic metrics are kept for fail-case analysis but are not the
// promoted "BENCHMARK.md" numbers.
const HEADLINE = [
  ['Recall@10',        'deterministic.recall_at_10',      fmtPct, 'det',
    'Canonical KPI: fraction of gold evidence chunks recovered within retrieved top-10. Primary retrieval signal in BENCHMARK.md.'],
  ['Recall@20',        'deterministic.recall_at_20',      fmtPct, 'det',
    'Canonical KPI: fraction of gold evidence chunks recovered within retrieved top-20. Headroom signal — if R@20 ≫ R@10 the reranker is the bottleneck.'],
  ['MRR@10',           'deterministic.mrr_at_10',         fmtNum, 'det',
    'Canonical KPI: mean reciprocal rank of the first gold-evidence hit within top-10. 1.0 = always rank-1, 0 = never in top-10.'],
  ['faithfulness',     'faithfulness',                    fmtPct, 'judge',
    'RAGAS LLM-judge: fraction of generated-answer claims that are grounded in retrieved context. 1.0 = no hallucination.'],
  ['answer_relevancy', 'answer_relevancy',                fmtPct, 'judge',
    'RAGAS LLM-judge: how well the generated answer addresses the question (judge regenerates Qs from the answer and scores semantic alignment).'],
  ['context_precision','context_precision',               fmtPct, 'judge',
    'RAGAS LLM-judge: signal-to-noise of retrieval — fraction of retrieved chunks the judge deems relevant to the ground-truth answer.'],
  ['numeric_match',    'deterministic.numeric_match',     fmtPct, 'det',
    'Fraction of numeric-answer questions whose generated number matches ground-truth within tolerance. Generation-quality signal.'],
  ['substring_match',  'deterministic.substring_match',   fmtPct, 'det',
    'Fraction of questions whose ground-truth string appears as a substring of the generated answer (case-insensitive). Generation-quality signal.'],
  ['retrieval_hit',    'deterministic.retrieval_hit',     fmtPct, 'det',
    'Debug: fraction of questions where ≥1 gold-evidence chunk appears anywhere in retrieved top-k. Subsumed by Recall@10 in BENCHMARK.'],
  ['retrieval_recall', 'deterministic.retrieval_recall',  fmtPct, 'det',
    'Debug: recall over the full retrieved list (depth = config top_k). Use Recall@10 / Recall@20 for cross-config comparisons.'],
  ['element_recall',   'deterministic.element_recall',    fmtPct, 'det',
    'Debug: recall at parser-element granularity, chunker-invariant. Useful when chunker boundaries drift between testset tagging and run.'],
  ['element_mrr@10',   'deterministic.element_mrr_at_10', fmtNum, 'det',
    'Debug: MRR at element granularity. Pair with element_recall when investigating chunker-drift artifacts.'],
  ['ret_p95',          'latency.retrieval_ms.p95',        fmtMs,  'lat',
    'p95 retrieval latency: vector search + rerank. Excludes generation.'],
  ['e2e_p95',          'latency.e2e_ms.p95',              fmtMs,  'lat',
    'p95 end-to-end latency per question: retrieval + generation combined.'],
];

// ---------- React app ----------
const App = () => {
  const [search, setSearch] = React.useState('');
  const [doc, setDoc] = React.useState('');
  const [bucketFilter, setBucketFilter] = React.useState('');
  const [expanded, setExpanded] = React.useState(null);

  const records = React.useMemo(() => PAYLOAD.per_question.map(r => {
    const meta = PAYLOAD.testset_index?.[r.question_id] || {};
    const bucket = assignBucket(r, meta);
    return {...r, _meta: meta, _bucket: bucket};
  }), []);

  const docs = React.useMemo(() => Array.from(new Set(records.map(r => r.doc_id))).sort(), [records]);
  const counts = React.useMemo(() => {
    const c = {};
    for (const r of records) c[r._bucket] = (c[r._bucket] || 0) + 1;
    return c;
  }, [records]);
  const totalRealFails = React.useMemo(() =>
    Object.entries(counts).reduce((s, [k, n]) => BUCKETS[k]?.drag ? s : s + n, 0)
  , [counts]);

  const filtered = records.filter(r => {
    if (bucketFilter && r._bucket !== bucketFilter) return false;
    if (doc && r.doc_id !== doc) return false;
    if (search) {
      const q = search.toLowerCase();
      if (!(r.query || '').toLowerCase().includes(q) &&
          !(r.answer || '').toLowerCase().includes(q) &&
          !(r.ground_truth || '').toLowerCase().includes(q)) return false;
    }
    return true;
  });

  return (
    <div className="container">
      <header>
        <h1>{PAYLOAD.run_dir.split('/').pop()}</h1>
        <div className="meta">
          {PAYLOAD.config?.pipeline} · {PAYLOAD.config?.chunker} · {PAYLOAD.config?.retrieval}
          {PAYLOAD.config?.reranker ? ` → rerank ${PAYLOAD.config.reranker}` : ''}
          {' · '}gen={PAYLOAD.config?.generation_options?.model || PAYLOAD.config?.generation}
          {' · '}n={records.length}
          {' · '}<span style={{color:'#9ca3af'}}>{PAYLOAD.run_dir}</span>
        </div>
      </header>

      <div className="card">
        <h2>Headline metrics
          <span style={{marginLeft:10,color:'#9ca3af',fontSize:11,fontWeight:400,textTransform:'none',letterSpacing:0}}>
            <span style={{color:'#a78bfa'}}>■</span> RAGAS judge ·
            <span style={{color:'#7aa2f7',marginLeft:6}}>■</span> deterministic ·
            <span style={{color:'#fbbf24',marginLeft:6}}>■</span> latency
          </span>
        </h2>
        <div className="metric-grid">
          {HEADLINE.map(([label, key, fmt, group, desc]) => (
            <div className={'metric ' + group} key={key} title={desc}>
              <div className="label">{label}</div>
              <div className="value">{fmt(PAYLOAD.scores?.[key])}</div>
              <div className="desc">{desc}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <h2>Fail-bucket pivot
          <span style={{marginLeft:10,color:'#f87171',fontSize:11}}>
            net real fails: {totalRealFails}/{records.length}
          </span>
        </h2>
        <div className="bucket-row">
          <div className={'bucket b-correct' + (bucketFilter==='' ? ' active' : '')}
               onClick={() => setBucketFilter('')}>
            <span className="n">{records.length}</span>all
          </div>
          {Object.entries(BUCKETS).map(([k, b]) => (
            <div key={k} className={'bucket ' + b.cls + (bucketFilter===k ? ' active' : '')}
                 onClick={() => setBucketFilter(bucketFilter===k ? '' : k)}>
              <span className="n">{counts[k] || 0}</span>{b.label}
              {b.drag
                ? <span className="drag">drag only</span>
                : <span className="real">real</span>}
            </div>
          ))}
        </div>
      </div>

      {PAYLOAD.fail_cases_md && (
        <div className="card">
          <h2>fail_cases.md</h2>
          <div className="fail-md">{PAYLOAD.fail_cases_md}</div>
        </div>
      )}

      <div className="card">
        <h2>Per-question ({filtered.length} of {records.length})</h2>
        <div className="toolbar">
          <input type="text" placeholder="Search question / answer / gt…"
                 value={search} onChange={e => setSearch(e.target.value)}/>
          <select value={doc} onChange={e => setDoc(e.target.value)}>
            <option value="">all docs</option>
            {docs.map(d => <option key={d} value={d}>{d}</option>)}
          </select>
          <span className="count">{filtered.length} shown</span>
        </div>
        <table>
          <thead><tr>
            <th style={{width:60}}>doc</th>
            <th style={{width:130}}>category</th>
            <th>question</th>
            <th style={{width:120}}>bucket</th>
            <th style={{width:50}}>rank</th>
            <th style={{width:70}}>elem_rec</th>
            <th style={{width:70}}>num</th>
            <th style={{width:70}}>sub</th>
          </tr></thead>
          <tbody>
            {filtered.map((r, i) => {
              const expandedKey = r.question_id || i;
              const isExp = expanded === expandedKey;
              const det = r.deterministic || {};
              const fr = det.first_evidence_rank;
              const ratioYes = (v) => v === 1 ? 'tag-yes' : v === 0 ? 'tag-no' : '';
              return [
                <tr key={'r' + i} className={isExp ? 'expanded' : ''}
                    onClick={() => setExpanded(isExp ? null : expandedKey)}>
                  <td><span className={'badge tag-' + (r.doc_id?.startsWith('pj') ? 'pj' : 'f1')}>{r.doc_id}</span></td>
                  <td><span className="badge tag-cat">{r._meta?.reasoning_type || '?'}</span></td>
                  <td className="q">{r.query}</td>
                  <td><span className={'badge ' + (BUCKETS[r._bucket]?.cls)}>{BUCKETS[r._bucket]?.label}</span></td>
                  <td>{fr === null || fr === undefined ? '—' : fr}</td>
                  <td className={ratioYes(det.element_recall)}>{fmtNum(det.element_recall)}</td>
                  <td className={ratioYes(det.numeric_match)}>{fmtNum(det.numeric_match)}</td>
                  <td className={ratioYes(det.substring_match)}>{fmtNum(det.substring_match)}</td>
                </tr>,
                isExp && <tr key={'d' + i}><td colSpan="8" className="detail">
                  <div className="detail-grid">
                    <div className="detail-block">
                      <h3>Question</h3>
                      <pre>{r.query}</pre>
                      <h3 style={{marginTop:8}}>Ground truth</h3>
                      <pre>{r.ground_truth}</pre>
                      <h3 style={{marginTop:8}}>Generated answer</h3>
                      <pre>{r.answer}</pre>
                    </div>
                    <div className="detail-block">
                      <h3>Evidence chunks (gold)</h3>
                      <ul>{(r.evidence_chunk_ids || []).map((c, j) => <li key={j}>{c}</li>)}</ul>
                      <h3 style={{marginTop:8}}>Retrieved top-10</h3>
                      <ul>{(r.retrieved_chunk_ids || []).map((c, j) => {
                        const cross = docOf(c) !== r.doc_id;
                        const hit = (r.evidence_chunk_ids || []).includes(c);
                        return <li key={j} className={hit ? 'hit' : (cross ? 'cross' : '')}>
                          [{j+1}] {c}{hit ? ' ✓' : ''}{cross ? ' (cross-doc)' : ''}
                        </li>;
                      })}</ul>
                      <h3 style={{marginTop:8}}>Latency</h3>
                      <pre>{`retrieval ${r.latency?.retrieval_ms || '?'}ms · gen ${r.latency?.generation_ms || '?'}ms · e2e ${r.latency?.e2e_ms || '?'}ms`}</pre>
                    </div>
                  </div>
                </td></tr>
              ];
            })}
          </tbody>
        </table>
      </div>

      <div className="meta" style={{textAlign:'center',marginTop:10}}>
        Generated by <code>rag-cli eval preview</code> ·
        bucket logic mirrors <a href="../../CLAUDE.md">CLAUDE.md</a> "Fail-case analysis"
      </div>
    </div>
  );
};

ReactDOM.createRoot(document.getElementById('root')).render(<App/>);
</script>
</body>
</html>
"""
