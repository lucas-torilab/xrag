"""Exploratory data analysis over a chunks.json artifact.

Surfaces stats that map to actionable chunker / upstream knobs:

- **Size distribution** — calibrate ``chunk_token_size``; find too-small / too-big chunks.
- **Heading hierarchy** — detect Unstructured ``category_depth=0`` flattening.
- **Tables w/ context** — verify ``table_context_size`` / ``table_neighbor_count``
  produced retrievable table chunks.
- **Parent / child structure** — see if sections are balanced.
- **Element coverage** — confirm no parser elements were dropped or duplicated.
- **Content smells** — empty, near-empty, exact duplicates.
- **Page number coverage** — flag docx page-number gaps (upstream parser issue).

The chunks file can be any xrag-produced ``chunks.json`` shape; the
analysis normalizes it through the shared chunk boundary first.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from xrag.pipelines.helpers import flatten_chunks

_WORD_RE = re.compile(r"\S+")
_TOKEN_BUCKETS = [
    (0, 20),
    (20, 50),
    (50, 200),
    (200, 500),
    (500, 1000),
    (1000, 2000),
    (2000, 10**9),
]
_TOKEN_BUCKET_LABELS = ["<20", "20-50", "50-200", "200-500", "500-1000", "1000-2000", ">2000"]


def estimate_tokens(text: str) -> int:
    """Whitespace-word count; matches ``section_token._estimate_tokens``."""
    if not text:
        return 0
    return max(1, len(_WORD_RE.findall(text)))


def _resolve_chunks_file(input_path: Path) -> Path:
    """Accept either chunks.json directly or a directory containing it."""
    if input_path.is_dir():
        candidate = input_path / "chunks.json"
        if not candidate.exists():
            raise FileNotFoundError(f"no chunks.json found in {input_path}")
        return candidate
    return input_path


def _load_chunks(path: Path) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Return (per-doc map, flat list)."""
    flat = flatten_chunks(json.loads(path.read_text()))
    per_doc: dict[str, list[dict[str, Any]]] = {}
    for chunk in flat:
        doc_id = str(chunk.get("doc_id") or "unknown")
        per_doc.setdefault(doc_id, []).append(chunk)
    return per_doc, flat


def _percentiles(values: list[int | float]) -> dict[str, float]:
    if not values:
        return {"min": 0, "p50": 0, "p95": 0, "max": 0, "mean": 0}
    sorted_vals = sorted(values)
    n = len(sorted_vals)

    def pct(p: float) -> float:
        if n == 1:
            return float(sorted_vals[0])
        k = (n - 1) * p / 100.0
        f = int(k)
        c = min(f + 1, n - 1)
        return float(sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f]))

    return {
        "min": float(sorted_vals[0]),
        "p50": pct(50),
        "p95": pct(95),
        "max": float(sorted_vals[-1]),
        "mean": float(statistics.mean(sorted_vals)),
    }


def _histogram(values: list[int]) -> dict[str, int]:
    counts = {label: 0 for label in _TOKEN_BUCKET_LABELS}
    for v in values:
        for (lo, hi), label in zip(_TOKEN_BUCKETS, _TOKEN_BUCKET_LABELS, strict=False):
            if lo <= v < hi:
                counts[label] += 1
                break
    return counts


def _size_stats(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    token_counts = [estimate_tokens(c.get("content") or "") for c in chunks]
    char_counts = [len(c.get("content") or "") for c in chunks]
    by_type: dict[str, dict[str, Any]] = {}
    for kind in ("section", "text", "table"):
        type_chunks = [c for c in chunks if c.get("chunk_type") == kind]
        if not type_chunks:
            continue
        by_type[kind] = {
            "count": len(type_chunks),
            "tokens": _percentiles([estimate_tokens(c.get("content") or "") for c in type_chunks]),
            "chars": _percentiles([len(c.get("content") or "") for c in type_chunks]),
        }
    return {
        "tokens": _percentiles(token_counts),
        "chars": _percentiles(char_counts),
        "token_buckets": _histogram(token_counts),
        "tiny_chunks": sum(1 for v in token_counts if v < 20),
        "huge_chunks": sum(1 for v in token_counts if v > 2000),
        "by_type": by_type,
    }


def _outliers(chunks: list[dict[str, Any]], top_n: int = 5) -> list[dict[str, Any]]:
    """Largest chunks by char count — gives you exact chunk_ids to inspect."""
    sized = [
        {
            "chunk_id": c.get("chunk_id"),
            "chunk_type": c.get("chunk_type"),
            "chars": len(c.get("content") or ""),
            "tokens": estimate_tokens(c.get("content") or ""),
            "heading_path": c.get("heading_path"),
        }
        for c in chunks
    ]
    sized.sort(key=lambda r: -r["chars"])
    return sized[:top_n]


def _cap_violations(chunks: list[dict[str, Any]], cap_chars: int) -> dict[str, Any]:
    """Count chunks exceeding the configured ``section_content_max_chars`` cap.

    Splits the count by chunk_type so it's clear whether the leak is on parents
    (where the cap is applied today) or children (where it isn't).
    """
    over: dict[str, int] = {}
    for c in chunks:
        if len(c.get("content") or "") > cap_chars:
            t = str(c.get("chunk_type") or "?")
            over[t] = over.get(t, 0) + 1
    return {"cap_chars": cap_chars, "by_type": over, "total": sum(over.values())}


def _separator_inventory(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Count splitter-relevant separators inside text-typed chunks.

    Surfaces what a future splitter can actually rely on. Was this corpus
    joined with ``\\n\\n``? Just ``\\n``? Sentence-only? Decides Option-A
    separator hierarchy.
    """
    text_chunks = [c for c in chunks if c.get("chunk_type") == "text"]
    if not text_chunks:
        return {}
    counts = {"double_newline": 0, "single_newline": 0, "sentence_period": 0}
    for c in text_chunks:
        text = c.get("content") or ""
        counts["double_newline"] += text.count("\n\n")
        counts["single_newline"] += text.count("\n")
        counts["sentence_period"] += text.count(". ")

    line_units: list[int] = []
    sentence_units: list[int] = []
    for c in text_chunks:
        text = c.get("content") or ""
        for u in text.split("\n"):
            u = u.strip()
            if u:
                line_units.append(len(u))
        for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")):
            s = s.strip()
            if s:
                sentence_units.append(len(s))
    return {
        "separator_counts": counts,
        "line_unit_chars": _percentiles(line_units),
        "sentence_chars": _percentiles(sentence_units),
        "lines": len(line_units),
        "sentences": len(sentence_units),
    }


def _heading_stats(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    paths = [tuple(c.get("heading_path") or []) for c in chunks]
    depths = [len(p) for p in paths]
    non_empty = sum(1 for p in paths if p)
    default_only = sum(1 for p in paths if p == ("Document",))
    depth_dist = Counter(depths)
    path_counter = Counter(" > ".join(p) for p in paths if p)
    common_paths = path_counter.most_common(10)
    return {
        "with_heading_path": non_empty,
        "default_only": default_only,
        "depth_distribution": dict(sorted(depth_dist.items())),
        "max_depth": max(depths) if depths else 0,
        "unique_paths": len(path_counter),
        "top_paths": [{"path": p, "count": n} for p, n in common_paths],
    }


def _table_stats(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    tables = [c for c in chunks if c.get("chunk_type") == "table"]
    if not tables:
        return {"count": 0}
    pre = [estimate_tokens(c.get("pre_text") or "") for c in tables]
    post = [estimate_tokens(c.get("post_text") or "") for c in tables]
    body = [estimate_tokens(c.get("table_text") or c.get("content") or "") for c in tables]
    no_pre = sum(1 for v in pre if v == 0)
    no_post = sum(1 for v in post if v == 0)
    naked = sum(1 for c in tables if not (c.get("pre_text") or c.get("post_text")))
    no_heading = sum(1 for c in tables if not c.get("heading_path"))
    has_html = sum(1 for c in tables if c.get("table_html"))
    has_md = sum(1 for c in tables if c.get("table_text_markdown"))
    return {
        "count": len(tables),
        "pre_text_tokens": _percentiles(pre),
        "post_text_tokens": _percentiles(post),
        "body_tokens": _percentiles(body),
        "missing_pre_context": no_pre,
        "missing_post_context": no_post,
        "naked_no_context": naked,
        "no_heading_path": no_heading,
        "has_table_html": has_html,
        "has_table_markdown": has_md,
    }


def _parent_child_stats(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {c["chunk_id"]: c for c in chunks if c.get("chunk_id")}
    parents = [c for c in chunks if c.get("chunk_type") == "section"]
    children = [c for c in chunks if c.get("parent_chunk_id")]
    children_per_parent: list[int] = [len(c.get("child_chunk_ids") or []) for c in parents]
    orphan_parents = sum(1 for n in children_per_parent if n == 0)
    broken_parent_refs = sum(1 for c in children if c.get("parent_chunk_id") not in by_id)
    return {
        "parents": len(parents),
        "children": len(children),
        "children_per_parent": _percentiles(children_per_parent),
        "orphan_parents": orphan_parents,
        "broken_parent_refs": broken_parent_refs,
    }


def _element_coverage(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    chunks_per_element: Counter[str] = Counter()
    for c in chunks:
        # Skip parent sections to avoid double-counting (their children carry the same ids).
        if c.get("chunk_type") == "section":
            continue
        for eid in c.get("source_element_ids") or []:
            chunks_per_element[eid] += 1
    if not chunks_per_element:
        return {"unique_elements": 0}
    duplications = [n for n in chunks_per_element.values() if n > 1]
    return {
        "unique_elements": len(chunks_per_element),
        "elements_in_multiple_chunks": len(duplications),
        "max_chunks_per_element": max(chunks_per_element.values()),
        "mean_chunks_per_element": round(
            sum(chunks_per_element.values()) / len(chunks_per_element), 3
        ),
    }


def _content_smells(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    empty = 0
    near_empty = 0  # only whitespace / punctuation
    seen_content: dict[str, int] = {}
    duplicates = 0
    only_punct = re.compile(r"^[\s\W_]*$")
    for c in chunks:
        text = (c.get("content") or "").strip()
        if not text:
            empty += 1
            continue
        if only_punct.fullmatch(text):
            near_empty += 1
        # Use a hash of stripped lowercased content for dup detection.
        key = re.sub(r"\s+", " ", text.lower())[:1024]
        if key in seen_content:
            duplicates += 1
        else:
            seen_content[key] = 1
    return {
        "empty": empty,
        "near_empty": near_empty,
        "exact_duplicates": duplicates,
    }


def _page_number_coverage(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    pages = [c.get("page_number") for c in chunks]
    has_page = [p for p in pages if isinstance(p, int)]
    return {
        "with_page_number": len(has_page),
        "without_page_number": sum(1 for p in pages if p is None),
        "page_range": [min(has_page), max(has_page)] if has_page else None,
    }


def _per_doc_summary(per_doc: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [
        {
            "doc_id": doc_id,
            "chunks": len(chunks),
            "by_type": dict(Counter(c.get("chunk_type") for c in chunks)),
        }
        for doc_id, chunks in per_doc.items()
    ]


def run_chunk_eda(input_path: Path, top_n_outliers: int = 5) -> dict[str, Any]:
    """Analyze a chunks.json artifact and return a stats report.

    Args:
        input_path: Path to a chunks.json file or a directory containing one.
        top_n_outliers: How many of the largest chunks to surface with chunk_id.

    Returns:
        Dict with every analysis section keyed by name.
    """
    chunks_file = _resolve_chunks_file(input_path)
    per_doc, flat = _load_chunks(chunks_file)
    # Resolve the configured cap so cap-violation reporting reflects the
    # active settings, not a hard-coded constant.
    try:
        from xrag.config.settings import get_settings

        cap_chars = int(get_settings().section_content_max_chars)
    except Exception:
        cap_chars = 1500
    return {
        "input": str(chunks_file),
        "config": {"section_content_max_chars": cap_chars},
        "totals": {
            "chunks": len(flat),
            "docs": len(per_doc),
            "by_type": dict(Counter(c.get("chunk_type") for c in flat)),
            "by_strategy": dict(Counter(c.get("chunk_strategy") for c in flat)),
        },
        "per_doc": _per_doc_summary(per_doc),
        "size": _size_stats(flat),
        "outliers": _outliers(flat, top_n=top_n_outliers),
        "cap_violations": _cap_violations(flat, cap_chars=cap_chars),
        "separators": _separator_inventory(flat),
        "headings": _heading_stats(flat),
        "tables": _table_stats(flat),
        "parent_child": _parent_child_stats(flat),
        "elements": _element_coverage(flat),
        "smells": _content_smells(flat),
        "pages": _page_number_coverage(flat),
    }


def render_report(report: dict[str, Any]) -> str:
    """Render the report dict as a terminal-friendly text block."""
    lines: list[str] = []

    def hdr(title: str) -> None:
        lines.append("")
        lines.append(f"=== {title} ===")

    def kv(label: str, value: Any, indent: int = 2) -> None:
        lines.append(f"{' ' * indent}{label:30s} {value}")

    lines.append(f"Input: {report['input']}")

    hdr("Totals")
    t = report["totals"]
    kv("chunks", t["chunks"])
    kv("docs", t["docs"])
    kv("by_type", t["by_type"])
    kv("by_strategy", t["by_strategy"])

    hdr("Per-doc")
    for d in report["per_doc"]:
        lines.append(f"  {d['doc_id']:40s} chunks={d['chunks']:<4} by_type={d['by_type']}")

    hdr("Size (tokens = whitespace words)")
    s = report["size"]
    tk = s["tokens"]
    ch = s["chars"]
    kv(
        "tokens.min/p50/p95/max",
        f"{tk['min']:.0f} / {tk['p50']:.0f} / {tk['p95']:.0f} / {tk['max']:.0f}",
    )
    kv(
        "chars .min/p50/p95/max",
        f"{ch['min']:.0f} / {ch['p50']:.0f} / {ch['p95']:.0f} / {ch['max']:.0f}",
    )
    kv("tokens.mean / chars.mean", f"{tk['mean']:.1f} / {ch['mean']:.1f}")
    kv("tiny (<20 tokens)", s["tiny_chunks"])
    kv("huge (>2000 tokens)", s["huge_chunks"])
    lines.append("  token histogram:")
    for label, n in s["token_buckets"].items():
        bar = "█" * min(40, n)
        lines.append(f"    {label:>10s}  {n:>4}  {bar}")
    if s.get("by_type"):
        lines.append("  by chunk_type:")
        for kind, st in s["by_type"].items():
            t_, c_ = st["tokens"], st["chars"]
            lines.append(
                f"    {kind:7s} n={st['count']:<4} "
                f"tokens p50/p95/max={t_['p50']:.0f}/{t_['p95']:.0f}/{t_['max']:.0f}  "
                f"chars p50/p95/max={c_['p50']:.0f}/{c_['p95']:.0f}/{c_['max']:.0f}"
            )

    cap_chars = report["config"]["section_content_max_chars"]
    hdr(f"Cap violations (section_content_max_chars={cap_chars})")
    cv = report["cap_violations"]
    kv("total chunks over cap", cv["total"])
    if cv["by_type"]:
        for k, v in cv["by_type"].items():
            kv(f"  by_type[{k}]", v, indent=2)

    hdr(f"Top {len(report['outliers'])} largest chunks (by char count)")
    for o in report["outliers"]:
        path = " > ".join(o["heading_path"] or [])[:60]
        lines.append(
            f"  {o['chunk_id']:36s} type={o['chunk_type']:7s} "
            f"chars={o['chars']:5d}  tokens={o['tokens']:4d}  {path}"
        )

    sep = report.get("separators") or {}
    if sep:
        hdr("Internal separators (text-typed chunks only)")
        sc = sep["separator_counts"]
        kv("'\\n\\n' occurrences", sc["double_newline"])
        kv("'\\n'   occurrences", sc["single_newline"])
        kv("'. '   occurrences", sc["sentence_period"])
        lu = sep["line_unit_chars"]
        sn = sep["sentence_chars"]
        kv("line units (n)", sep["lines"])
        kv(
            "  line p50/p95/max (chars)",
            f"{lu['p50']:.0f} / {lu['p95']:.0f} / {lu['max']:.0f}",
        )
        kv("sentences (n)", sep["sentences"])
        kv(
            "  sentence p50/p95/max",
            f"{sn['p50']:.0f} / {sn['p95']:.0f} / {sn['max']:.0f}",
        )

    hdr("Heading hierarchy")
    h = report["headings"]
    kv("with_heading_path", h["with_heading_path"])
    kv("default 'Document' only", h["default_only"])
    kv("max_depth", h["max_depth"])
    kv("depth_distribution", h["depth_distribution"])
    kv("unique_paths", h.get("unique_paths", "-"))
    if h["top_paths"]:
        lines.append("  top heading paths:")
        for p in h["top_paths"][:5]:
            lines.append(f"    [{p['count']:>3}] {p['path']}")

    hdr("Tables")
    tb = report["tables"]
    if tb.get("count", 0) == 0:
        kv("count", 0)
    else:
        body = tb["body_tokens"]
        pre = tb["pre_text_tokens"]
        post = tb["post_text_tokens"]
        kv("count", tb["count"])
        kv(
            "body_tokens p50/p95/max",
            f"{body['p50']:.0f} / {body['p95']:.0f} / {body['max']:.0f}",
        )
        kv("pre_text_tokens p50/p95", f"{pre['p50']:.0f} / {pre['p95']:.0f}")
        kv("post_text_tokens p50/p95", f"{post['p50']:.0f} / {post['p95']:.0f}")
        kv("missing_pre_context", tb["missing_pre_context"])
        kv("missing_post_context", tb["missing_post_context"])
        kv("naked (no pre+post)", tb["naked_no_context"])
        kv("no_heading_path", tb["no_heading_path"])
        kv("has_table_html", tb["has_table_html"])
        kv("has_table_markdown", tb["has_table_markdown"])

    hdr("Parent / child")
    pc = report["parent_child"]
    cpp = pc["children_per_parent"]
    kv("parents", pc["parents"])
    kv("children", pc["children"])
    kv(
        "children_per_parent p50/p95/max",
        f"{cpp['p50']:.0f} / {cpp['p95']:.0f} / {cpp['max']:.0f}",
    )
    kv("orphan_parents", pc["orphan_parents"])
    kv("broken_parent_refs", pc["broken_parent_refs"])

    hdr("Element coverage")
    el = report["elements"]
    kv("unique_elements", el.get("unique_elements", 0))
    if el.get("unique_elements"):
        kv("elements_in_multiple_chunks", el["elements_in_multiple_chunks"])
        kv("max_chunks_per_element", el["max_chunks_per_element"])
        kv("mean_chunks_per_element", el["mean_chunks_per_element"])

    hdr("Content smells")
    sm = report["smells"]
    kv("empty", sm["empty"])
    kv("near_empty (whitespace/punct only)", sm["near_empty"])
    kv("exact_duplicates", sm["exact_duplicates"])

    hdr("Pages")
    pg = report["pages"]
    kv("with_page_number", pg["with_page_number"])
    kv("without_page_number", pg["without_page_number"])
    kv("page_range", pg["page_range"])

    hdr("Hints")
    _emit_hints(lines, report)

    return "\n".join(lines) + "\n"


def _emit_hints(lines: list[str], report: dict[str, Any]) -> None:
    """Surface concrete next-step hints based on what the data shows."""
    h: list[str] = []
    s = report["size"]
    if s["tiny_chunks"] > 0.1 * report["totals"]["chunks"]:
        h.append(
            f"  • {s['tiny_chunks']} chunks <20 tokens — these will rarely retrieve usefully. "
            "Consider raising chunk_token_size or merging short children with parent."
        )
    if s["huge_chunks"]:
        h.append(
            f"  • {s['huge_chunks']} chunks >2000 tokens — risk of truncation by embedding model. "
            "Tighten chunk_token_size or enable splitting."
        )

    hd = report["headings"]
    if hd["max_depth"] <= 1:
        h.append(
            "  • All chunks are at heading depth ≤1. Likely Unstructured "
            "category_depth=0 flattening — consider title_hierarchy chunker "
            "to recover structure from text patterns."
        )

    tb = report["tables"]
    if tb.get("count"):
        if tb["naked_no_context"]:
            naked = tb["naked_no_context"]
            total = tb["count"]
            h.append(
                f"  • {naked}/{total} table chunks have no pre/post context — "
                "raise table_context_size (section_token) "
                "or table_neighbor_count (section_table)."
            )
        if tb["no_heading_path"]:
            h.append(
                f"  • {tb['no_heading_path']} tables lack a heading_path — they will be "
                "hard to disambiguate by section. Check upstream Title detection."
            )

    pc = report["parent_child"]
    if pc["broken_parent_refs"]:
        h.append(f"  • {pc['broken_parent_refs']} children point at non-existent parents (bug).")
    if pc["orphan_parents"]:
        h.append(
            f"  • {pc['orphan_parents']} section parents have no children — they may be "
            "header-only and not retrievable on their own."
        )

    sm = report["smells"]
    if sm["empty"] or sm["near_empty"]:
        h.append(
            f"  • {sm['empty']} empty + {sm['near_empty']} near-empty chunks — "
            "drop them before indexing."
        )
    if sm["exact_duplicates"]:
        h.append(f"  • {sm['exact_duplicates']} exact-duplicate chunks — wastes index budget.")

    pg = report["pages"]
    total = report["totals"]["chunks"]
    if pg["without_page_number"] > 0.5 * total:
        h.append(
            f"  • {pg['without_page_number']}/{total} chunks lack page_number — "
            "common docx limitation; affects citations."
        )

    cv = report.get("cap_violations") or {}
    if cv.get("total"):
        cap = cv.get("cap_chars")
        by_t = cv.get("by_type") or {}
        # Tables are intentionally not split — their HTML/markdown structure
        # is meaningful as a whole. Only flag a leak when section/text
        # children breach the cap, since those are what the cap targets.
        non_table_breach = sum(v for k, v in by_t.items() if k != "table")
        if non_table_breach:
            h.append(
                f"  • {non_table_breach} non-table chunks exceed "
                f"section_content_max_chars={cap} (by_type={by_t}). "
                "Section parents and text children should be capped."
            )

    sep = report.get("separators") or {}
    if sep:
        sc = sep["separator_counts"]
        if sc["double_newline"] == 0 and sc["single_newline"] > 0:
            h.append(
                "  • Text content has zero '\\n\\n' separators; only '\\n'. "
                "Any recursive splitter must use '\\n' (not '\\n\\n') as the "
                "primary boundary, with sentence ('. ') as fallback."
            )

    if not h:
        lines.append("  No issues flagged.")
        return
    lines.extend(h)
