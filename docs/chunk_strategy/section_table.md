# `section_table` Chunker — Full Logic Spec

A reference describing exactly what `SectionTableChunker` does, in
order, against a normalized element list. Companion to the high-level
[`docs/chunker.md`](../chunker.md). All behavior described below
matches the implementation in
[`xrag/core/chunker/section_table.py`](../../xrag/core/chunker/section_table.py)
unless explicitly noted as an aspiration.

---

## 1. Purpose

Given a flat list of parser elements (after `parser preprocess`),
emit a parent/child chunk tree where:

- **Parent** chunks (`chunk_type=section`) represent one logical
  document section, keyed by its `heading_path`.
- **Child** chunks under each parent are either:
  - `chunk_type=text` — a flush of consecutive prose elements,
    capped at `section_content_max_chars`.
  - `chunk_type=table` — exactly one table element, plus the ±N
    text elements immediately adjacent (`pre_text` / `post_text`).
- Every chunk carries the section's `heading_path` for retrieval-time
  context.

It is the **safest baseline chunker** in the repo: char-budgeted
(no token approximation), no regex-based heading inference, no
sliding-window overlap. Predictable, low-variance output.

## 2. Interface contract

```python
class SectionTableChunker(BaseChunker):
    def run(
        self,
        doc_id: str | None,
        elements: list[dict[str, Any]],
        options: dict[str, Any],
    ) -> list[dict[str, Any]]: ...
```

**Input shape**: each element is a dict matching Unstructured's
post-preprocess record:

```jsonc
{
  "type": "NarrativeText" | "Title" | "Header" | "ListItem" | "Table" | ...,
  "text": "...",
  "element_id": "<hex>",
  "metadata": {
    "category_depth": 0,            // optional, may be missing
    "page_number": 12,              // optional
    "text_as_html": "<table>...",   // tables only
    ...
  }
}
```

**Output shape**: a flat list of chunks. Parent (`section`) chunks
come first in `chunk_id` order, followed by their children in
emission order. See §6 for the per-chunk schema.

**Configuration**: `options` is currently unused (`{}`). All knobs
live on the global `Settings` object (see §7).

## 3. Element classification

Three disjoint sets drive the dispatch:

```python
_TEXT_TYPES = {
    "NarrativeText", "ListItem", "Title", "Header",
    "Text", "UncategorizedText", "Address", "EmailAddress",
}
_NON_CONTENT_TYPES = {
    "Image", "FigureCaption", "PageBreak",
    "Footer", "PageFooter", "PageHeader",
}
# Plus the explicit dispatch:
#   "Title" / "Header" → heading branch
#   "Table"            → table branch
```

Anything matching no set silently flushes the active text group and
moves on (defensive — currently unreachable because `_TEXT_TYPES`
covers most prose types).

## 4. The main loop — algorithmic outline

The whole pipeline is a single pass over `elements` with three
mutable state variables:

| State | Type | Lifetime |
|---|---|---|
| `section_contexts` | `dict[tuple[str, ...], dict]` keyed on `tuple(heading_path)` | full run |
| `current_heading_path` | `list[str]` | full run |
| `active_text_group` | `list[dict]` (pending text elements) | until next flush |

Pseudocode:

```text
for each element in elements:
    if Title/Header:
        if parenthetical-caption shaped:
            treat as body text → append to active_text_group, continue
        flush_text_group()
        depth = element.metadata.category_depth or 0
        current_heading_path = current_heading_path[:depth] + [text]
        register_section(current_heading_path, page=element.page)
        continue

    if Table:
        flush_text_group()
        emit table chunk (with ±N neighbor pre/post context)
        continue

    if non-content (Image, Footer, ...):
        flush_text_group()
        continue

    if text-type with non-empty text:
        active_text_group.append(element)
        continue

    flush_text_group()   # safety net for unknown types

flush_text_group()       # final group at EOF
```

After the loop, the output is `[ordered parents…, child chunks in
emission order]`. Parents are sorted by their numeric `chunk_id`
suffix so they appear in the order they were *first registered*.

## 5. Sub-routines in detail

### 5.1 `register_section(path, page_number)`

Idempotent: every section_path key resolves to **one** parent
record with one `chunk_id`. On first creation:

- If `path` is empty (Title/Header never seen yet), the heading_path
  becomes `["Document"]` so retrieval can still bin the chunk.
- The parent's initial `content` is the heading breadcrumb itself —
  e.g. `"Risk Factors > Market Risk"`. This is **placeholder text**;
  it gets replaced as `update_section_context` accumulates real
  body content.
- `page_number` defaults to whatever the heading element carried
  (or `None`).

On a subsequent visit to the same `path`:

- If the existing parent has `page_number=None` and the new visit
  has a real page, fill it in (helps when the first heading at a
  path was on a page-less DOCX element).

This means **same-heading-path sections merge across the document**.
If "Risk Factors > Market Risk" appears at page 12 and again at page
27, both contribute to one parent, and the children from both
visits attach to that parent.

### 5.2 `update_section_context(path, text, element_ids)`

Builds the parent's body content from child flushes. Called from
both `flush_text_group` (with the joined text-child content) and
`_build_table_chunk` (with the table's `pre_text` or `table_text`).

Two key behaviors:

**Paragraph-level dedup** (commit history calls this F3):
- Split incoming `text` on `\n\n`.
- For each candidate paragraph, drop it if it already appears
  verbatim inside `section.content` (substring check).
- This matters because the table branch passes `pre_text` into the
  parent context, *and* the same neighbor-text elements were
  previously flushed by `flush_text_group` as a text child —
  paragraphs would otherwise duplicate inside the section body.

**Char budget**:
- After concatenation (heading breadcrumb + existing body + novel
  paragraphs), the result is truncated to `section_content_max_chars`
  (default 1500) and stripped.
- If existing content equals the heading-only placeholder, the body
  starts fresh as `"<heading_path joined>\n\n<novel text>"`.

Element IDs are appended to the parent's `source_element_ids` (with
de-duplication by string equality).

### 5.3 `flush_text_group()`

Drains `active_text_group` into one `text` child:

1. Normalize whitespace per element (`_normalize_whitespace`):
   collapse spaces/tabs into single space, collapse runs of
   ≥3 newlines into `\n\n`, strip outer whitespace.
2. Join non-empty texts with `\n` (single newline — note: not
   double-newline; the paragraph dedup uses `\n\n` boundaries).
3. If the joined content is empty, clear and return without emitting.
4. Determine `page_number` as the **first** element in the group
   that has a real `metadata.page_number`.
5. Resolve / register the section parent for `current_heading_path`.
6. Build the child chunk with `chunk_type="text"`, then:
   - Push its `chunk_id` onto the parent's `child_chunk_ids`.
   - Call `update_section_context(current_heading_path, content, element_ids)`
     so the parent body absorbs (deduped) the same content.
7. Clear `active_text_group`.

`token_count` is estimated from `len(re.findall(r"\S+", content))` —
whitespace-tokens, not BPE. Same heuristic as `section_token`, so
counts are comparable across chunkers.

### 5.4 `_build_table_chunk(...)`

One-table → one `table` chunk. Steps:

1. Determine `page_number` from the `Table` element's metadata.
2. Resolve / register the parent for `current_heading_path` so the
   table joins the right section.
3. Walk **backward** from `index − 1` collecting up to
   `table_neighbor_count` (default 2) `_TEXT_TYPES` elements as
   `pre_elements`. Stops at the first `Title` / `Header` /
   `Table` element (boundaries) or any unknown type. Skips
   non-content elements transparently.
4. Walk **forward** from `index + 1` the same way for
   `post_elements`.
5. Build the displayed `content` as a concatenation, in this order,
   of whichever parts are non-empty:
   ```
   Section: <heading > path>
   Pre-context:
   <pre_text>
   Table:
   <table_text>
   Post-context:
   <post_text>
   ```
   joined by blank lines (`\n\n`).
6. Convert `metadata.text_as_html` to Markdown via
   `table_html_to_markdown(html, fallback_text=table_text)`.
7. Stamp the chunk:
   - `chunk_type="table"`, `parent_chunk_id`, `heading_path`,
     `page_number`.
   - Carries **three views** of the table:
     - `table_html` — original (visual review).
     - `table_text` — flattened plaintext (retrieval baseline).
     - `table_text_markdown` — for LLM prompts.
   - `pre_text`, `post_text` (the joined neighbor-text strings).
   - `source_element_ids` = `[table.element_id, *pre.element_ids,
     *post.element_ids]`.
   - `token_count` from `_estimate_tokens(content)`.
8. Push the table chunk's `chunk_id` onto the parent's
   `child_chunk_ids`.
9. Call `update_section_context(heading_path, pre_text or table_text,
   source_element_ids)` so the parent body absorbs the table's
   neighborhood — *not* the table content itself, which would blow
   the char budget.

### 5.5 `_is_parenthetical_caption(text)`

Guards against a financial-doc-specific failure mode (commit F2):
parenthetical captions like `(Stated in U.S. Dollars ("US$"))` and
`(Continued)` get classified as `Title` by Unstructured's
hi_res_partition layer. Without this guard they would clobber
`heading_path`, pushing the real section heading
("Consolidated Balance Sheets") off the chunks that immediately
follow.

Detection: regex `^\(.*\)\.?$` against the stripped text
(min length 2). Matches anything fully wrapped in parentheses,
optionally with a trailing period. When matched, the element is
appended to `active_text_group` as body text instead of becoming a
heading.

### 5.6 `_heading_depth(element)`

Reads `metadata.category_depth` as a non-negative int. Returns 0 if
missing or negative. Used to compute the slice point when stacking
a new heading:

```python
current_heading_path = current_heading_path[:depth] + [title_text]
```

In practice, **Unstructured's DOCX/PDF output sets `category_depth=0`
for ~every Title** even when the document has nesting. So
`section_table` produces a 1-deep `heading_path` in most real
documents, even when "Risk Factors > Market Risk" is the visual
intent. This is **not** a bug in the chunker — it's an upstream
limitation, and the reason `title_hierarchy` exists.

## 6. Output schema

### 6.1 All chunks share

```jsonc
{
  "chunk_id": "<doc_id>:chunk:<n>",      // 1-indexed, monotonic per run
  "doc_id": "<doc_id>",
  "chunk_strategy": "section_table",
  "chunk_type": "section" | "text" | "table",
  "heading_path": ["..."],                // ≥ 1 entry; ["Document"] when no heading seen
  "content": "...",
  "source_element_ids": ["..."],
  "page_number": <int> | null,
  "parent_chunk_id": "<chunk_id>" | null,
  // RAGFlow-compat aliases stamped at the end:
  "docnm_kwd": "<doc_id-or-document>",
  "tag_kwd": ["<chunk_type>"],
  "doc_type_kwd": "table" | "text",
  "position_int": [<page>] | []
}
```

### 6.2 Section parent additions

```jsonc
{
  "chunk_type": "section",
  "parent_chunk_id": null,
  "child_chunk_ids": ["<chunk_id>", "..."]
}
```

The parent's `content` is `"<heading_path joined by '>'>\n\n<deduped novel
paragraphs>"` truncated to `section_content_max_chars`.

### 6.3 Text child additions

```jsonc
{
  "chunk_type": "text",
  "token_count": <int>   // whitespace-token estimate
}
```

### 6.4 Table child additions

```jsonc
{
  "chunk_type": "table",
  "table_html": "<table>...",
  "table_text": "Cash | $4,431,280 | $7,351,900",
  "table_text_markdown": "| Cash | $4,431,280 | $7,351,900 |\n| --- | --- | --- |",
  "pre_text": "...",      // joined neighbor text (above)
  "post_text": "...",     // joined neighbor text (below)
  "token_count": <int>
}
```

If `table_html` is missing or unparseable, `table_text_markdown`
falls back to `table_text`.

## 7. Knobs

All shipped knobs live on `Settings` (`xrag/config/settings.py`).
The `chunker.options` block in YAML is currently `{}`.

| Setting | Default | Effect |
|---|---:|---|
| `section_content_max_chars` | 1500 | Char cap on each section parent's `content` (computed in `update_section_context`). Truncates from the right; deduped paragraphs go in first. |
| `table_neighbor_count` | 2 | How many text elements above/below a table to harvest as `pre_text` / `post_text`. Symmetric. |

Per-chunker `options` are accepted but not consumed. Any unrecognized
key is silently ignored (no validation).

## 8. Order of guarantees

What you can rely on, run-to-run:

- **Determinism within a run.** Given identical input elements,
  output is byte-identical except for any external IDs the parser
  added.
- **`chunk_id` deterministic within a run.** Format
  `<doc_id>:chunk:<n>` where `n` is a 1-indexed counter incremented
  by every `next_chunk_id()` call. Order of increments is:
  parent registrations interleaved with children as they're
  emitted.
- **Parents before children in output**, sorted by parent's own
  `chunk_id` numeric suffix. Children follow in *emission* order
  (which is document order, modulo same-heading merging).
- **`source_element_ids` is unique-preserved-order.** The first
  occurrence wins; subsequent dupes are dropped via membership
  check.
- **`heading_path` is never empty.** Falls back to `["Document"]`
  before the first heading is seen.

What you can **not** rely on:

- **Cross-run chunk_id stability.** Re-chunking the same elements
  under a slightly different parser preprocess pass can shift IDs.
  Treat them as opaque and regenerate downstream artifacts.
- **`parent_chunk_id` integrity across re-chunks.** Same reason.
- **Stable child order under same-heading merge.** When a section is
  visited twice (e.g. heading repeats on page 5 and page 27),
  children attach in document order — which matches authorial
  intent, but is *not* sorted by page or any explicit key.

## 9. Edge cases handled

| Case | Behavior |
|---|---|
| No headings in the document | Everything falls under `["Document"]` parent; one parent chunk, N text children. |
| Heading immediately followed by another heading (no body) | Two parents created, both empty-bodied (just the breadcrumb placeholder), no text children. |
| Heading text is empty/whitespace | Falls back to the element type name (`"Title"` or `"Header"`) as the heading text. |
| `category_depth = 5` when current heading_path has length 2 | New path becomes `current_heading_path[:5] + [text]` = `current_heading_path + [text]` (slice is no-op when shorter than depth). Effectively appends. |
| Two consecutive identical paragraphs | Deduped at paragraph granularity by `update_section_context` (parent body) but **not** in the text child itself. |
| Parenthetical-caption Title | Treated as body text via `_is_parenthetical_caption`; preserves the *real* preceding heading. |
| Table with no neighbors (start/end of doc, sandwiched between headings) | `pre_text` / `post_text` empty strings; chunk still emitted with the table content. |
| Table with `text_as_html=None` | `table_text_markdown` falls back to flat `table_text`. |
| Image / FigureCaption | Currently dropped. Triggers a `flush_text_group()` first (so a partially-built text child is committed). |
| Final element is part of an open text group | Trailing `flush_text_group()` after the loop drains it. |

## 10. Limitations and known issues

- **One-level heading path** — Unstructured collapses depth in
  DOCX/PDF; `category_depth` is usually 0. Workaround: use
  `title_hierarchy` for documents with regex-detectable section
  conventions.
- **Char-budget, not token-budget.** A 1500-char section can be
  500–700 BPE tokens depending on language and tokenizer. For
  embedding models with hard token caps this is a soft upper bound,
  not a guarantee.
- **No sliding-window overlap.** Adjacent text children share no
  content. Boundary-context retrieval issues fall to the retriever
  / reranker.
- **Table cells.** Markdown conversion does not preserve
  rowspan/colspan; expect a flat 2D table.
- **Whitespace-token count.** `token_count` is a rough lower bound
  vs tiktoken.
- **No deduplication across families.** A parent and one of its
  children both contain the same paragraph — by design (parent is
  a summary), but it inflates top-k redundancy when both are
  vector-retrieved. Mitigate via `dedup_family=true` in retrieval
  options or `exclude_parents_from_index=true` at index time.
- **Image OCR text is dropped.** `Image` is in
  `_NON_CONTENT_TYPES`. Any text the parser extracted from an image
  is not preserved.

## 11. Worked example — minimal

Input elements (post-preprocess):

```jsonc
[
  {"type": "Title",        "text": "1. ORGANIZATION",        "element_id": "h1", "metadata": {"category_depth": 0, "page_number": 7}},
  {"type": "Title",        "text": "(a) Nature of operations","element_id": "h2", "metadata": {"category_depth": 1, "page_number": 7}},
  {"type": "NarrativeText","text": "Neksai Inc. (the \"Company\") was incorporated in Delaware on January 4, 2020.","element_id": "p1", "metadata": {"page_number": 7}},
  {"type": "NarrativeText","text": "(Stated in U.S. Dollars (\"US$\"))","element_id": "p2", "metadata": {"page_number": 8}},
  {"type": "Table",        "text": "Cash | $4,431,280 | $7,351,900","element_id": "t1", "metadata": {"page_number": 8, "text_as_html": "<table>...</table>"}}
]
```

Trace:

1. `Title "1. ORGANIZATION"` (depth 0) → flush (no-op), heading_path = `["1. ORGANIZATION"]`, register parent `<doc>:chunk:1`.
2. `Title "(a) Nature of operations"` (depth 1) → flush (no-op), heading_path = `["1. ORGANIZATION", "(a) Nature of operations"]`, register parent `<doc>:chunk:2`.
3. `NarrativeText "Neksai Inc. ..."` → append to `active_text_group`.
4. `NarrativeText "(Stated in U.S. Dollars ("US$"))"` → matches parenthetical-caption-shaped → still treated as text → append to `active_text_group`. *(Note: this only matters when the element type is `Title`/`Header`, the regex check is gated upstream. As a `NarrativeText`, it just goes to the group naturally.)*
5. `Table` → `flush_text_group()` emits `<doc>:chunk:3` (text child of parent 2) with the two prose paragraphs joined by `\n`. Then `_build_table_chunk` collects `p2` as `pre_elements` (1 element, less than max=2; stops at Title boundary backward). No `post_elements` (end of input). Emits `<doc>:chunk:4` (table child of parent 2).
6. End of input → final `flush_text_group()` no-op.

Output (4 chunks): two parents, one text child, one table child. Parent
2's `child_chunk_ids = ["<doc>:chunk:3", "<doc>:chunk:4"]`, parent 1
has no children.

## 12. Related code & docs

- High-level chunker comparison: [`docs/chunker.md`](../chunker.md).
- Sister chunkers:
  - [`xrag/core/chunker/section_token.py`](../../xrag/core/chunker/section_token.py)
    — token-budgeted children, RAGFlow-style delimiter parsing.
  - [`xrag/core/chunker/title_hierarchy.py`](../../xrag/core/chunker/title_hierarchy.py)
    — multi-level path recovery from text patterns.
- Retrieval-quality regression record (F2 caption guard, F3 paragraph
  dedup): [`docs/sub-plans/retrieval-quality-fixes.md`](../sub-plans/retrieval-quality-fixes.md).
- Chunker-level benchmark on this corpus: [`docs/BENCHMARK-chunk.md`](../BENCHMARK-chunk.md).
- Settings (budgets): [`xrag/config/settings.py`](../../xrag/config/settings.py)
  fields `section_content_max_chars`, `table_neighbor_count`.
- HTML→Markdown for tables: [`xrag/core/common/converter.py`](../../xrag/core/common/converter.py)
  `table_html_to_markdown(html, fallback_text=...)`.
