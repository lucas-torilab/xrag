# Chunker

This document describes the chunking subsystem used by `rag-cli chunk prepare`.

Chunking runs after parser preprocessing and writes retrieval-ready records without building an index:

```text
parsed/unstructured_elements.json
  → normalized/elements.json   (parser preprocess)
  → chunked/chunks.json        (chunk prepare)
```

## CLI

```bash
uv run python -m src.cli chunk prepare \
  --input data/artifacts/<run_id>/normalized/elements.json \
  --config configs/chunkers/section-table.yml
```

Pick a chunker by swapping the `--config` file:

- `configs/chunkers/section-table.yml`
- `configs/chunkers/section-token.yml`
- `configs/chunkers/title-hierarchy.yml`

Output:

```text
data/artifacts/<run_id>/chunked/chunks.json
```

## Code layout

```text
xrag/core/chunker/
├── base.py             # BaseChunker interface
├── factory.py          # provider → implementation
├── _title_levels.py    # shared level-resolver helpers
├── section_table.py    # SectionTableChunker
├── section_token.py    # SectionTokenChunker   (formerly "ragflow")
├── title_hierarchy.py  # TitleHierarchyChunker
└── review.py           # HTML chunk reviewer
```

`factory.build_chunker` resolves provider names, including these compatibility aliases:

| Config value | Resolves to |
|---|---|
| `current` | `section_table` |
| `ragflow` | `section_token` |

The orchestration pipeline is `xrag/pipelines/chunk_prepare.py`.

---

## The three chunkers at a glance

| Dimension | `section_table` | `section_token` | `title_hierarchy` |
|---|---|---|---|
| **Lineage** | Repo-native | Hybrid of RAGFlow's `naive_merge` (delimiter + token budget) + `HierarchyTitleChunker` (Title-based section grouping) + `TokenChunker` (media context) | Port of RAGFlow's `HierarchyTitleChunker` |
| **What it optimizes** | Predictable section + table retrieval | Token-budgeted child chunks under each section | Multi-level heading path inlined into each leaf |
| **Chunk shape** | Parent `section` + child `text` / `table` | Parent `section` + child `text` / `table` | Flat; one chunk per leaf-path (no parent/child) |
| **Heading source** | `metadata.category_depth` from Unstructured | Same | Regex-family detection from text + layout fallback on element type |
| **Hierarchy depth produced** | 1 (whatever `category_depth` says) | 1 (same) | Up to *N* where *N* = regex families + layout fallback |
| **Same-heading merge** | Yes — dict keyed on `tuple(heading_path)` | No — new group on every Title/Header | n/a (tree) |
| **Budget** | Char budget (`settings.section_content_max_chars`) on text children | Token budget (`chunk_token_size`) on text children | None; each leaf takes its whole body |
| **Custom delimiters** | No | Yes (RAGFlow backtick syntax, e.g. `` `\n\n` ``) | No |
| **Parent/child split option** | Always on (`section` + children) | Optional (`use_parent_child`) | Off |
| **Table chunk** | Own chunk + `table_neighbor_count` sibling elements as context | Own chunk + token-bounded sentence context (`table_context_size`) | Own chunk carrying the ambient heading stack |
| **Image chunk** | Dropped | Dropped | Own chunk with ambient heading stack |
| **Ancestor titles inlined into content** | Only section chunks; table chunks get a `Section:` prefix | Same as `section_table` | **Yes** — each leaf's content starts with ancestor titles |
| **Config** | `configs/chunkers/section-table.yml` | `configs/chunkers/section-token.yml` | `configs/chunkers/title-hierarchy.yml` |
| **`chunk_strategy` tag** | `"section_table"` | `"section_token"` | `"title_hierarchy"` |

*N* for `title_hierarchy` on the `ir_document` corpus = 3 with the shipped config: 2 regex families (`^\d+\.\s+[A-Z].*`, `^\([a-z]\)\s`) plus the layout fallback for `Title`-typed elements.

---

## `section_table`

### What

Section-aware chunker. Elements sharing a heading path are merged into a single logical section; each section emits one parent `section` chunk plus char-budgeted `text` and `table` children.

### How

1. Walks elements, tracking `heading_path` from `Title` / `Header` elements and `metadata.category_depth`.
2. A `section_contexts` dict keyed by `tuple(heading_path)` merges multiple visits of the same path into one parent section.
3. Non-table text accumulates into an active group; on every section change or `Table` / blocker element, the group flushes into a `text` child (capped by `settings.section_content_max_chars`).
4. Each `Table` emits a `table` child, with the previous/next `settings.table_neighbor_count` text elements attached as `pre_text` / `post_text`, and HTML converted to Markdown.

### Knobs

Both knobs accept a per-call YAML override (`chunker.options.<key>`) and fall back to global settings when omitted:

| YAML option (preferred) | Settings field | Default | Effect |
|---|---|---|---|
| `section_content_max_chars` | `settings.section_content_max_chars` | `1500` | Caps section-parent summaries AND text children. Oversized text children are split via line → sentence → word → hard-cut hierarchy. |
| `table_neighbor_count` | `settings.table_neighbor_count` | `2` | Number of sibling text elements attached as `pre_text` / `post_text` per table chunk. |

Override examples:

```yaml
# Per-config A/B in configs/chunkers/<name>.yml
chunker:
  provider: section_table
  options:
    section_content_max_chars: 2000
    table_neighbor_count: 3
```

```bash
# Or globally for one CLI run via env var
SECTION_CONTENT_MAX_CHARS=2000 uv run python -m src.cli chunk prepare ...
```

### When to use

- You want **parent-child retrieval** with stable section boundaries.
- You want **tables as first-class chunks with context**.
- You want the **safest, lowest-variance baseline** — no token approximation, no regex-based inference.

### When not to use

- You need multi-level heading propagation (use `title_hierarchy`).
- You want explicit **token budgets** on children (use `section_token`).

---

## `section_token`

### What

Section-aware chunker with **token-budgeted** child splits and RAGFlow-style custom delimiter support. It is **not** a straight port of `rag/app/naive.py`: `naive` flattens everything and emits a flat chunk list, while this chunker opens a new parent section on every `Title`/`Header` and emits parent + children. The section-grouping behavior is borrowed from RAGFlow's `rag/flow/chunker/title_chunker/`; the delimiter + token-budget merge is borrowed from `naive_merge`; the sentence-context attachment on tables is modeled after `TokenChunker._attach_context_to_media_chunks`.

### How

1. Walks elements, opens a new parent `section` on every `Title` / `Header`.
2. Under each section, collects ordered text units and table units; table units are held aside as their own children.
3. Text units are merged delimiter-first, then **split when the running token count would exceed `chunk_token_size`**. Tokens are estimated as whitespace-separated words (`~1 our-token ≈ 1.3 BPE tokens` — scale up when calibrating against RAGFlow's `chunk_token_num`, which uses tiktoken).
4. Optional second pass: if `use_parent_child` is set and `children_delimiters` is provided, each text child is split again on that secondary delimiter set.
5. Each table child attaches **sentence context** (pre and post) up to `table_context_size` tokens drawn from sibling text units.

> ⚠ **Delimiters must be backtick-wrapped.** `_compile_delimiter_pattern` (`section_token.py:362`) extracts only ``` `...` ``` entries via `re.finditer`. Plain strings like `"\n"` are **silently ignored** — the split pattern becomes empty, every section collapses into one unbounded text child, and `chunk_token_size` has no effect. Use `` "`\n`" ``, `` "`\n\n`" ``, `` "`. `" `` etc. This is a port gap vs. RAGFlow's `naive_merge`, which also supports plain chars as a char set. See *Current limitations*.

### Knobs

| Option | Code default | Effect |
|---|---|---|
| `chunk_token_size` | `512` | Target token budget (in whitespace-words) for each text child. Only triggers when a backtick delimiter produced more than one segment. |
| `delimiters` | `["\n"]` *(ignored — no backticks)* | Primary split boundaries. **Must be backtick-wrapped to take effect.** |
| `children_delimiters` | `[]` | Secondary delimiters for parent-child splitting. Same backtick requirement. |
| `use_parent_child` | `bool(children_delimiters)` | Explicit opt-in to the secondary split. No-op if `children_delimiters` has no backtick entries. |
| `table_context_size` | `128` | Pre/post token budget per table child. |

The shipped `configs/chunkers/section-token.yml` overrides these (`chunk_token_size: 128`, `table_context_size: 64`, `children_delimiters: ["`\n\n`"]`) to target smaller, finer-grained chunks. Keep this in mind when citing defaults from the code.

### When to use

- You want **token-sized children** for embeddings / retrieval with a fixed context window — **and** you are supplying backtick-wrapped delimiters. Without them, token budgeting is disabled.
- You want **custom delimiters** (e.g., `` `\n\n` `` for paragraph boundaries, `` `。` `` for CJK splits).
- You want RAGFlow's delimiter + token-budget merge with a parent-child section layer on top.

### When not to use

- You can't or won't use backtick delimiters — `chunk_token_size` will silently not apply; use `section_table` (char-capped, no delimiter config) or `title_hierarchy`.
- Heading hierarchy matters — same gap as `section_table` (one-level heading path only).
- Documents already have strong multi-level structure you want to preserve (use `title_hierarchy`).
- You need sliding-window overlap for prose retrieval — `overlapped_percent` is not ported (see *Current limitations*).

---

## `title_hierarchy`

### What

Infers a **multi-level section tree from heading text patterns**, emits one flat chunk per leaf-path with **ancestor titles inlined into the content**. Direct port of RAGFlow's `HierarchyTitleChunker`.

Why it exists: Unstructured sets `category_depth = 0` for nearly every Title in DOCX / PDF output. `section_table` and `section_token` therefore produce a `heading_path` of length 1 even when the document has real nesting. `title_hierarchy` reconstructs nesting from **text patterns** rather than upstream depth metadata.

### How

1. Map every element to a line record: `(text, doc_type_kwd, layout, element_id, page_number)`. `doc_type_kwd` is `"text"` / `"table"` / `"image"`.
2. **Resolve a numeric level for every record** (`_title_levels.resolve_frequency_levels`):
   - `select_level_group` picks the regex family in `options.levels` with the most hits across the corpus. The *i*-th pattern in the winning family becomes level *i*.
   - `match_regex_level` assigns that level when a text matches.
   - `match_layout_level` assigns `len(family) + 1` when no regex matches but the element type matches `section|title|head` (i.e. Unstructured `Title` / `Header` elements) and `not_title` accepts the text.
   - Everything else is tagged `BODY_LEVEL`.
3. `resolve_target_level(levels, hierarchy)` picks a cut depth; `hierarchy = null` (or `0`) uses the deepest observed level.
4. Build a section tree with a stack (`_ChunkNode.build_tree`). Records above the cut depth become tree nodes; records below become body attached to the current leaf.
5. **DFS emits one path per leaf** (`_ChunkNode._dfs`); `include_heading_content` switches between two path compositions (see knobs below).
6. Tables and images are intercalated in document order. Each non-text chunk carries the ambient heading stack at its position, so a table in the middle of `1. ORG > (a) Nature` gets that path stamped on it even though it breaks the tree.
7. Each chunk's `content` = concatenation of path records' texts with `\n`. `heading_path` = records whose level is `≤ target_level`.
8. If `root_chunk_as_heading = true` and more than one chunk exists, the first chunk's text is prepended to every sibling and the first chunk itself is dropped.

### Knobs

| Option | Default | Effect |
|---|---|---|
| `levels` | `[]` | List of regex families (`list[list[str]]`). The family with the most line hits wins. With no families, only the layout fallback applies. |
| `hierarchy` | `null` | 1-based cut depth. `null` / `0` = cut at the deepest observed level. |
| `include_heading_content` | `false` | `false`: ancestor bodies propagate into leaf content. `true`: every heading with its own body emits its own chunk; ancestors pass titles only. |
| `root_chunk_as_heading` | `false` | Prepend chunk #0 to every sibling and drop chunk #0. |

### When to use

- Documents have **clear title conventions** in the text itself (numbered sections, lettered sub-items, ALL-CAPS top-levels) that Unstructured flattens.
- You want **self-describing leaf chunks** — retrieval returns a chunk whose content already starts with `"1. SUMMARY ... > Basis of presentation ..."`.
- You want to **cut at a specific level** (e.g., `hierarchy: 1` for one chunk per top-level chapter) without restructuring the pipeline.

### When not to use

- Documents have no consistent title pattern and every heading is one-shot (regex family has too few hits → falls back to layout-only → resembles `section_table`).
- You need **parent-child retrieval semantics** — `title_hierarchy` emits a flat list of leaves.
- You need **token budgeting** on the leaf bodies — leaves take entire sub-section body as-is; cap indirectly via `hierarchy`.

---

## Chunk output schema

Every chunk includes:

```
chunk_id, doc_id, chunk_strategy, chunk_type, heading_path,
content, source_element_ids, page_number, parent_chunk_id
```

Section parents add: `child_chunk_ids`.

Table chunks add: `table_html`, `table_text`, `table_text_markdown`, `pre_text`, `post_text` (`section_table` / `section_token`) or just `table_html` / `table_text` / `table_text_markdown` (`title_hierarchy`).

`section_token` text children additionally include `token_count` where available.

### Example — `title_hierarchy` leaf text chunk

```json
{
  "chunk_id": "avatar_comments_doc:chunk:17",
  "doc_id": "avatar_comments_doc",
  "chunk_type": "text",
  "chunk_strategy": "title_hierarchy",
  "heading_path": ["1. ORGANIZATION", "(a) Nature of operations"],
  "content": "1. ORGANIZATION\n(a) Nature of operations\nNeksai Inc. (the \"Company\") was incorporated ...",
  "source_element_ids": ["t1", "t2", "n1"],
  "page_number": null,
  "parent_chunk_id": null
}
```

### Example — `section_token` table child

```json
{
  "chunk_id": "avatar_comments_doc:chunk:12",
  "doc_id": "avatar_comments_doc",
  "chunk_type": "table",
  "chunk_strategy": "section_token",
  "heading_path": ["CONSOLIDATED BALANCE SHEETS"],
  "content": "Section: CONSOLIDATED BALANCE SHEETS\n\nPre-context:\n...\n\nTable:\nCash | $4,431,280 | $7,351,900\n\nPost-context:\n...",
  "source_element_ids": ["table-element-1"],
  "page_number": 8,
  "parent_chunk_id": "avatar_comments_doc:chunk:11",
  "table_html": "<table>...</table>",
  "table_text": "Cash | $4,431,280 | $7,351,900",
  "table_text_markdown": "| Cash | $4,431,280 | $7,351,900 |\n| --- | --- | --- |",
  "pre_text": "",
  "post_text": "Giving retroactive effect to the issuance of 1 ordinary share..."
}
```

---

## Table representations

All three chunkers preserve three views of every table:

| Field | Use for |
|---|---|
| `table_html` | Visual review, debugging source extraction, future rendering |
| `table_text` | Baseline retrieval text, logs, quick inspection |
| `table_text_markdown` | LLM prompts, dataset generation, answer generation |

When `table_html` is missing or unparseable, Markdown falls back to `table_text`. Rowspan / colspan are intentionally not preserved — expect a flat table.

---

## Picking a chunker

Quick rule of thumb for the current codebase:

| You have / want | Use |
|---|---|
| DOCX / PDF with numbered or lettered section conventions (e.g. `1.`, `(a)`, all-caps chapters) | **`title_hierarchy`** — recovers the real heading path |
| Token-sized children for embeddings + RAGFlow-style parent-child retrieval | **`section_token`** |
| Lowest-variance baseline; stable section boundaries; char-capped text children | **`section_table`** |
| An eval baseline across chunkers | Run all three and compare against the same testset |

Notes on mixing with the rest of the pipeline:

- `title_hierarchy` emits a flat list (no parent/child), so any retriever that boosts or filters by `parent_chunk_id` will not see parent-section fallback context — tune top-k accordingly.
- Tables are always first-class chunks. Indexing text should be `content`; keep `table_text_markdown` for prompt time.
- Chunk IDs are deterministic within a run (`<doc_id>:chunk:<n>` in insertion order) but not cross-run — regenerate downstream artifacts when you re-chunk.

---

## Current limitations

- Markdown conversion does not preserve rowspan/colspan.
- `section_table` uses char budgets, not tokens; `section_token` approximates tokens with whitespace count; neither calls a real tokenizer.
- `section_token` only honors **backtick-wrapped** delimiters. RAGFlow's `naive_merge` also supports plain chars as a char set (`"\n!?。；！？"`) — that mode is not ported, so plain delimiters are silently ignored.
- `section_token` does not implement RAGFlow's `overlapped_percent` — no sliding-window overlap between consecutive text children. Downstream retrievers that rely on boundary overlap must compensate at query time.
- `title_hierarchy` leaves can be large (full sub-section body). Use `hierarchy` to cap, or pair with a secondary splitter later.
- Missing `page_number` on DOCX elements is an upstream extraction limitation and remains `null` on produced chunks.
- Table semantic repair (currency cells, header-only spacers, etc.) belongs in `parser preprocess`, not here.

## Recommended workflow

1. `parser preprocess` to normalize elements.
2. Run `chunk prepare` with each of the three configs in `configs/chunkers/`.
3. Compare outputs under `data/artifacts/<run_id>/chunked*/chunks.json` with `chunk review` HTML, then index and evaluate against the same testset.
4. Once a chunker wins on your corpus, update the relevant `rag-*.yml` experiment config to point at that chunker config.
