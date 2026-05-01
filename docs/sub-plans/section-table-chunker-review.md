# `section_table` chunker — review feedback

**Status:** review note, not a plan. Findings from re-reading
`xrag/core/chunker/section_table.py` against the produced
`pj-doc/chunked/chunks.json` (173 chunks) and the latest
`rag-ir-mvp3-all-docs-20260425-1819` fail-case file (99-Q multi-doc run).

The chunker's *parent-children, table-aware* design is sound and the F1
(parent exclusion at index time) and F3 (paragraph-level dedup) fixes
already landed. What this note flags is that several behaviors below
**dilute retrieval and feed the wrong-cell pattern** that dominates the
99-Q fail buckets — none are bugs in the strict sense, but each was
worth re-confirming in writing.

## How it works — end-to-end walk

The whole chunker is one linear pass over the parser's `elements[]`,
plus a small post-pass to assemble the output list. It maintains five
pieces of mutable state and dispatches each element to one of five
branches.

### Mutable state held during the walk

| State | Role |
|---|---|
| `section_contexts: dict[tuple[str, ...], dict]` | Map from heading-path tuple to the live "section parent" chunk. Created lazily; mutated as content arrives. |
| `child_chunks: list[dict]` | Append-only list of `text` and `table` children produced during the walk. |
| `current_heading_path: list[str]` | Heading stack. Updated when a `Title`/`Header` is processed. Drives which section new children attach to. |
| `active_text_group: list[dict]` | Buffer of consecutive text-type elements waiting to be flushed into a single `text` child chunk. |
| `chunk_index: int` | Monotonic counter; `next_chunk_id()` formats it as `<doc_id>:chunk:<n>`. |

### Helper closures

| Helper | Role |
|---|---|
| `next_chunk_id()` | Mints the next `<doc_id>:chunk:<n>` id. Called whenever a section is registered, a text group flushes, or a table chunk is built. |
| `register_section(path, page_number)` | Idempotently creates a section parent for `path`. Returns the section's chunk_id. Called on every Title and on every flush/table to make sure a parent exists. |
| `update_section_context(path, text, element_ids)` | Appends novel paragraphs of `text` to the parent's `content` (paragraph-level F3 dedup) and unions `element_ids` into the parent's `source_element_ids`. The aggregator that turns the live parent into a "summary of its children." |
| `flush_text_group()` | Drains `active_text_group` into a single `text` child chunk (or several, if `_split_text_to_budget` had to split it), attaches it to the current section, and folds its content into the parent via `update_section_context`. |

### Per-element dispatch (the loop body)

Each `element` is routed by `element.type`:

1. **`Title` / `Header`.**
   - If the text matches `_is_parenthetical_caption` (e.g. `(Stated in US$ ("US$"))`), it's *not* treated as a heading — it's appended to `active_text_group` so the real preceding heading stays in `heading_path`. F2 fix.
   - Otherwise: flush any buffered text first (`flush_text_group`), then update `current_heading_path` to depth N (`current_heading_path[:depth] + [title_text]`), then call `register_section` so the parent exists before the next child arrives.
2. **`Table`.** Flush any buffered text, then call `_build_table_chunk` (see below). Append the returned table chunk to `child_chunks` and to the section's `child_chunk_ids`.
3. **`_NON_CONTENT_TYPES`** (`Image`, `FigureCaption`, `PageBreak`, `Footer`, `PageHeader`, …). Flush text and skip the element. They contribute neither content nor element ids.
4. **`_TEXT_TYPES`** (`NarrativeText`, `ListItem`, `Title`, `Header`, `Text`, `UncategorizedText`, `Address`, `EmailAddress`) **with non-empty text.** Append to `active_text_group`. The flush only happens at the next non-text boundary (table, heading, non-content) — that's how consecutive paragraphs aggregate into a single text chunk.
5. **Anything else.** Treated as a boundary: flush and continue.

After the loop finishes, one final `flush_text_group()` drains anything still buffered.

### What `_build_table_chunk` does

Called once per `Table` element. Steps:

1. `register_section(heading_path, page_number)` to make sure the parent exists, capture the table's `parent_chunk_id`.
2. `_collect_neighbor_text(elements, start=index-1, step=-1, max_count=neighbor_count)` walks **backward** until it hits a `Title`/`Header`/`Table` boundary or `neighbor_count` text elements; mirror call with `step=+1` walks forward. Yields up to N pre-elements and N post-elements.
3. Build the table chunk's `content` field as a literal string: `Section: …\n\nPre-context: …\n\nTable: <table_text>\n\nPost-context: …`. Note that `table_text` (the flat run-on text, not `table_text_markdown` or `table_html`) is what lands in `content`. Markdown and HTML are stored on separate fields and the generator picks the best one at prompt-build time (`generation/openai.py:71-87`).
4. Compute `source_element_ids` = the table's own element id + all pre/post element ids.
5. Stamp the chunk with `chunk_id`, `chunk_strategy="section_table"`, `chunk_type="table"`, `heading_path`, `parent_chunk_id`, `table_html`, `table_text`, `table_text_markdown`, `pre_text`, `post_text`, `token_count`.
6. Call `update_section_context(heading_path, pre_text or table_text, source_element_ids)` so the parent absorbs the surrounding narrative. **This is the line that produces S1's section/table near-duplication when `pre_text` is empty.**

The neighbor elements pulled by step 2 are *not* consumed from the outer iterator — the loop will hit them again as `_TEXT_TYPES` and emit them as their own text child. **This is what produces S2's triple-emit.**

### What `flush_text_group` does

1. Concatenate `active_text_group` element texts with `\n` joiner; bail if the result is empty.
2. Look up the first non-null page number across the buffered elements (`_first_page_number`).
3. `register_section(current_heading_path, page_number)` and capture `parent_chunk_id`.
4. `_split_text_to_budget(content, section_max_chars)` splits the joined text using a separator hierarchy: line → sentence → word → hard cut. Each sub-chunk is emitted as a separate `text` child, all sharing the same `source_element_ids` (full attribution of which element fed which sub-chunk would need character-offset tracking — explicitly noted in the code as deferred).
5. For each sub-chunk: append a `text` child and add its id to the parent's `child_chunk_ids`.
6. Call `update_section_context(current_heading_path, content, element_ids)` so the same content is also folded into the parent body.
7. Clear `active_text_group`.

### Final assembly

```python
ordered_sections = sorted(section_contexts.values(), key=int_id)
all_chunks = ordered_sections + child_chunks
_add_ragflow_aliases(all_chunks, doc_id=doc_id)
return all_chunks
```

- Sections are sorted by their numeric chunk id (creation order, which equals document order for parents).
- Then **all** parents come first, **then** all children. The output list is therefore not in document reading order — see S7.
- `_add_ragflow_aliases` stamps `docnm_kwd` (= doc_id), `tag_kwd` (= [chunk_type]), `doc_type_kwd` (= "table" or "text"), `position_int` (= [page_number] when known) on every chunk for downstream RAGFlow-style filters and boosts.

### Sketch of the produced graph (one section with one table and surrounding narrative)

```
elements: [Title H, NarrativeText P1, NarrativeText P2, Table T, NarrativeText P3]

state evolution:
  Title H        → flush() (no-op), heading_path=[H], register_section([H]) → parent S
  NarrativeText  → active_text_group = [P1]
  NarrativeText  → active_text_group = [P1, P2]
  Table T        → flush() emits text child C1 (P1+P2), folds into S
                   _build_table_chunk:
                       pre_text  = P1+P2 (collected backward, neighbor_count=2)
                       post_text = P3   (collected forward)
                       emits table child C2
                       update_section_context(H, pre_text, …) folds P1+P2 into S
  NarrativeText  → active_text_group = [P3]
  end of loop    → flush() emits text child C3 (P3), folds P3 into S

output:
  parents : [S]                            (heading_path=[H], content=H + P1+P2 + P3)
  children: [C1 (text), C2 (table), C3 (text)]
  S.child_chunk_ids = [C1.id, C2.id, C3.id]
  C2.pre_text = "P1\nP2"; C2.post_text = "P3"
  S.source_element_ids = {H.id, P1.id, P2.id, T.id, P3.id}
  C1.source_element_ids = {P1.id, P2.id}
  C2.source_element_ids = {T.id, P1.id, P2.id, P3.id}
  C3.source_element_ids = {P3.id}
```

Two structural side-effects fall out of this sketch:

- P3 ends up in three places: as `C2.post_text`, as `C3.content`, and inside `S.content`. (S2)
- C2's `source_element_ids` are not disjoint from C1's or C3's. (S6)

If `pre_text` had been empty (heading immediately followed by table —
the LONG-TERM RECEIVABLES case), the `or table_text` fallback would have
folded the **table's own raw text** into S, making S a near-duplicate of
C2. (S1)

## Where the chunker is doing the right thing

- Heading-walk with depth-aware path slicing (`section_table.py:159-172`).
  Parenthetical-caption guard (`_is_parenthetical_caption`) for
  `(In US$, …)` style sub-headers is important and correct.
- `_collect_neighbor_text` correctly stops at the next `Title|Header|Table`
  in either direction (`section_table.py:294`), so table pre/post-text
  doesn't bleed across section boundaries.
- Sub-budget split for over-long text groups uses a sane line→sentence→
  word→hard-cut hierarchy (`_split_text_to_budget`).
- Tables are stored with **all three** representations (`table_html`,
  `table_text_markdown`, `table_text`); 24/24 pj-doc tables carry HTML.
  The generator (`xrag/core/generation/openai.py:71-87`) already prefers
  HTML at prompt-build time, so table rendering to the LLM is fine on
  paper.
- `_add_ragflow_aliases` annotates `tag_kwd` / `doc_type_kwd` /
  `position_int` for downstream filters / boosts.

## Findings — by severity

### S1 — Section parent body is a near-duplicate of its child(ren)

**Symptom.** 26 of 60 pj-doc sections (43%) have **exactly one child
whose `source_element_ids` set equals the parent's**. Among those, 11
section/table pairs (the ones the user surfaced — chunks 131↔132, 134↔136,
22↔24, …) have *identical* element IDs and near-identical text. F3's
paragraph-level dedup correctly leaves those alone — there are no
paragraph-level repeats *inside* the section body.

**Cause.** `_build_table_chunk` calls

```python
update_section_context(heading_path, pre_text or table_text, source_element_ids)
                                               ^^^^^^^^^^^^
```

at `section_table.py:277`. When a heading is immediately followed by a
table (very common: every numbered note in a financial statement), there
is no pre-table narrative, so the fallback dumps the **table's raw text**
into the parent body. The post-table narrative is later flushed and
appended as well. Result: the parent's `content` becomes
`heading + table_text + post_narrative`, which is exactly what the table
chunk carries (`Section: … / Table: … / Post-context: …`). They differ
only in the `Section:` / `Table:` / `Post-context:` framing.

**Why it matters.** F1 (`exclude_parents_from_index`) already pulls
parents out of the vector store, so this is *not* a top-k pollution
problem today. But it is a wasted artifact: parent chunks indexed
elsewhere (BM25 dump, parent-expansion at query time, RAGFlow port) will
re-emit the table cells. It also distorts `chunk_eda.py` size statistics
(section mean=734 chars is inflated by table text dumps).

**Suggested fix.** Drop `or table_text` at line 277. The section parent
should only accumulate **narrative** text (pre-text and flushed body
text). Tables are addressable through the table child.

### S2 — Post-table narrative is emitted three times

**Symptom.** 15 instances on pj-doc where a paragraph appears in:

1. The table chunk's `post_text` (collected by `_collect_neighbor_text`).
2. A separate `text` child chunk (the same NarrativeText element flushes
   on the next loop iteration).
3. The section parent's `content` (via both `_build_table_chunk`'s
   `update_section_context` call *and* the subsequent `flush_text_group`
   call).

Example: chunk 16 (table) carries `Giving retroactive effect to the
issuance of 1 ordinary shares effected on November 12, 2024…` as
post_text; chunk 17 (text child) is the same paragraph; chunk 14
(section) has it inline.

**Cause.** `_collect_neighbor_text` reads neighbors **without consuming
them** (no index advance in the outer walk). The same elements are then
re-processed as TEXT_TYPE on the next iteration and flushed.

**Why it matters.** Three retrieval candidates carry the same paragraph.
If F1 pulls the parent, two siblings still survive. Embedding cost is
paid 3× and BM25 pollutes top-k for any query targeting that paragraph.

**Suggested fix.** When `_build_table_chunk` consumes neighbor elements
as `pre_text` / `post_text`, mark those element IDs as consumed and
skip them in the outer walk. Either (a) return the consumed indices and
have the outer loop advance past them, or (b) add a `consumed_ids` set
checked at the top of the loop.

### S3 — `(cont.)` continuation headings fragment one logical section

**Symptom.** 9 pj-doc base/continuation pairs:

| Base | Continuation |
|---|---|
| `1. ORGANIZATION` (chunk:26) | `1. ORGANIZATION (cont.)` (chunk:31) |
| `2. SUMMARY OF SIGNIFICANT ACCOUNTING POLICIES` (36) | `… (cont.)` (46) |
| `3. CONCENTRATION OF RISKS` (103) | `… (cont.)` (105) |
| `5. DIGITAL ASSETS` (114) | `… (cont.)` (120) |
| `10. TAXATION` (138) | `… (cont.)` (144) |
| `12. RELATED PARTY TRANSACTIONS` (161) | `… (cont.)` (167) |
| `Leases` (75) | `Leases (cont.)` (80) |
| `Recent accounting pronouncements` (92) | `… (cont.)` (98) |

Each pair is one logical note that wraps a page break.

**Why it matters.** `register_section` keys on the heading path tuple,
so `("5. DIGITAL ASSETS",)` and `("5. DIGITAL ASSETS (cont.)",)` are
different sections. Children are split across the two parents. This
shows up in the failures: the `realized & unrealized fair value change`,
`salary in digital assets`, `costs and expenses paid in digital assets`,
and `ETH amount 2023` questions all have gold evidence in the **(cont.)**
parent (chunk:120) and retrieved chunks dominated by the **base** parent
(chunks 116, 117, 118 under chunk:114). Wrong cell every time.

**Suggested fix.** Strip a `(cont.)` / `(continued)` suffix when
canonicalizing the heading-path key in `register_section`. Keep the
visible heading text (so the user-facing parent reads "5. DIGITAL ASSETS
(cont.)" if you want the page-2 continuation rendered separately), but
collapse to a single `section_contexts` entry. Mention page numbers as
a list rather than a single int.

### S4 — `heading_path` is always depth=1 on pj-doc

**Symptom.** Every one of the 60 pj-doc sections has a one-element
`heading_path`. There is no `["5. DIGITAL ASSETS", "Holdings table"]`
nesting.

**Cause.** Unstructured doesn't tag `metadata.category_depth` on
`Title`/`Header` elements for this PDF, so `_heading_depth` falls back
to 0, and the path is reset on every Title (`current_heading_path[:0]
+ [title_text]`).

**Why it matters.** Limited structural signal for retrieval and limited
parent context to expand at query time. It's also what makes S3 worse:
without depth, `5. DIGITAL ASSETS` and `5. DIGITAL ASSETS (cont.)` look
like two siblings rather than one heading with two pages.

**Suggested fix (lower priority).** A heuristic `_heading_depth` that
considers font-size / capitalisation / numbering pattern. Out of scope
for the chunker module proper; better off in
`xrag/core/parser/preprocess.py` where category_depth could be inferred
once and reused.

### S5 — Heading-only (empty) section chunks

**Symptom.** 6 pj-doc sections have `content == " > ".join(heading_path)`
and empty `source_element_ids`. They exist because a Title was registered
but no body or table arrived before the next Title.

**Why it matters.** They take up index slots if `exclude_parents_from_index`
is ever flipped off, and they confuse the `chunk_eda` stats. Today they
are pruned at indexing time (parent), so impact is small.

**Suggested fix.** Filter at `run` exit: drop sections where
`source_element_ids` is empty AND `child_chunk_ids` is empty.

### S6 — `source_element_ids` are not disjoint across siblings

**Symptom.** In section 114 (`5. DIGITAL ASSETS`), element
`4ad68647…` appears in chunks 116 (table), 117 (text), and 118 (table).
Element `0d7eb8c8…` appears in chunks 115 and 116. Same root cause as S2.

**Why it matters.** Element-level metrics (`element_recall`,
`element_mrr@10`) inflate when multiple chunks claim credit for the
same evidence element. This is structural, not a hot bug, but worth
noting in METRIC docs so future readers understand why
`element_recall=0.967` while `retrieval_recall=0.698` on the latest run.

### S7 — Final list ordering is not document order

**Symptom.** `run` returns `ordered_sections + child_chunks` (line 209).
Parents are clumped at the front, all children at the back.

**Why it matters.** Cosmetic for retrieval. Surprising for any consumer
that iterates `chunks.json` expecting reading order — `chunk review`,
manual eyeballing, copy-paste into a debugger. `chunk_id` is monotonic
in document order, so a `sorted(all_chunks, key=lambda c: int_id)` at
the end would restore it.

## How these tie back to the latest fail-case file

Mapping items in
`experiments/eval/rag-ir-mvp3-all-docs-20260425-1819/fail_cases.md`:

| Bucket | Item | Chunker contribution |
|---|---|---|
| C — wrong-cell (×14) | `ETH 2023 = 290` | S3: gold in chunk:120 (cont.), retrieval saturated by chunks 116-118 under base parent |
| C — wrong-cell | `salary = $(361,993)` | S3 + S2: same fragmentation; nearby paragraph emitted 3× crowds top-k |
| D — retrieval miss (×3) | `digital assets 2023 = $5,868,425` (gold chunk:12 in balance sheet) | S3: section 114+120 carry strong "digital assets" lexical match and out-rank the balance-sheet line |
| E — found at low rank (×16) | `cash 2024` etc. | S1 + S6: parent/sibling near-duplicates eat top-3 slots, evidence pushed to rank 3-7 |

S3 (`(cont.)` fragmentation) is the single highest-leverage finding —
it directly explains 4 of the 14 wrong-cell errors and the one intra-doc
retrieval miss the fail-case file flagged for chunker investigation.

## Suggested follow-up order

1. **S3 — collapse `(cont.)` headings** into the same section. ~10-line
   change in `register_section`. High leverage on the failure cases
   above. Re-run the 99-Q benchmark to confirm.
2. **S2 — consume table neighbor elements** so post-text isn't emitted
   3×. Cleaner index, smaller embedding bill, expected modest
   `mrr@10` improvement.
3. **S1 — drop `or table_text` fallback** in the parent-body update.
   No retrieval impact today (parents excluded), but cleans up artifacts
   for future parent-expansion at query time.
4. **S5, S7** — trivial cleanups, can ride along with any of the above.
5. **S4** — defer; lives more naturally in parser-preprocess than in the
   chunker.

S6 stays as a documentation note: surface in `docs/eval-metrics.md` (or
the next benchmark fail-case file) that element-level metrics are
inflated by chunker source-id overlap.

## Non-findings worth recording

- The chunker's parent/child design itself is fine — this note isn't an
  argument to scrap `section_table` for `title_hierarchy` or
  `section_token`. The 99-Q failures are not chunk-strategy problems;
  they are local cleanup items.
- F4 (split long financial tables into row-group sub-chunks) was raised
  in `retrieval-quality-fixes.md` and would help the wrong-cell pattern
  more than any of S1-S5. It's a bigger change and is correctly tracked
  there, not here.
- Generation-side prompt tightening (P1 in the fail-case file) and a
  numeric-tolerance metric tweak (P0) would each move the headline
  numbers more than S1-S5 will. Chunker work is the *plumbing*
  improvement, not the ceiling-raising one.

## Comparison vs SOTA / production patterns

Cross-checked our approach against four reference points used in
production RAG systems as of 2025-2026: RAGFlow's parent-child mechanism
([docs](https://ragflow.io/docs/configure_child_chunking_strategy)),
LlamaIndex's `HierarchicalNodeParser` + `AutoMergingRetriever`
([docs](https://developers.llamaindex.ai/python/framework-api-reference/node_parsers/hierarchical/)),
Unstructured's `by_title` chunking
([docs](https://docs.unstructured.io/open-source/core-functionality/chunking)),
Anthropic's Contextual Retrieval
([blog](https://www.anthropic.com/news/contextual-retrieval)),
and Snowflake's finance-RAG study on 23 K SEC 10-K/10-Q PDFs
([blog](https://www.snowflake.com/en/engineering-blog/impact-retrieval-chunking-finance-rag/)).

### Where we line up with SOTA

| Pattern | SOTA reference | Ours |
|---|---|---|
| Parent-child hierarchy: small-to-retrieve, big-for-context | RAGFlow 0.23 parent-child mechanism; LlamaIndex `HierarchicalNodeParser` | `chunk_type=section` parents + text/table children with `parent_chunk_id`/`child_chunk_ids` |
| Section-boundary respect (no mixing across headings) | Unstructured `by_title` strategy | Heading-walk in `section_table.py:159-172`; `register_section` keys on `heading_path` tuple |
| Table preserved as a single chunk regardless of length | RAGFlow hybrid chunking, Unstructured `Table` element handling | `_build_table_chunk` always emits one chunk per `Table` element |
| Pre/post narrative attached to tables | Unstructured `overlap_all=True`; RAGFlow's parent-context | `_collect_neighbor_text` pre/post pull, neighbor_count default = 2 |
| Hybrid retrieval (BM25 + dense + RRF) | Anthropic Contextual Retrieval pipeline ("contextual embeddings + BM25") | `xrag/core/retrieval/hybrid.py` already does this |
| Rich per-chunk metadata | Snowflake finance-RAG: `section_type`, `section_title`, `page_range`, `has_table` | `chunk_type`, `heading_path`, `page_number`, `tag_kwd`, `doc_type_kwd`, `position_int` |
| Parent excluded from leaf index | RAGFlow `available_int=0` flag | `exclude_parents_from_index` (F1) already landed |

The bones of the design are mainstream. We are not doing anything
exotic, and the things SOTA agrees on, we're doing.

### Where we diverge or lag SOTA

| Gap | What SOTA does | What we do | Cost of closing |
|---|---|---|---|
| **G1 — Continuation-page handling** | Snowflake markdown layout-parse stitches `(cont.)` pages because the markdown parser sees one logical heading; LlamaIndex / RAGFlow rely on cleaned upstream markdown. | Two parents (`H` and `H (cont.)`) — see S3. | Low: heading-key normalization in `register_section` (or in parser-preprocess). |
| **G2 — Heading-depth signal** | Snowflake-style markdown-aware chunking carries real `H1>H2>H3` depth into a `section_type` metadata field. | All sections have `heading_path` length 1 (S4) — Unstructured doesn't tag `category_depth` for this PDF. | Medium: live in `parser_preprocess.py`, not the chunker. |
| **G3 — Contextual embeddings** (Anthropic) | Prepend a 1-2 sentence chunk-specific context blurb generated by an LLM before embedding. -35 % retrieval failures alone, -49 % combined with BM25, -67 % with reranker. | Tables get an enrichment summary via `enrichment.py` (table_summary provider, "Option B"); text chunks do **not** get any contextualization. | Medium: extend `enrichment.py` to produce a short context string for text chunks; add a dedicated `summary_kwd` field which `indexing.py` already prefers as embedding source. |
| **G4 — Auto-merging retrieval** (LlamaIndex) | When ≥ threshold of leaves of one parent are retrieved, replace them with the parent in-place; collapses sibling crowding. | We exclude parents entirely (F1). F5 (parent/child dedup at retrieval) is planned but not done. | Low: F5 covers most of the same ground; auto-merge is the inverse trade-off (broad parent vs precise leaf). |
| **G5 — Table row-group sub-chunking** | Snowflake / RAGFlow long-table handling splits at subtotal / blank-row markers and indexes each group separately. | One chunk per `Table` element regardless of row count. F4 in `retrieval-quality-fixes.md` is the planned answer. | Higher: real chunker logic to detect grouping markers in `text_as_html`. |
| **G6 — `(In US$, …)` parenthetical injection** | Unstructured `by_title` skips parenthetical sub-titles entirely; our F2 fix handles this but they leak into section bodies as text fragments. | Captions appear in 5+ pj-doc section bodies as standalone tail text. | Low: drop them post-flush, or never accumulate them. |
| **G7 — Element-disjoint provenance** | Most SOTA chunkers don't track element-level provenance at all, so this isn't compared like-for-like. We *do* track it and report `element_recall`. | `source_element_ids` overlap across siblings (S6). | Documentation, not a code change. |
| **G8 — Triple-emit of post-text** | Unstructured does not have pre/post on tables (only overlap on split chunks); LlamaIndex doesn't pull narrative neighbors into table chunks. | Table chunk's `post_text` is also emitted as a sibling text chunk and folded into the section parent (S2). | Low: consume neighbor element ids in the outer loop. |

### What SOTA suggests is worth importing

Ranked by expected impact on the failure modes we actually see:

1. **G3 — Contextual embeddings for text chunks.** The largest single
   intervention SOTA reports for retrieval quality. We already have the
   plumbing (`summary_kwd` is honored by `indexing.py:79-81` for text
   chunks). We just don't generate it. Anthropic's approach: a 50-100
   token LLM-generated blurb of "what this chunk is about, in the
   context of the document." Worth a small experiment on the 50-Q PJ
   testset before committing.
2. **G1 — `(cont.)` heading collapse.** Already our S3. SOTA literature
   doesn't even discuss this problem because everyone else is feeding a
   markdown parse that stitched continuations upstream. Our cheapest
   leverage is to do the stitch in `register_section` or in
   parser-preprocess.
3. **G5 — Table row-group sub-chunking.** Already our F4. SOTA finance
   RAG (Snowflake) treats this as table-of-the-essence, since dense
   tables are exactly where similarity collapses ("dense, tabular data
   that appears nearly identical to embedding models, causing similarity
   search to fail catastrophically"). Highest single answer-quality
   gain available for the wrong-cell bucket.

### What is NOT worth importing

- **AutoMergingRetriever-style auto-merge.** Inverse of our F1 (exclude
  parents). LlamaIndex's pattern works when the LLM benefits from broad
  context; for financial numbers we need *precise* leaves with the
  right cell. Stick with parent-exclude + F5 dedup.
- **Late chunking** (Jina-style, embed-then-chunk). The arxiv
  comparison (`arxiv.org/abs/2504.19754`) finds it sacrifices relevance
  for efficiency. Our retrieval is not the bottleneck — generation is.
- **Pure recursive character splitting.** Snowflake's baseline approach
  on 3.2 M chunks. Inferior to markdown-aware section splits by
  5-10 pp on their finance benchmark. We already do better than this
  baseline.
- **Sliding-window overlap on text chunks.** Unstructured supports
  `overlap`/`overlap_all`. Our `_split_text_to_budget` doesn't. Worth
  considering only if we see retrieval misses caused by content
  straddling sub-chunk boundaries — none of our 99-Q failures look like
  this.

### Net read

The `section_table` design is squarely on the SOTA path: parent-child,
by-title, table-as-unit, hybrid retrieval, rich metadata. The findings
S1-S7 are local engineering items, not strategic ones. The two
*non-local* opportunities the SOTA scan surfaces are **G3 (contextual
embeddings for text chunks)** and the already-tracked **G5 (table
row-group sub-chunking, our F4)** — both raise ceilings beyond what S1-S7
plumbing fixes can. G1 (`(cont.)` collapse, our S3) remains the highest-
leverage local fix.

Sources:
- [RAGFlow — Configure child chunking strategy](https://ragflow.io/docs/configure_child_chunking_strategy)
- [LlamaIndex — Hierarchical node parser](https://developers.llamaindex.ai/python/framework-api-reference/node_parsers/hierarchical/)
- [LlamaIndex — Auto Merging Retriever](https://developers.llamaindex.ai/python/examples/retrievers/auto_merging_retriever/)
- [Unstructured — Chunking docs](https://docs.unstructured.io/open-source/core-functionality/chunking)
- [Anthropic — Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [Snowflake — Long-Context Isn't All You Need: Retrieval & Chunking Impact on Finance RAG](https://www.snowflake.com/en/engineering-blog/impact-retrieval-chunking-finance-rag/)
- [arXiv 2504.19754 — Reconstructing Context: Evaluating Advanced Chunking Strategies for RAG](https://arxiv.org/abs/2504.19754)
