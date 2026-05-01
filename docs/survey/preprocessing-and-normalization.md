# Preprocessing — Element Normalization Methods, EDA, and Evaluation Survey

A survey of the stage between *parser* (raw → element list) and
*chunker* (elements → chunks): what cleanup happens, what to inspect on
the normalized output, and how to know whether the preprocessing
helped. Companion to [`chunking-methods-and-eval.md`](chunking-methods-and-eval.md).

Last refreshed: 2026-04-25.

---

## 1. Scope and framing

In this repo:

```text
parsed/unstructured_elements.json              # raw parser output
  → normalized/elements.json                   # parser preprocess  ← this doc
  → chunked/chunks.json                        # chunk prepare
```

Preprocessing is the lever that turns a parser's *as-extracted*
view of a document into a *retrieval-friendly* one without changing
boundaries (chunking) or representation (embedding). It is the cheapest
quality lever: pure CPU work, no model calls in most cases, runs once
per ingest.

Two framings coexist in the literature:

- **Parser-postprocessing** — fix the things the parser got wrong or
  emitted noisily (boilerplate repeats, bad heading types, unicode
  zoo, base64 image blobs).
- **Document normalization** — produce a canonical form regardless of
  source format (PDF, DOCX, HTML, Markdown) so downstream stages can
  treat them uniformly.

End-to-end "parsing + normalization" is a single benchmarkable system
in recent work — [OmniDocBench (CVPR 2025)][omnidocbench] evaluates
text extraction, table recognition, formula recognition, *and* reading
order under one roof. Treat preprocessing as a graded attribute of the
parser/normalizer, not a stage that can be trivially separated.

What's in scope here:

- Element-level cleanup (text, type, metadata).
- Structure repair (heading depth, reading order, table headers).
- Boilerplate removal (headers, footers, page numbers, TOC).
- Table normalization (currency cells, header detection, empty
  rows/cols).
- Multimodal cleanup (image base64 stripping, OCR text retention,
  caption association).

What's *not* in scope: parsing itself (covered by tool benchmarks like
OmniDocBench, Reducto's vendor comparison, Docling vs LlamaParse vs
Unstructured shootouts), enrichment (LLM-generated summaries / NER —
that's a downstream step), and chunking (separate doc).

---

## 2. Method landscape

A taxonomy of preprocessing operations, with concrete techniques and
where they sit on the cost/quality curve.

### 2.1 Text-level normalization (cheap, deterministic)

- **Unicode normalization** — NFC/NFKC normalization, replace NBSP
  (` `), curly quotes (`‘`–`”`), en/em dashes
  (`–`/`—`), zero-width spaces, fullwidth ASCII.
- **Whitespace collapse** — fold runs of spaces, strip trailing
  spaces, normalize line endings.
- **Hyphenation repair** — rejoin words split across line breaks
  (`tele-\nphone` → `telephone`); critical for OCR'd PDFs.
- **Ligature expansion** — `ﬁ` → `fi`, `ﬂ` → `fl`.
- **Encoding fixes** — Mojibake repair (`â€™` → `'`).

These don't move the needle on retrieval recall in isolation, but they
prevent silent tokenization mismatches between query and document.

### 2.2 Element filtering / reclassification

- **Decorative / separator dropping** — repeated underscores, dashes,
  asterisks; whitespace-only elements; ornamental glyphs.
- **Boilerplate / header-footer removal** — the repeated short
  strings that recur on every page (company name banners, page
  numbers, copyright lines). Two common detection strategies:
  - **Page-association** ([Khawaja, 2023][header-footer-medium]):
    cluster elements by repeated content; the most-frequent cluster
    that occupies the top/bottom Y-position band is treated as
    header/footer.
  - **Geometric rules** — drop elements whose bounding box is above
    `y = N px` or below page-height − N (PyMuPDF community pattern).
  - **Hash-based dedup** — for elements that recur ≥3 times with
    identical normalized text and short length (≤80 chars); the
    pattern this repo uses.
- **Heading reclassification** — fix what the parser got wrong:
  bold-only `UncategorizedText` → `Title`, ALL-CAPS short paragraphs →
  `Title`, list-bullet paragraphs → `ListItem`.
- **TOC / index detection** — table-of-contents pages produce dense,
  short, page-number-tagged text that retrievers latch onto and
  generators treat as evidence ([HN discussion][hn-toc]); detect via
  density of trailing page numbers and drop or tag.

### 2.3 Hierarchy / structure repair

- **Heading depth recovery** — Unstructured's `category_depth` is
  usually 0 in DOCX/PDF; recovery options:
  - text-pattern regex families (e.g. `^\d+\.`, `^\([a-z]\)`, ALL-CAPS),
    as in this repo's `title_hierarchy` chunker;
  - font/size clustering — groups Title elements by font size into
    levels (used by Docling, LlamaParse);
  - LLM-assisted — ask an LLM to assign depth from a heading list.
- **Reading order detection** — multi-column / form layouts break
  the naive top-to-bottom, left-to-right OCR assumption.
  Recent work:
  - [LayoutReader (Microsoft, 2021)][layoutreader] — pre-trained
    seq2seq over (text, layout) for reading-order generation.
  - [Éclair (2025)][eclair] — integrated content + layout + reading
    order extraction; outperforms Kosmos-2.5 / GOT.
  - [Multi-modal layout-aware relation prediction][reading-order-pr]
    (2024).
- **Caption / figure association** — link `FigureCaption` elements to
  the nearest `Image` element; otherwise both end up isolated chunks.

### 2.4 Table normalization

The largest ROI lever for financial documents.

- **Header detection** — first row vs first column vs both; multi-row
  headers ("Year ended December 31" spanning 2024/2023).
- **Empty row / column trimming** — visual spacers between sections
  produce all-empty rows; drop them.
- **Currency-cell merging** — accounting style `$ | 4,431,280` should
  become a single cell `$4,431,280`; otherwise the `$` becomes its own
  noise column. (This repo's `merge_table_currency_cells` step.)
- **Section-row preservation** — `ASSETS`, `Current assets:` headers
  should remain as anchor rows, not be dropped as "empty after the
  first cell".
- **Numeric normalization** — keep `(123,456)` as-is for retrieval
  ("parentheses = negative" is convention) but normalize for
  downstream math; `1.2M` ↔ `1,200,000` aliasing is risky.
- **HTML preservation + flat-text fallback** — keep `text_as_html` as
  the canonical structured view; emit cleaned plain text for retrieval
  and Markdown for prompts. (RAG vendors converge on this triple
  representation.)
- **Vision-guided / VLM-based extraction** — when text-only is
  inadequate (rotated tables, images of tables, complex spans),
  [Vision-Guided Chunking][vision-chunk] uses VLMs to extract
  cell-by-cell into structured JSON.
- Recent benchmarks: [Docling][docling-table] reports 97.9% accuracy
  on complex table extraction; Unstructured 100% simple / 75% complex;
  [TabRAG (arXiv 2511.06582)][tabrag] focuses on tabular RAG quality.

### 2.5 Multimodal cleanup

- **Image base64 stripping** — Unstructured embeds image bytes in
  `metadata.image_base64`; these can dominate JSON size and aren't
  useful for retrieval. Strip and persist images out-of-band.
- **OCR text retention** — keep extracted text from images, drop the
  bytes.
- **Image captioning / description** — VLM-generated alt-text is an
  enrichment step (see [Multi-modal RAG][multimodal-finrag]); it
  belongs *after* preprocessing if you want it on the chunk record.

### 2.6 Metadata sanitization

- **Source-path scrubbing** — `metadata.data_source.url =
  file:///home/etl/...` leaks local paths; replace with stable
  `doc_id`.
- **Page-number filling** — DOCX often has no page numbers; either
  surface a warning, or compute synthetic page boundaries from
  `Header`/`Footer`/length signals (rarely worth the complexity).
- **Element-id stability** — preserve IDs across runs so chunk → element
  back-references survive re-preprocessing.

---

## 3. EDA: what to measure on a normalized element set

Run before chunking. Most preprocessing bugs surface here, not in
end-to-end RAG eval.

### 3.1 Element counts

- Total elements.
- **Per-type histogram**: `Title`, `NarrativeText`, `Text`,
  `UncategorizedText`, `ListItem`, `Table`, `Image`, `FigureCaption`,
  `Header`, `Footer`. A high `UncategorizedText` count suggests the
  parser gave up and chunking will inherit the chaos.
- **Type changes** vs raw: count of reclassifications per rule (how
  many `UncategorizedText` → `Title` did `reclassify_bold_headings`
  produce?).

### 3.2 Boilerplate / dedup yield

- Elements removed by each step (decorative, boilerplate, base64
  strip).
- For boilerplate dedup: list the top-N most-removed strings. If a
  legit body element shows up in this list, the rule is too
  aggressive.
- Coverage delta: `len(raw) − len(normalized)` and the % drop. Drops
  >30% on a financial filing usually mean the rule is misfiring.

### 3.3 Heading / hierarchy stats

- **Title count** before vs after preprocessing.
- **`category_depth` distribution** — if 99% are 0, the depth
  metadata is unusable and a downstream `title_hierarchy`-style
  chunker is the only way to recover nesting.
- **Title length distribution** (chars). Short tails are normal;
  >120-char "titles" are almost always misclassified paragraphs.
- **Heading sequence sanity** — depth jumps from 0 → 3 (skipping 1, 2)
  flag broken hierarchies.

### 3.4 Table stats

- Number of `Table` elements; with-HTML vs text-only.
- **Table dimensions** distribution: rows × cols min/median/max.
- **Empty-row / empty-col fraction** before vs after cleanup.
- **Currency-merge yield**: number of `$` cells merged.
- **Schema fingerprint** — header-row fingerprint hash distribution
  to find near-duplicate tables (same balance sheet repeated across
  amendments).

### 3.5 Page coverage

- **Pages with no elements** — usually scan-only pages where OCR
  failed.
- **Page-element histogram** — pages with 100+ elements often
  indicate a list or table over-fragmented by the parser; pages with
  1–2 elements often indicate cover/divider pages.
- **Reading-order anomalies** — adjacent elements with descending
  Y but increasing index across columns mean the parser flowed
  multi-column content wrong.

### 3.6 Text distribution

- Character / word / token counts per element (mean, p95, max).
- Language detection (% English, % other) — non-target-language
  elements may be footnotes/legal text worth dropping.
- Empty / near-empty element fraction (after whitespace strip).

### 3.7 Warnings as a metric

A structured warning emitter (this repo's `warning_count`) is itself
an EDA channel: track warning counts and codes per ingest run and
trend them over time. New warning codes appearing on a previously
clean corpus signal upstream parser drift.

---

## 4. Evaluation methodologies

How do you tell if a preprocessing change *helped*? Layered, like
chunking eval.

### 4.1 Intrinsic — direct quality of normalization

Reference-based, when ground truth is available:

- **Normalized Edit Distance (NED)** on extracted text — OmniDocBench's
  primary text metric.
- **TEDS (Tree Edit Distance Similarity)** for tables — the standard
  for HTML table-structure correctness.
- **CDM / BLEU / Edit Distance** for formulas.
- **Layout mAP** — DocLayNet / PubLayNet style mean-AP over bounding
  boxes (11 classes for DocLayNet); usually applied to the parser, but
  preprocessing that *re-types* elements moves this number.
- **Reading-order accuracy** — pairwise / global reading-order metrics
  ([LayoutReader][layoutreader], [Éclair][eclair]).

Reference-free signals:

- **Boilerplate-removal yield** vs hand-spot-check rate (sample
  removed strings, count false positives).
- **Heading reclassification precision** — sample reclassified
  elements and check.

### 4.2 Datasets / benchmarks

- **DocLayNet** ([Pfitzmann et al., KDD 2022][doclaynet-arxiv]) —
  80,863 hand-annotated pages, 11 layout classes, finance/science/
  patents/tenders/laws/manuals; **the standard for general-purpose
  layout robustness**, beats PubLayNet/DocBank on diversity.
- **PubLayNet** — large but scientific-only; transfers poorly.
- **OmniDocBench** ([CVPR 2025][omnidocbench-arxiv], [repo][omnidocbench]) —
  1,651 pages, 9 doc types incl. financial reports, with text/table/
  formula/reading-order metrics. Covers what's missing in DocLayNet
  (text content quality, not just layout boxes).
- **RoDLA** ([CVPR 2024][rodla]) — robustness benchmark with
  perturbed versions of layout datasets (`PubLayNet-P`, `DocLayNet-P`,
  `M6Doc-P`).
- **OmniDocBench is saturated** ([LlamaIndex blog][omnidocbench-saturated])
  — top systems now within noise; expect new benchmarks within a
  release cycle.

### 4.3 Vendor / pipeline shootouts

Where the action is for picking a parser+preprocessing stack today:

- [Reducto Document Parser Comparison][reducto-compare] — Docling /
  LlamaParse / Unstructured / Reducto on accuracy, latency, table
  fidelity. Reducto self-reports +20% accuracy on real-world docs.
- [Procycons PDF Extraction Benchmark 2025][procycons] — head-to-head
  with public methodology.
- [Boringbot table extraction shootout][boringbot] — focused on table
  extraction.
- [Unstructured's own benchmark post][unstructured-bench].

These read more like vendor comparisons than peer-reviewed evals;
treat the rankings as one input, not gospel.

### 4.4 Downstream-grounded — does it help retrieval?

The preprocessing version of the chunking eval question. Set up:

- Same parser, same chunker, same retriever, same testset.
- A/B preprocessing on/off (or with/without a single rule).
- Compare RAG metrics: faithfulness, answer relevance, context
  recall, context precision, recall@k, hit, MRR@10, latency.

Specific failure modes preprocessing should improve:

- **Boilerplate-as-evidence** — generator cites a footer ("Page 12 of
  28") as the answer. Caught by a faithfulness drop on non-legitimate
  contexts; counted by manual review of low-faithfulness samples.
- **Heading-stripped chunks** — retriever ranks based on body alone
  because heading was a `UncategorizedText`. Caught by recall drop on
  questions whose answers live in body content but are
  heading-disambiguated.
- **Table currency mis-segmentation** — `$ | 4,431,280` → two cells →
  retriever returns either the `$` cell or the number cell; generator
  hallucinates the missing half. Caught by num_match drops on
  numeric-answer questions.

A good practice: for every preprocessing rule, write one or two
testset questions that are *only* answerable when the rule is on.
This converts an opaque cleanup change into a measurable regression
test.

### 4.5 Cost / efficiency

Preprocessing is supposed to be cheap. Track:

- Wall-clock per document.
- Memory footprint (JSON size before/after; image base64 strip is
  a big win).
- Element-count delta — both as quality signal (§3.2) and as cost
  signal for downstream chunking + indexing.

---

## 5. Mapping to this repo

What's already in `parser preprocess` vs the literature.

### 5.1 Steps shipped (`xrag/pipelines/parser_preprocess.py`, [`configs/preprocess.yml`](../../configs/preprocess.yml))

| Step | Type | Status |
|---|---|---|
| `normalize_unicode` | Text-level (§2.1) | On |
| `drop_decorative_elements` | Element filtering (§2.2) | On |
| `reclassify_bold_headings` | Reclassification (§2.2) | On |
| `strip_image_base64` | Multimodal cleanup (§2.5) | On |
| `deduplicate_boilerplate` | Header/footer removal (§2.2) | On |
| `normalize_tables` | Table normalization (§2.4) | **Off** |
| `merge_table_currency_cells` | Table normalization (§2.4) | **Off** |
| `merge_table_orphan_suffix_cells` | Table normalization (§2.4) | **Off** |
| `merge_table_columns` | Table normalization (§2.4) | **Off** |
| `strip_local_data_source` | Metadata sanitization (§2.6) | On |
| `warn_missing_page_numbers` | Warning emission (§3.7) | On |
| `warn_missing_comments_metadata` | Warning emission (§3.7) | On |

Design and rationale: [`docs/sub-plans/parser-preprocess-plan.md`](../sub-plans/parser-preprocess-plan.md).

What's not implemented (relative to §2):

- Hyphenation repair, ligature expansion, mojibake repair (§2.1) —
  fine for clean DOCX/PDF, missing for OCR'd input.
- TOC detection (§2.2).
- Heading-depth recovery via font/size clustering (§2.3) — depth
  recovery is deferred to the `title_hierarchy` chunker by regex
  families.
- Reading-order detection (§2.3) — relies on Unstructured's order;
  fine for single-column financial filings, will break on multi-column
  reports.
- Caption ↔ image association (§2.3).
- Table-cell features beyond currency / orphan-suffix (multi-row
  headers, parenthesized-negative normalization, schema fingerprint).

### 5.2 EDA today

What exists:

- `normalized/review.html` — visual diff before/after, page-grouped
  by default, per-element tags.
- `warning_count` and structured `warnings` returned by the CLI —
  the §3.7 channel.

What's missing (relative to §3):

- No aggregate stats output — element counts, type histogram, table
  stats. Currently a manual jq pass over `normalized/elements.json`.
- No before/after reclassification audit (how many of each type
  before vs after).
- No table-dimension or boilerplate-yield tally beyond warnings.

### 5.3 Evaluation today

- No intrinsic preprocessing eval (§4.1) — ground truth would have
  to be hand-built per corpus.
- No A/B harness specifically for preprocessing rules — `eval run`
  measures end-to-end RAG quality but turning rules on/off requires
  re-running the full pipeline by hand.
- The benchmark log captures pipeline-level diffs, so A/B is
  *possible*, just not first-class.

---

## 6. Recommendations for next experiments

Ordered by ROI for this repo's financial-filing corpus:

1. **Ship a `parser preprocess stats` summary** (or fold into the
   existing CLI JSON output): per-type element histogram, per-rule
   yield, table-dimension distribution, top-N removed boilerplate
   strings. Cost: small. Pays for itself the first time a rule
   misfires.
2. **Turn on the table-normalization steps and write 3–5 testset
   questions** that target currency-cell merging and section-row
   preservation. Use the new questions as a regression test before
   flipping defaults. Highest expected lift on FinanceBench / IR
   filings.
3. **Add a TOC detector** and tag (don't drop initially) — measure
   how often retrieval returns TOC chunks at top-k; if non-trivial,
   make it a drop step behind a flag.
4. **Add hyphenation + ligature + mojibake repair** — pure win on
   any OCR'd PDFs the corpus picks up; near-zero risk on clean
   inputs.
5. **Caption ↔ image association** if the corpus has figures with
   meaningful captions; today they would chunk separately.
6. **Reading-order detection** — defer until the corpus includes
   multi-column documents. Worth tracking [Éclair][eclair] /
   [LayoutReader][layoutreader] / Docling's pluggable reading-order
   work ([issue #2128][docling-reading-order]) for when that day
   comes.
7. **Adopt OmniDocBench-style intrinsic eval on a small held-out
   set** — pick 20 hand-annotated pages from the corpus, score the
   parser+preprocess pipeline on TEDS (tables) and NED (text). One-
   time annotation cost; gives you a non-RAG-coupled signal for
   future preprocessing changes.

---

## Sources

[omnidocbench]: https://github.com/opendatalab/OmniDocBench
[omnidocbench-arxiv]: https://arxiv.org/abs/2412.07626
[omnidocbench-saturated]: https://www.llamaindex.ai/blog/omnidocbench-is-saturated-what-s-next-for-ocr-benchmarks
[doclaynet-arxiv]: https://arxiv.org/abs/2206.01062
[rodla]: https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_RoDLA_Benchmarking_the_Robustness_of_Document_Layout_Analysis_Models_CVPR_2024_paper.pdf
[layoutreader]: https://ar5iv.labs.arxiv.org/html/2108.11591
[eclair]: https://arxiv.org/abs/2502.04223
[reading-order-pr]: https://www.sciencedirect.com/science/article/abs/pii/S0031320324000657
[header-footer-medium]: https://medium.com/@hussainshahbazkhawaja/paper-implementation-header-and-footer-extraction-by-page-association-3a499b2552ae
[hn-toc]: https://news.ycombinator.com/item?id=42315415
[reducto-compare]: https://llms.reducto.ai/document-parser-comparison
[procycons]: https://procycons.com/en/blogs/pdf-data-extraction-benchmark/
[boringbot]: https://boringbot.substack.com/p/pdf-table-extraction-showdown-docling
[unstructured-bench]: https://unstructured.io/blog/unstructured-leads-in-document-parsing-quality-benchmarks-tell-the-full-story
[docling-table]: https://procycons.com/en/blogs/pdf-data-extraction-benchmark/
[tabrag]: https://arxiv.org/pdf/2511.06582
[multimodal-finrag]: https://arxiv.org/pdf/2504.14493
[vision-chunk]: https://arxiv.org/html/2506.16035v1
[docling-reading-order]: https://github.com/docling-project/docling/issues/2128

- OmniDocBench (CVPR 2025) — <https://arxiv.org/abs/2412.07626> · <https://github.com/opendatalab/OmniDocBench>
- "OmniDocBench is Saturated, What's Next for OCR Benchmarks?" (LlamaIndex) — <https://www.llamaindex.ai/blog/omnidocbench-is-saturated-what-s-next-for-ocr-benchmarks>
- DocLayNet (KDD 2022) — <https://arxiv.org/abs/2206.01062>
- RoDLA (CVPR 2024) — <https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_RoDLA_Benchmarking_the_Robustness_of_Document_Layout_Analysis_Models_CVPR_2024_paper.pdf>
- LayoutReader (Microsoft, 2021) — <https://ar5iv.labs.arxiv.org/html/2108.11591>
- Éclair (2025) — <https://arxiv.org/abs/2502.04223>
- Reading-order detection in visually-rich documents (Pattern Recognition, 2024) — <https://www.sciencedirect.com/science/article/abs/pii/S0031320324000657>
- Header/footer extraction by page-association (Khawaja, 2023) — <https://medium.com/@hussainshahbazkhawaja/paper-implementation-header-and-footer-extraction-by-page-association-3a499b2552ae>
- Reducto: Docling vs LlamaParse vs Unstructured vs Reducto — <https://llms.reducto.ai/document-parser-comparison>
- Procycons PDF Extraction Benchmark 2025 — <https://procycons.com/en/blogs/pdf-data-extraction-benchmark/>
- Boringbot table extraction shootout — <https://boringbot.substack.com/p/pdf-table-extraction-showdown-docling>
- Unstructured benchmarks blog — <https://unstructured.io/blog/unstructured-leads-in-document-parsing-quality-benchmarks-tell-the-full-story>
- Vision-Guided Chunking (2025) — <https://arxiv.org/html/2506.16035v1>
- TabRAG (2025) — <https://arxiv.org/pdf/2511.06582>
- FinSage Multi-aspect RAG for Financial Filings — <https://arxiv.org/pdf/2504.14493>
- HN: TOC / header-footer in RAG — <https://news.ycombinator.com/item?id=42315415>
- Docling pluggable OCR / reading-order issue — <https://github.com/docling-project/docling/issues/2128>
- Unstructured docs — Document Elements & Metadata — <https://docs.unstructured.io/open-source/concepts/document-elements>
