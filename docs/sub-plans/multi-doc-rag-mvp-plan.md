# Multi-Doc RAG MVP Plan

## Summary

Move the pipeline from "single corpus, single tenant" to "many users
upload DOCX files and query them," then tighten the inner loop so we
can iterate on indexing/retrieval changes without paying for RAGAS on
every run.

Four sequential steps:

1. **Multi-tenant primitives** — `tenant_id` + `doc_id` payload,
   Qdrant payload indexes, retrieval filter wiring.
2. **Inner-loop testset (LLM-auto + curate + augment)** — produce
   `testset_v1.jsonl` covering both shipped DOCX files using the
   existing `eval create-dataset` LLM provider, then validate and
   hand-augment.
3. **Deterministic-only default eval** — keep `ret_hit / recall /
   MRR@10 / num_match / latency_p95` as default; promote
   faithfulness / answer_relevancy / context_precision behind a
   `--full-eval` flag.
4. **2-doc baseline rows + iterate** — run all three chunkers over
   both shipped docs against `testset_v1.jsonl`, post baseline rows
   to `BENCHMARK.md`, then drive the next experiment from the
   metric pattern.

Steps 1 and 2 are independent and can be parallelized. Steps 3 and
4 stack on 2.

Companion docs: [`chunking-plan.md`](chunking-plan.md),
[`eval-dataset-generation-plan.md`](eval-dataset-generation-plan.md),
[`indexing-mvp3-plan.md`](indexing-mvp3-plan.md),
[`../survey/chunking-methods-and-eval.md`](../survey/chunking-methods-and-eval.md),
[`../survey/preprocessing-and-normalization.md`](../survey/preprocessing-and-normalization.md).

## Goal

After this plan:

- Two real DOCX files (AVATAR small + Project Dawn large) are
  indexed in one Qdrant collection scoped by `tenant_id` + `doc_id`,
  with payload-filtered retrieval working end-to-end.
- A locked `testset_v1.jsonl` of 30–50 questions covers both docs
  with question types representative of the target use case.
- The default eval loop runs in under a minute per chunker config
  and uses no LLM judges.
- `BENCHMARK.md` has 3 baseline rows (one per shipped chunker) on
  the new 2-doc setup; subsequent experiments stack on those rows.

---

## Step 1 — Multi-tenant indexing primitives

### Plan

1. **Payload schema additions.**
   - Add `tenant_id` (string) and confirm `doc_id` (already present
     on chunks via `chunk_id` prefix) to every Qdrant point payload
     at upsert time.
   - Source of `tenant_id` for now: a single config field
     (`indexing.tenant_id`, default `"default"`) or CLI flag
     `--tenant-id`. No real auth surface yet — we just want the
     field on every point so retrieval can filter on it.
   - Continue stamping `embedding_model` (commit `05b406f`),
     `chunk_strategy`, `chunk_type`, `heading_path`, `page_number`.

2. **Qdrant collection-side changes.**
   - On collection create, declare payload indexes:
     - `tenant_id` — type `tenant` (Qdrant ≥ 1.11; falls back to
       `keyword` if version is older).
     - `doc_id` — type `keyword`.
     - `chunk_strategy` — type `keyword` (cheap and lets you A/B
       chunkers in the same collection later).
   - For an existing collection, apply via
     `client.create_payload_index(...)` once; idempotent.

3. **Retrieval filter wiring.**
   - Update `src/pipelines/rag_query.py` and any retriever provider
     to **always** pass a `must` filter on `tenant_id` (mandatory)
     and an optional `must` filter on `doc_id IN [...]` when scoped.
   - Plumb `tenant_id` and optional `doc_ids` through the eval
     runner (`scripts/eval/*.sh`, `eval run` CLI).
   - For backward compat, treat absence of `tenant_id` in payload
     as belonging to a `"default"` tenant — only matters for
     pre-existing artifacts you don't want to re-index yet.

4. **CLI flags.**
   - `indexing` command: `--tenant-id` (default from config).
   - `query` and `eval run` commands: `--tenant-id`,
     `--doc-id` (repeatable for multiple).

5. **Acceptance test.**
   - Index AVATAR + Project Dawn into one collection under
     `tenant_id=dev`.
   - Query A: no `doc_id` filter — both docs' chunks may appear.
   - Query B: `doc_id=avatar_<...>` — only AVATAR chunks appear.
   - Query C: different `tenant_id` — zero results.

### Concerns

- **Payload-index migration on existing collections.** If the
  current collection in use was created without `tenant_id`
  index, `create_payload_index` is required before filtered
  search performs well. Without the index, filtered queries
  scan-and-filter; recall stays correct but latency degrades.
  Apply the index once at startup or in an idempotent migration
  script.
- **Qdrant version pin.** The `tenant` payload-index type
  requires ≥ 1.11. Confirm the pinned client and server. If <
  1.11, fall back to `keyword` and accept somewhat worse on-disk
  locality — quality is identical.
- **Forgetting the filter in a code path.** The biggest risk.
  Enforce by (a) making `tenant_id` a required argument in the
  retriever's base method (no default), and (b) adding a single
  unit test that calls the retriever without `tenant_id` and
  expects a `TypeError`/`ValueError`.
- **Re-indexing existing experiments.** Old eval runs exist
  under `experiments/eval/` indexed without these payload
  fields. Don't re-index them — treat them as historical. New
  runs use the new schema.

### Notes

- Single collection, payload partition — already settled in
  conversation; aligns with [Qdrant's multitenancy
  guide](https://qdrant.tech/documentation/manage-data/multitenancy/).
- Don't put `tenant_id` in the chunk_id. `chunk_id` should remain
  `<doc_id>:chunk:<n>` — identity tied to the doc, not its
  current owner.
- Tiered multitenancy (Qdrant 1.16) is overkill until any one
  tenant has > ~1M points. Defer.
- This step is the *enabler* for everything downstream. Without
  it, "two docs in one collection" is the same as "two docs in
  one corpus with no scoping" — which is what the repo has today
  in disguise.

---

## Step 2 — Inner-loop testset via LLM auto-generation + curation

### Plan

**2.0 Prereq — chunk both docs (~10 min)**

Run `parser` → `parser preprocess` → `chunk prepare` for both DOCX
files using the chosen baseline chunker (`section_table`
recommended). End state: `chunks.json` containing both `doc_id`s.

**2.1 Auto-generate per-doc (~10 min wall, ~$1–2 API)**

```bash
# Per-doc generation — keeps distribution balanced across docs
uv run python -m src.cli eval create-dataset \
  --input data/artifacts/<run_id>/chunked/chunks.json \
  --config configs/eval-dataset-llm.yml \
  --doc-id <avatar_doc_id> \
  --output-dir data/artifacts/<run_id>/eval/_avatar

uv run python -m src.cli eval create-dataset \
  --input data/artifacts/<run_id>/chunked/chunks.json \
  --config configs/eval-dataset-llm.yml \
  --doc-id <dawn_doc_id> \
  --output-dir data/artifacts/<run_id>/eval/_dawn
```

(If `--doc-id` is not currently a flag on `eval create-dataset`,
filter `chunks.json` upstream into `chunks_<doc_id>.json` and feed
each into the generator separately. Simpler than adding a flag.)

Existing distribution in `configs/eval-dataset-llm.yml` (15
direct_lookup / 8 semantic_paraphrase / 8 table_lookup / 6
multi_hop / 3 no_answer = 40 per doc) is appropriate for finance
docs — keep it for v1.

**2.2 Validation pass (~30–60 min, mostly automated)**

Build a small validator (extend `eval_create_dataset.py` or new
`src/core/dataset_generation/validator.py`). Drop a row if any of:

| Check | Reason |
|---|---|
| `evidence_chunk_ids` not present in `chunks.json` | LLM hallucinated chunk IDs |
| For `direct_lookup` / `table_lookup`: `answer` string not substring of evidence chunk content | Non-grounded answer |
| For numeric answers: extracted digits absent from evidence | Numeric hallucination |
| Question length < 5 chars or > 300 chars | Garbage |
| Answer is empty / "N/A" / "Cannot determine" (and type ≠ `no_answer`) | Lazy generation |
| `no_answer` row whose answer string *does* appear in any chunk | Mislabeled |
| Near-dup of an already-kept question (cosine ≥ 0.95) | Auto-gen often clusters |

Eyeball-sample 5 from each type (≈ 25 questions, ~10 min). If a
type has > 50% drops in the validator (often `multi_hop`),
regenerate just that slice with stricter prompting or hand-write
those rows.

**2.3 Hand-augment with hard cases (~30 min)**

Add 5–10 questions the auto-gen pipeline can't produce:

- **Cross-doc questions** — e.g. "Which of these two companies
  was incorporated earlier?" Tests retrieval doesn't fail when
  both docs have similar content; tests the `doc_id`-filter
  story.
- **Heading-disambiguated** — same content fragment under
  different heading paths in the two docs. Tests whether
  `heading_path` actually helps retrieval.
- **Footnote / table-caption numerics** — exact figures that
  live in places `table_lookup` won't catch (footnote
  references, caption text).
- **Boilerplate-trap** — a question whose right answer is
  *near* a frequently-recurring header/footer string. Catches
  boilerplate-as-evidence regressions.

**2.4 Lock + version (~10 min)**

- Final merged file: `data/artifacts/<run_id>/eval/testset_v1.jsonl`.
- Versioned filename — never edit in place; `_v2`, `_v3` for
  future revisions.
- Audit JSON: `testset_v1.audit.json` with
  `{generated, dropped_per_check, hand_added, final_count}`.
- Add a one-line description to `BENCHMARK.md` (n questions,
  generator config, doc IDs, distribution).
- Copy locked testset into the repo at
  `tests/eval/fixtures/testset_v1.jsonl` so it survives
  `data/artifacts/` cleanups and is reproducible across machines.

### Acceptance

- 30–50 final questions in `testset_v1.jsonl`.
- Each row has `evidence_chunk_ids` resolvable in `chunks.json`.
- Both docs represented (≥ 8 questions each); cross-doc and
  heading-disambiguated cases included.
- Distribution roughly matches the configured ratios after
  curation; `no_answer` and `multi_hop` actually present.
- Audit JSON saved alongside.

### Concerns

- **Hallucinated answers.** LLM generators frequently produce
  answers that don't appear verbatim in the cited evidence. The
  substring check in §2.2 is the primary safety net — don't skip
  it just because the model is GPT-4o.
- **Multi-hop validation is fuzzy.** No single-chunk substring
  check applies. Either accept a softer rule (each clause of the
  answer maps to *some* chunk in the evidence list) or hand-write
  multi-hop rows.
- **Per-doc skew.** Project Dawn is ~50× the chars of AVATAR. If
  you let the generator run over the merged `chunks.json`, you
  get ~95% Dawn questions. Per-doc generation (split + run twice
  + merge) avoids this.
- **`no_answer` mislabeling.** Auto-generated `no_answer` is
  unreliable — the LLM tends to invent plausible questions whose
  answers actually do exist. Hand-write at least half of the
  `no_answer` slot.
- **Versioning.** `data/artifacts/` is gitignored per
  CLAUDE.md. Locked testset *must* be checked into the repo at
  `tests/eval/fixtures/`. Otherwise it disappears on the next
  artifact cleanup and benchmark rows become unreproducible.
- **LLM-as-author bias.** The LLM finds it easy to ask
  surface-level lookups. Real users ask weirder, ambiguous, or
  multi-document questions. The hand-augment step partially
  compensates but won't fully cover this gap until real query
  logs exist.

### Notes

- Existing `configs/eval-dataset-llm.yml` distribution is well-
  tuned for finance documents — don't tune it for v1.
- `eval-dataset-llm-100.yml` exists for a 100-question scaled
  version — useful later as a held-out set once `v1` has
  stabilized as the dev set.
- Validator could optionally tag each question with a heuristic
  `difficulty` (e.g. number of chunks in evidence, presence of
  numerics) but this is low-priority — derive difficulty
  post-hoc from "which questions every chunker hits / misses."
- The hybrid (template + LLM + validator) approach in
  [`eval-dataset-generation-plan.md`](eval-dataset-generation-plan.md)
  is the longer-term direction; v1 is just the LLM half plus
  the validator.

---

## Step 3 — Deterministic-only default eval

### Plan

1. **Update default metrics.**
   - In each `configs/rag-ir-mvp*.yml` and `configs/rag-baseline*.yml`,
     change the evaluation block default `metrics` to
     `[ret_hit, recall, MRR, num_match]`. (Keep latency_p95 — already
     emitted from the run wrapper.)
   - Drop `faithfulness`, `answer_relevancy`, `context_precision`
     from the default list.

2. **Promote RAGAS behind a flag.**
   - Add `--full-eval` to `eval run` (or equivalent eval entrypoint).
     When set, append the three RAGAS metrics to the evaluator's
     metrics list at runtime.
   - No code change to `RagasEvaluator` — it already accepts a
     metrics list via options; just shift the default.

3. **Update `BENCHMARK.md` discipline.**
   - Allow rows without RAGAS columns. Mark missing columns as `—`.
   - Split the canonical table into a "Fast iteration (deterministic)"
     section and a "Promotion (full eval)" section, OR keep one table
     with `—` markers — pick one. Recommend the dual-section split:
     it's clearer at a glance.
   - Update `CLAUDE.md` "Benchmark discipline" to reflect: every
     non-promotion run reports the deterministic columns; every
     MVP-bump or "best of" claim reports the full eval. The
     append-only invariant is unchanged.

4. **Acceptance.**
   - `eval run` over `testset_v1.jsonl` (30–50 q) finishes in <
     60 s without `--full-eval`.
   - With `--full-eval`, runtime jumps to the existing RAGAS-paced
     time (multiple minutes); both modes write rows to
     `experiments/eval/experiments.jsonl` correctly.

### Concerns

- **Promotion-gate enforcement.** "Always run `--full-eval` before
  promoting an MVP" is a process rule. Easy to forget. Options:
  (a) document in `CLAUDE.md` (cheapest, lowest enforcement),
  (b) add a CI check that any new row in `BENCHMARK.md`'s
  "Promotion" subsection has non-`—` RAGAS columns. Recommend
  (a) for now; revisit if it causes incidents.
- **Comparing across regimes.** A deterministic-only row and a
  full-eval row are not directly comparable on faithfulness etc.
  The dual-section table makes this explicit; readers should
  know not to cross-compare.
- **Surprise removal.** If anyone external to this work has
  `eval run` muscle memory expecting RAGAS columns in stdout,
  they'll be confused. Print a one-line note "RAGAS metrics
  hidden; use --full-eval to include" at run start when not in
  full-eval mode.
- **`num_match` quality.** It's a substring check, not an LLM
  judge. It will under-count cases where the model paraphrases
  the right number ("$4.4M" vs "4,431,280"). Accept this for
  the inner loop; full eval at promotion catches it.

### Notes

- Pure config + doc change — no production code refactor.
- The deterministic stack (ret_hit/recall/MRR/num_match) was
  already being computed every run; this just stops doing the
  RAGAS work too. So inner-loop wall-clock drops by however
  long RAGAS was taking (the user's stated motivator).
- An alternative considered: keep RAGAS but lower `max_workers`
  / sample size. Rejected — variance in faithfulness over a
  small sample is too high to be useful, and you still pay the
  serial faithfulness-statement cost per question.

---

## Step 4 — Baseline rows + iterate from the metric pattern

### Plan

1. **Run the three shipped chunkers under identical retrieval/
   generation config.**

   ```bash
   # Chunker A
   uv run python -m src.cli chunk prepare \
     --input <normalized> --config configs/chunkers/section-table.yml
   uv run python -m src.cli indexing --input <chunks_A> \
     --config configs/rag-ir-mvp3.yml --tenant-id dev
   bash scripts/eval/ir_mvp3.sh   # uses testset_v1.jsonl

   # Repeat for section-token.yml and title-hierarchy.yml.
   ```

2. **Post baseline rows.**

   Append three rows to `BENCHMARK.md` under a new section
   "MVP — multi-doc baseline (2 docs: AVATAR + Project Dawn,
   testset_v1, deterministic-only)":

   - One row per chunker: `chunk_strategy | hit | recall@5 |
     recall@20 | MRR@10 | num_match | latency_p95 | n_chunks |
     n_vectors`.
   - Bold the per-column best.

3. **Slice metrics to find the bottleneck.**
   - Per-doc breakdown — does the chunker that wins overall lose
     on AVATAR or on Dawn?
   - Per-question-type breakdown — which type drags? `num_match`
     drop on `table_lookup` ⇒ table preprocessing; `recall@20`
     drop on `multi_hop` ⇒ chunker / hierarchy story.
   - Per-chunk-type breakdown of *gold-positive* questions —
     where do the table-chunk golds rank?

4. **Pick one experiment and run it.** Based on the slice:

   | Pattern | Likely cause | Experiment |
   |---|---|---|
   | Low `num_match` on table questions | Currency-cell / table-header preprocessing off | Turn on `merge_table_currency_cells` + `normalize_tables`; add 2–3 regression questions; re-run |
   | High `recall@20`, low `recall@5` | Ranking, not retrieval | Enable reranker (already shipped) |
   | Low `recall@20` everywhere | Chunker / embedder | Try a different chunker or experiment with contextual retrieval |
   | Cross-doc questions much worse than single-doc | `doc_id` filter / scoping bug | Re-test step 1's acceptance criteria |

5. **Repeat 1–4 for each experiment.** Each promotion-worthy
   improvement gets a `--full-eval` row in the Promotion
   section.

### Concerns

- **Variance on a 30–50 question testset.** A 2–3 percentage-
  point delta is in the noise. Look at *patterns* across
  questions (which specific questions flipped from miss to hit)
  rather than headline aggregates. If a delta only shows up on
  one or two questions, treat it as not-a-signal.
- **Project Dawn dominates.** If you don't slice by doc, the
  big doc dictates every aggregate. Per-doc slicing is mandatory
  for this corpus, not optional.
- **Slicing-tooling cost.** Per-doc and per-type slicing may
  require small changes to `scripts/eval/compile_benchmark.py`
  or a new flag on `eval run`. Cheap, but don't skip — without
  slicing, step 4 degrades into "stare at three numbers and
  guess."
- **Scope creep.** The temptation in step 4 is to introduce
  reranker, hybrid search, or contextual retrieval immediately.
  Resist for the first iteration — establishing a clean
  baseline first means subsequent improvements are
  attributable. One change at a time.
- **Append-only `BENCHMARK.md`.** Per CLAUDE.md, never edit
  existing rows. Regressions go in unchanged.

### Notes

- Three chunkers × deterministic eval ≈ 5–10 min compute per
  chunker on this small testset. Whole step is one afternoon
  if everything else is wired.
- Don't introduce new chunkers (semantic / late / contextual)
  in step 4. Those are deferred to subsequent MVPs once the
  bottleneck is identified.
- The "pick one experiment" rule from §4.4 is the heart of
  this whole plan: a clean baseline + a deterministic
  inner loop + slicing tooling lets the metric pattern *tell
  you* what to do next, instead of guessing.

---

## Follow-up TODOs (track separately, not Step 1–4)

- **Improve HTML→markdown converter** for tables and switch the LLM
  prompt-time default back to markdown. Today the LLM sees raw
  `table_html` because the markdown converter emits 10+ empty pad
  columns per row, split currency cells, and repeated multi-row date
  headers. Once the converter is fixed (drop pad columns, merge
  currency cells, collapse repeated headers), flip the priority in
  `src/core/generation/openai.py:_chunks_to_documents` so markdown
  wins by default and HTML is the fallback. Saves ~2–3× tokens per
  retrieved table.

## What's NOT in scope

- **Token-level IoU evaluator** ([Chroma-style][chroma]) —
  defer until the slicing in step 4 reveals chunker-size bias
  that recall@k can't disambiguate.
- **OmniDocBench-style intrinsic preprocessing eval** — needs
  hand-annotated ground truth; oversized for two docs.
- **Late chunking, ClusterSemanticChunker, Contextual
  Retrieval** — listed in
  [`../survey/chunking-methods-and-eval.md`](../survey/chunking-methods-and-eval.md)
  as next-MVP candidates after this plan lands.
- **Real auth surface for `tenant_id`** — for now, `tenant_id`
  is just a payload field set from config. JWT/session
  resolution comes when there's a real user-facing service.
- **Reading-order detection, font-cluster heading recovery,
  caption↔image association** — covered in
  [`../survey/preprocessing-and-normalization.md`](../survey/preprocessing-and-normalization.md);
  defer until a multi-column or figure-heavy doc shows up in
  the corpus.

## Acceptance for the plan as a whole

- Both shipped DOCX files indexed in one Qdrant collection
  under `tenant_id=dev`; payload-filtered queries scope
  correctly.
- `tests/eval/fixtures/testset_v1.jsonl` checked into the repo
  with audit JSON.
- Default `eval run` finishes in < 60 s on `testset_v1` and
  emits only deterministic metrics. Eval-run artifacts always land
  under `experiments/eval/<config-stem>-<timestamp>/` (the existing
  append-only log location); never under `data/dev/<corpus>/`.
- `BENCHMARK.md` shows three baseline rows (one per shipped
  chunker) with per-doc slices.
- One follow-up experiment has been run, posted as a row, and
  its result is the input to the next iteration.

[chroma]: https://research.trychroma.com/evaluating-chunking
