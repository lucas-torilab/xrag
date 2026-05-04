# XRAG

XRAG is a config-driven RAG pipeline for ingesting source documents, producing chunks, indexing them, and retrieving grounded answers. This context file fixes the project language around document identity so pipeline, SDK, and eval discussions do not drift.

## Language

**Document**:
A source artifact being ingested, chunked, indexed, and queried as one unit.
_Avoid_: file, upload, source

**Document ID (`doc_id`)**:
The canonical identifier for a Document across ingest, chunk artifacts, indexing, retrieval filters, and evaluation assets.
_Avoid_: `document_id`

**Chunk**:
A retrievable unit derived from exactly one Document and carrying that Document's `doc_id`.
_Avoid_: passage, segment

**Chunk V2**:
The canonical public chunk format used by the client API; all chunk import/export surfaces should converge on this shape.
_Avoid_: public chunk alias, SDK chunk variant

**Pipeline Chunk Artifact**:
The richer internal chunk payload written by the CLI/pipeline before conversion into Chunk V2.
_Avoid_: chunk v1 as a long-term public contract

## Relationships

- A **Document** has exactly one canonical **Document ID (`doc_id`)**
- A **Document** produces zero or more **Chunks**
- Every **Chunk** belongs to exactly one **Document**
- A **Pipeline Chunk Artifact** may be converted into **Chunk V2**

## Example dialogue

> **Dev:** "If the caller omits the document identifier during ingest, can we use the one already present in the chunks?"
> **Domain expert:** "Yes — but once chosen, that **doc_id** is the Document's canonical identity everywhere else."

## Flagged ambiguities

- `doc_id` and `document_id` were both used for the same Document identity — resolved: **`doc_id`** is canonical and `document_id` is an alias to remove from project language.
- `chunk v1` and `chunk v2` were both called "chunks" as if they were interchangeable — resolved: **Pipeline Chunk Artifact** is the internal CLI shape; **Chunk V2** is the client-facing canonical shape.
