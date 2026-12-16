# 🧠 Agentic Data Layer

<br>

<p align="center">
  <img src="diagrams/data_layer_1.webp" alt="End-to-end ingestion flow from source upload through parsing and serving" width="1000">
</p>
<p align="center"><em><a href="https://marina.nullstar.fun/blog/idea_documents_to_agents.html">Check out my blog post about this project.</em></p>

<br>

## Index

- [Overview](#overview)
- [The data layer](#the-data-layer)
- [Run it](#run-it)
- [MCP tools](#mcp-tools)
- [HTTP API](#http-api)
- [Layout](#layout)

<br>

---

## Overview

<br>

- An end-to-end proof of concept of a data layer for agent memory. You upload documents (PDFs, scans,
spreadsheets, Word files, and text). 

- Amazon Bedrock extracts every part they name, plus what each document
is about and when its facts take effect. The data layer turns that into a **bitemporal link table**: dated,
evidenced facts that agents can walk through time over MCP.

<br>

### Architecture diagram

<br>

```mermaid
flowchart LR
    upload[Upload documents] --> storage[(S3 or disk)]
    storage --> chunk[Chunk by file type]
    chunk --> bedrock[Bedrock Converse<br/>forced tool call → typed JSON]
    bedrock --> merge[Merge results<br/>Re-check pages · optional Titan embeddings]
    bedrock -->|Output truncated at max_tokens| retry[Split chunk and retry]
    retry --> bedrock
    merge --> passages[(Parts + passages<br/>SQLite FTS5)]
    merge --> entities[Resolve entities]
    merge --> arrivals[(Arrivals ledger)]
    entities --> links[(Bitemporal links<br/>valid time × transaction time<br/>with evidence)]
    arrivals --> links
    merge --> links
    links --> dashboard[Dashboard]
    links --> mcp[MCP search · walk · timeline · evidence]
```

<br>

The question it is built to answer:

<br>

> *Battery pack BP-7 went into thermal runaway on the charger on 14 February 2025. Whose cells were
> inside it, since when, and which document says so?*

<br>

The sample documents tell the story: the Rev A bill of materials (January 2024, Voltaris cells), change
order ECO-23 (January 2025: Kestrel Energy cells and two more thermistors), and incident report IR-88.
All companies and part numbers are invented.

<br>

### BP-7 evidence timeline

<br>

```mermaid
flowchart LR
    bom["2024-01-08 · Rev A BOM<br/>BP-7 uses 16 Voltaris cells"]
    eco["2025-01-12 · ECO-23<br/>Ends the Voltaris cell interval<br/>Starts 16 Kestrel cells and thermistors"]
    incident["2025-02-14 · IR-88 arrives"]
    bom --> eco --> incident
    incident --> answer["As of 2025-02-14<br/>CEL-21700-50K × 16<br/>Made by Kestrel Energy"]
    eco -. evidence .-> answer
    answer --> source["battery-bp7-eco23.pdf, page 1"]
```

<br>

The offline demo prints:

<br>

```text
$ make demo-offline
--- Whose cells were inside BP-7 when the incident report arrived? ---
  2024-01-08  starts BP-7 -uses-> CEL-21700-50V
  2025-01-12  ends   BP-7 -uses-> CEL-21700-50V
  2025-01-12  ends   BP-7 -uses-> THM-NTC-10K
  2025-01-12  starts battery-bp7-eco23.pdf -about-> BP-7
  2025-01-12  starts BP-7 -uses-> CEL-21700-50K
  2025-01-12  starts BP-7 -uses-> THM-NTC-10K
  2025-02-14  starts incident-report-ir88.txt -about-> BP-7

  On 2025-02-14: CEL-21700-50K (x16.0), made by Kestrel Energy
  evidence: battery-bp7-eco23.pdf p.1: 1 | CEL-21700-50K | Li-ion cell 21700, 5.0 Ah, NMC | Kestrel Energy | KE-2170-50 | 16
```

<br>

---

## The data layer

<br>

| Table | Holds |
|---|---|
| `documents`, `parts`, `passages` | what Bedrock extracted, per document, plus full-text indexes |
| `entities` | assemblies, parts, organizations and documents, each with a normalized key (`CEL-21700-50K` → `cel2170050k`, `Halden Metals GmbH & Co. KG` → `haldenmetals`) |
| `arrivals` | one row per processing run: document, model id, prompt version, time. Never deleted |
| `links` | `src -rel-> dst` with `valid_from`/`valid_to` (when it was true), `recorded_at`/`retracted_at` (when we believed it), and evidence: document, page, part row, snippet, arrival |

<br>

### How facts change

<br>

- **A document only asserts what it says.** `about`, `mentions` and `made_by` are reconciled per document:
  reprocessing retracts the rows it no longer says and records the new ones. Re-running is a no-op.
- **Parts lists are snapshots.** `uses` is derived per assembly from all of its parts lists, ordered by
  effective date: a part on a list is used from that date, and a part missing from the next list stops on
  the next list's date. A quantity change closes one interval and opens another. Out-of-order arrivals,
  reprocessing and deletions all come down to the same step: derive the intervals, diff against the live
  rows, apply.
- **Nothing is erased.** Changing a row means stamping `retracted_at` and recording its replacement, so
  `walk(as_of=…, known_at=…)` can answer both "what was true then?" and "what did we believe then?".
  The one in-place update: when reprocessing replaces a document's part rows, unchanged links are
  repointed at the new rows, so evidence never points at a row that no longer exists.
- **A document is done when its facts are.** The status flips to `done` in the same transaction that
  writes its links, so no reader sees a finished document without them.

<br>

---

## Run it

<br>

```bash
make test           # install into .venv and run the tests: no AWS needed
make lint           # ruff
make demo-offline   # the whole flow with no AWS (heuristic stub extractor)
cp .env.example .env && make demo   # the same on Bedrock
make dashboard      # http://127.0.0.1:8011
```

<br>

The dashboard uploads and searches documents, and searching for an assembly or company (`BP-7`,
`Kestrel`) opens it in the data layer: the facts true on a date you pick, its timeline, and the
evidence behind each fact.

Batch ingest: `.venv/bin/adl-ingest drawings/*.pdf bom.xlsx`. Containers: `make docker` (dashboard on
:8011, MCP over HTTP on :8765).

<br>

### AWS setup

<br>

1. Pick a Bedrock text model that supports tool use, enable access to it in the Bedrock console, and
   set its model or inference-profile ID as `ADL_MODEL_ID` (plus Titan Text Embeddings V2 if
   `ADL_EMBEDDINGS=1`). The IAM policy allows any model; scope it to the ARNs you enable.
2. `infra/` (Terraform) creates a private, encrypted uploads bucket and the IAM policy, and prints the
   `.env` lines: `cd infra && terraform init && terraform apply -var bucket_name=<unique-name>`.
   Without Terraform, attach `iam-policy.json` yourself.

<br>

---

## MCP tools

<br>

| Tool | Use |
|---|---|
| `search_parts(query, document_id?, limit?)` | part numbers (exact, punctuation-insensitive), names, specs, manufacturers |
| `get_part(part_id)` | every field of a part, with its source snippet |
| `list_documents()`, `get_document_parts(document_id, …)` | what was uploaded; a whole parts list, paged |
| `search_document_text(query, …)` | passages in the documents' text |
| `find_entities(query)` | resolve a name or code to entity ids |
| `walk(entity_id, as_of?, known_at?, rels?)` | every fact true on a date, as known at a moment |
| `timeline(entity_id, known_at?)` | facts starting and ending, oldest first |
| `get_evidence(link_id)` | the part row, page text, model and prompt version behind a link |

Any MCP client that launches local servers (desktop assistants, IDEs, agent frameworks) takes the usual
config entry:

```json
{ "mcpServers": { "agentic-data-layer": {
    "command": "/abs/path/data-layer-for-agent-memory/.venv/bin/adl-mcp",
    "env": { "ADL_DATA_DIR": "/abs/path/data-layer-for-agent-memory/data" } } } }
```

Over HTTP: `adl-mcp --transport http --host 0.0.0.0 --port 8765 --allowed-host your.host`, with
`ADL_MCP_TOKEN` for bearer auth (the server warns when it listens beyond localhost without one).
`make mcp-demo` drives it as an agent would.

<br>

---

## HTTP API

<br>

| | |
|---|---|
| `POST /api/documents` | multipart `files`; same bytes again return the existing document (one file, one document); it is processed again with `?force=true`, or if its last run failed |
| `GET /api/documents[/{id}]`, `…/parts`, `…/parts.csv` | status, progress, extracted parts |
| `POST /api/documents/{id}/reprocess`, `DELETE /api/documents/{id}` | delete retracts its facts, history stays; both answer 409 while the document is queued or processing |
| `GET /api/search?q=` | `{parts, passages}` |
| `GET /api/entities?q=` | entity resolution |
| `GET /api/entities/{id}/walk?as_of=&known_at=&rel=`, `…/timeline` | the data layer through time; `rel` repeatable; bad dates are a 400 |
| `GET /api/links/{id}/evidence` | provenance of one fact |

Dates: `as_of` is `YYYY-MM-DD`; `known_at` is a date (end of that day, UTC) or an ISO timestamp
(UTC when it has no zone).

<br>

---

## Layout

<br>

```
agentic_data_layer/
  loaders.py      per-file-type chunking within Bedrock's limits
  bedrock.py      Converse extraction (forced tool), Titan embeddings, offline stub
  pipeline.py     upload -> storage -> chunks -> Bedrock -> merge -> index -> data layer
  db.py           documents, parts, passages, FTS5
  layer.py        entities, arrivals, bitemporal links, walk / timeline / evidence
  search.py       exact + BM25 + semantic, fused with reciprocal rank fusion
  mcp_server.py   MCP tools over stdio or streamable HTTP
  api.py          dashboard API
infra/            Terraform: uploads bucket + IAM policy
scripts/          sample documents (a BOM, a change order, an incident report, ...), MCP demo client
tests/            Bedrock faked at the client boundary; everything else real
```
