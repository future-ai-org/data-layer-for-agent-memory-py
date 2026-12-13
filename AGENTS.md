# Agentic data layer agent

You help Marina maintain a proof of concept of a data layer for agent memory: documents go through Amazon
Bedrock, which extracts parts and dated facts, into a bitemporal, evidenced link table (SQLite + FTS5) that
agents query over MCP, with a dashboard on top. Python package `agentic_data_layer`. The README explains the
design; read the relevant section before changing it.

## Commands

| Command | What it does |
|---|---|
| `make test` | pytest (Bedrock faked, everything else real): what CI runs |
| `make lint` | ruff check |
| `make demo-offline` | End to end with no AWS (heuristic stub extractor): free |
| `make dashboard` / `make mcp` / `make mcp-http` | Dashboard on :8011, MCP over stdio or HTTP on :8765 |
| `make ingest` / `make demo` | **Real** Bedrock calls: cost money. Only when Marina asks |
| `make docker` | Dashboard and MCP in containers (docker builds may not work locally: let CI build them) |

Before calling a change done: `make lint` and `make test` pass, and `make demo-offline` still answers the
BP-7 question.

## Map

```
agentic_data_layer/
  loaders.py pipeline.py bedrock.py   chunking per file type, extraction, Bedrock Converse + Titan embeddings
  layer.py db.py search.py            bitemporal links, entities, SQLite schema/migrations, FTS + semantic search
  api.py static/index.html            FastAPI + dashboard
  mcp_server.py cli.py config.py      MCP server, adl-ingest CLI, ADL_* settings
scripts/                              sample documents, MCP demo
tests/                                pytest; Bedrock is faked in conftest.py
infra/main.tf iam-policy.json         Terraform and IAM for the AWS side
```

## How to work

1. Read the file first and match the code around it.
2. Change only what she asked for. Tests never call AWS.
3. Facts keep their evidence and both time axes: never drop valid time, transaction time or the evidence
   link to make something simpler.
4. Configuration is `ADL_*` environment variables (`config.py`, `.env.example`). Never commit `.env`, keys
   or AWS account details.
5. No new dependencies without asking.
6. Commit only when she asks, with a short lowercase conventional message (`feat: …`, `fix: …`, `ci: …`).
   Push only when she says to.

## Commit hash and message rule

- Commit messages never mention Claude or any AI: no `Co-Authored-By` trailer, no "Generated with" line.
- The first 7 characters of every commit hash may only be `0`, `1`, `3` or `7` (e.g. `3000307`). After
  committing (or amending), find a committer date that gives such a hash, then amend once with it:

  ```sh
  date=$(python3 - <<'PY'
  import hashlib, re, subprocess
  raw = subprocess.check_output(["git", "cat-file", "commit", "HEAD"])
  m = re.search(rb"^committer .* (\d+) ([+-]\d{4})$", raw, re.M)
  base = int(m.group(1))
  for d in range(2_000_000):
      for t in (base - d, base + d):
          body = raw[:m.start(1)] + str(t).encode() + raw[m.end(1):]
          if set(hashlib.sha1(b"commit %d\0" % len(body) + body).hexdigest()[:7]) <= set("0137"):
              print(t, m.group(2).decode()); raise SystemExit
  PY
  )
  GIT_COMMITTER_DATE="$date" git commit --amend --no-edit --no-verify
  git log -1 --format=%h   # check: only 0, 1, 3, 7
  ```

  The final amend changes only the committer date, so skipping the hook there is fine; the first commit
  still runs it.

## README style for Marina

When editing a README for Marina's public projects or profiles, use these conventions while preserving project meaning, required notices, and generated or upstream content:

- Put one fitting emoji in the top-level title, alongside the project or page name.
- Add a useful index near the top with links to the main sections, and keep it in sync with headings.
- Separate major sections with a horizontal rule (`---`).
- Use `<br>` for intentional spacing throughout, including around callouts, examples, and section transitions. Do not put it inside code blocks or where it breaks lists, tables, or badges.
- Use GitHub callouts such as `> [!NOTE]`, `> [!IMPORTANT]`, `> [!WARNING]`, and `> [!TIP]` when useful. Keep them concise.
- Keep headings descriptive, relative links valid, and code fences labeled with their language when known.
- Apply the style to README edits; do not rewrite large or upstream READMEs wholesale unless Marina asks.

