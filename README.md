# pdf-rag

A little RAG pipeline I put together while learning how retrieval-augmented
generation actually works under the hood, instead of just reading about it.
Fittingly, the PDF I've been testing it on is a book about building RAG
systems.

Basic loop: pull text out of a PDF, chop it into chunks, embed those chunks,
push everything into Supabase (Postgres + pgvector + Storage), then ask
questions against it from a little Streamlit page.

## What's in here

```
pdf-rag/
├── app.py              # the Streamlit demo
├── search.py           # the actual embed-and-match logic, shared by app.py and the CLI
├── graph.py             # LangGraph state machine wrapping search() with retry/rewrite
├── query_rewrite.py      # Gemini call that rewrites a question for the retry
├── semantic_cache.py    # in-memory cache that matches by meaning, not exact text
├── generate.py          # Gemini call that answers the question from the retrieved chunks
├── requirements.txt
├── .env.example         # copy this to .env and fill in your own stuff
├── sql/
│   ├── schema.sql        # run this once for a fresh setup - tables, pgvector, match_chunks()
│   ├── hybrid_search.sql  # run after schema.sql - full-text column + hybrid_match_chunks()
│   └── migrate_to_384.sql # one-off, only if you've got an existing table at a different dimension
├── scripts/
│   ├── extract_pdf.py     # PDF -> data/pages.json
│   ├── setup_document.py  # uploads the PDF to Supabase Storage, writes the documents row
│   ├── chunk_and_upload.py # pages.json -> chunks table
│   ├── embed_chunks.py    # fills in embeddings for whatever chunks don't have one yet
│   ├── connect_supabase.py # quick sanity check, re-downloads the stored PDF
│   └── view_db.py         # peek at what's actually in the database
└── data/                 # gitignored, your PDF + pages.json + downloads all live here
```

## Setup

1. venv + deps:
   ```
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill it in:
   - `SUPABASE_URL` / `SUPABASE_SECRET_KEY`: Settings → API in your Supabase project. Use the `service_role` key, not the anon one.
   - `SUPABASE_S3_*`: only needed if you're hitting storage via the S3 protocol directly.
   - `DOCUMENT_ID`: just make up a UUID, it's how a document gets tied to its chunks.
   - `PDF_PATH`: wherever you put your PDF under `data/`.
3. Paste `sql/schema.sql` into the Supabase SQL Editor, run it once. That's
   it for a fresh setup - it already creates everything at 384 dimensions.
   Then run `sql/hybrid_search.sql` the same way - search calls
   `hybrid_match_chunks`, so it won't work without it. Safe to re-run, and
   it backfills existing chunks on its own, no re-ingest needed.

   `sql/migrate_to_384.sql` is not for new setups. It's only there because
   this project originally embedded with Gemini (768 dims) before switching
   to local sentence-transformers (384 dims), and that file is what migrated
   the already-existing table over. Only run it if you're in that same
   situation - you've got a `chunks` table built against a different
   embedding dimension and need to resize it without losing the rest of the
   schema. Starting clean? Ignore it entirely.

## Running it

In order, from the project root:

```
.venv\Scripts\python.exe scripts\extract_pdf.py
.venv\Scripts\python.exe scripts\setup_document.py
.venv\Scripts\python.exe scripts\chunk_and_upload.py
.venv\Scripts\python.exe scripts\embed_chunks.py
```

Check what landed in the db with `scripts\view_db.py`. Ask it something from
the terminal with:

```
.venv\Scripts\python.exe search.py "What is retrieval-augmented generation?"
```

or just run the actual UI:

```
.venv\Scripts\python.exe -m streamlit run app.py
```

## Hybrid search

Embeddings are good at meaning but bad at exact tokens - acronyms, error
codes, version numbers, names. That's the "RAG" vs "retrieval-augmented
generation" problem below, from the other direction. So retrieval runs two
searches in Postgres and merges them (`hybrid_match_chunks` in
`sql/hybrid_search.sql`):

- **keyword**: a generated `fts` tsvector column with a GIN index, queried
  with the question's words OR'd together (plain `plainto_tsquery` ANDs
  every word, which almost never matches a whole question)
- **semantic**: the same pgvector cosine search as `match_chunks`

The two ranked lists get fused with Reciprocal Rank Fusion - each chunk
scores `1 / (rrf_k + rank)` per list it shows up in, summed. Ranks, not raw
scores, so there's no need to make `ts_rank` and cosine comparable. Each
row comes back with `score` (the RRF score, what it's ordered by) and
`similarity` (plain cosine, still what the UI shows and what the
low-confidence check reads). `full_text_weight`, `semantic_weight` and
`rrf_k` are function args if one side needs to count for more.

`match_chunks` is still in `schema.sql` but nothing calls it anymore.

## Reranking and semantic caching

Hybrid search is a decent first pass but it's approximate - neither keyword
overlap nor cosine similarity always lines up with what's actually most
relevant. So there's an optional reranking step: pull 20 candidates
from hybrid search instead of 5, then run each (question, chunk) pair through a
cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, also local, also free)
which scores them properly, and keep the best 5 of those. Slower than plain
vector search since it's scoring 20 pairs instead of just sorting numbers,
but noticeably more accurate. It's opt-in - pass `reranker=None` (the
default) to `search()` to skip it.

There's also a semantic cache (`semantic_cache.py`) sitting in front of the
whole thing. Point of it: if someone asks basically the same question twice,
even worded differently, skip the DB round trip and the reranking entirely
and just hand back what we already found. It works by comparing the new
question's embedding against every cached one with cosine similarity, and if
something clears a 0.92 threshold, that's treated as "same question."

That threshold matters more than it sounds like it should. I tested a few
pairs to see where the line actually falls with `all-MiniLM-L6-v2`:

| pair | similarity |
|---|---|
| same question, different punctuation/casing | 0.97-0.99 |
| genuine paraphrase, same key terms | 0.95 |
| "what is RAG?" vs "what is retrieval-augmented generation?" | 0.13 |
| different question, same general topic | 0.15-0.25 |

So 0.92 catches typo-level rewording and real paraphrasing, and correctly
leaves alone questions that are actually different. The one surprising miss:
it does *not* connect an acronym to its spelled-out form unless the model
happened to learn that association - "RAG" and "retrieval-augmented
generation" score a measly 0.13 despite meaning the same thing to a human.
Worth knowing before you assume the cache is smarter than it is.

In `app.py` both of these are toggles in the sidebar, on by default, with a
running count of how many questions are cached this session and a note when
an answer came from cache instead of a fresh search.

The cache is in-memory and per-session (`st.session_state`), so it resets
whenever the Streamlit server restarts or a different browser session opens
the app. Fine for a demo. If this needed to persist or be shared across
users, it'd move into a Supabase table instead - embed questions as they
come in, run the same similarity check via `match_chunks`-style SQL instead
of in Python.

## How a search actually flows

`search()` in `search.py` is the plain version: embed, check cache, hit
`hybrid_match_chunks`, maybe rerank, done. `graph.py` wraps that same logic in a
LangGraph state machine so a bad first attempt can retry itself instead of
just returning nothing:

```
START
  |
  v
embed  <------------------------+
  |                              |
  v                              |
cache_lookup                     |
  |         \                   |
cache miss   cache hit           |
  |             \                |
  v              v               |
retrieve        END              |
  |    \                         |
  |   reranking? --> rerank      |
  |    \               /         |
  |     \             /          |
  +------ evaluate <--+          |
            |                    |
   no chunks, or similarity      |
   too low, retries left?        |
    /              \             |
  yes               no           |
   |                 |           |
   v                 v           |
rewrite            store         |
(Gemini rewrites     |           |
 the question)        v          |
   |                 END         |
   +------------------------------+
```

`rewrite` only fires once (`MAX_RETRIES = 1`) and only if a Gemini client was
passed in - no key, no rewrite, it just returns whatever it found. `evaluate`
calls it "low confidence" if no returned chunk has a similarity of 0.3 or more
(`LOW_CONFIDENCE_THRESHOLD` in `graph.py`). A cache hit skips all of this and
goes straight to `END`.

## Stuff worth knowing before you poke at this

Embeddings run locally through sentence-transformers (`all-MiniLM-L6-v2`,
384 dims). I originally had this calling Gemini's embedding API and burned
through the free quota in like four requests, so local won. No key, no
waiting around for rate limits to reset.

`chunk_and_upload.py` and `embed_chunks.py` are both safe to re-run. First
one clears out old chunks for the doc before re-inserting so you don't get
duplicates, second one only fills in embeddings that are still missing so
it picks back up where it left off if it died partway through.

`.env` has your real keys in it, it's gitignored, don't commit it.

## Answering the question

Retrieval alone just hands back the 5 best chunks, raw. The generation half
of RAG lives in `generate.py`: glue the chunk text together as context, hand
the question + that context to Gemini (same `GEMINI_API_KEY` the query rewrite
already uses), and tell it to only answer from what it's given.

In `app.py` that's the **Generate answer** button that shows up under a
search's results. It's a separate click on purpose - searching stays free and
local, and only the part that actually needs reasoning spends an API call.
It answers the question you typed, even if the search had to retry with a
rewritten one, and the answer shows above the chunks it was built from.

couple things that already bit me and probably will bite you too: Gemini's
free tier quota is stingier than you'd think, hit a 429 after a handful of
embedding calls earlier in this project, so put retry/backoff around it if
you're calling it in a loop. don't dump every chunk you retrieve into the
prompt either - 5 chunks at ~300 words is fine, crank match_count too high
and you either blow the context window or just drown the model in noise.
and actually tell it to stick to the context, skip that instruction and it
happily mixes in whatever it already "knows" and quietly defeats the whole
point of doing RAG in the first place.

## PR checks

Every pull request runs `.github/workflows/pr.yml`, which downloads Python
with `actions/setup-python` and installs the pinned tools from
`requirements-lint.txt` (black, isort, flake8, pytest) straight from PyPI.

- **Lint** runs `scripts/ci/pr_lint.py`: black, isort and flake8 on the Python
  files the PR touches, but only lines the PR adds or changes can fail it -
  older code isn't held to the new rules until someone edits it. Problems
  show up as inline annotations on the PR's "Files changed" tab and as a
  table in the run summary.
- **Unit tests** run `pytest` on the lint script itself.

Settings live in `.flake8` and `pyproject.toml`. Same check locally, against
your branch's base:

```
pip install -r requirements-lint.txt
python scripts/ci/pr_lint.py --base-ref origin/main
python -m pytest -q
```
