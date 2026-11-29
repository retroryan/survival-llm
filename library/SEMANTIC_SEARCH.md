# Plan: keyword search plus meaning search, shown in two sections

Goal: every library search runs two ways. One is today's keyword search (SQLite FTS5, `library/search.py`). The
other is a search by meaning over the 18,079,966 passage vectors made on Runpod ([CLOUD_EMBEDDING.md](CLOUD_EMBEDDING.md)).
The person sees the results in two sections, **Matching words** and **Related by meaning**, both in the app's search
panel and under a chat answer. The model gets the same two sections from `search_library`.

It's Mac first, as the vectors are. On Windows and Linux, search stays keyword-only until the Q8_0 test
(CLOUD_EMBEDDING.md, last section) says the same vectors work there.

## Status (2026-11-28)

Phases 1–5 are built, with `tests/vectors_test.py`. Phase 0's bench is deferred, since this laptop can't run it at 18M
alongside everything else. Until it runs, the candidate count is 5,000 (`SURVIVAL_LLM_CANDIDATES` overrides it).
`vectors.py bench` is written and ready. Decisions made while building:
- **The model gets 8 + 8**: 8 keyword results, then 8 by meaning, under the headings below. The judged eval can
  still revisit this.
- The topic filter uses a fourth file, `source.u16` (each passage's source id, 36 MB).
- The library check (passage count and max id) runs once per library per process. The server warms it at startup
  and after a library swap or move, since the count takes about 3 s cold.
- The off note in the app shows only for states the person can act on: no model (with a Download button), Ollama
  off, a changed model, mismatched vectors. Not on a Mac or no vectors: the search panel looks as it did before.

## What the tests already decided

From `semantic_test.py eval --doc-vectors embeddings.noindex/cloud/test-vectors --no-judge`. That run covered 354,894
passages from 19 sources, scored MRR over the top 10 by answer key:

| Method | Person's own words (78) | Model's queries (88) | ms per query (355k) |
|---|---|---|---|
| keyword (today) | 0.52 | 0.64 | 69 |
| vector 256d int8 | 0.68 | 0.76 | 6 |
| **vector 256d 1-bit + int8** | 0.67 | 0.76 | 8 |
| hybrid 1:1 | 0.67 | 0.72 | |
| **hybrid 1:2** (keyword : vector) | **0.70** | 0.73 | |

The cloud vectors matched the Mac's own vectors: cosine median 0.986, no NaN, and no paired drop whose margin
excludes 0.

What follows from it:
- **The 1-bit + int8 search is as good as the full int8 one**, so the app can use it. A 1-bit pass picks the
  candidates, and int8 orders them. That's what keeps the search affordable at 18M passages (see Phase 0).
- **For one merged list, use hybrid 1:2.** That applies where the person's question goes in as-is: the excerpts for
  models without tools, and the fallback when a model wrote no answer.
- **Splitting the results into two sections can't be judged by MRR.** The eval's "split: 4 keyword + 4 vector" scores
  low there only because the meaning hits sit at positions 5–8. What matters for the model is whether a good passage
  is anywhere in the 8 it sees. That's the judged eval's "in 8" column, which stopped at 252 verdicts. Phase 6
  finishes it.

## Files the app reads

These go in `<library>/vectors/`, so they move with the library when the app moves it:

| File | Size (18,079,966 passages) | What |
|---|---|---|
| `ids.u32` | 72 MB | passage ids, ascending (1 … 18,095,062, with gaps) |
| `bits.u8` | 579 MB | 32 bytes per passage: the sign of each of the 256 numbers |
| `int8.i8` | 4.63 GB | 256 bytes per passage: the unit vector × 127, rounded |
| `meta.json` | | the model, prompts, Ollama digest, count, max id, and the ids hash (from `verify`'s meta.json) |

`embeddings.noindex/library-971aa14f1c60/vectors.f16` (9.26 GB) stays where it is, as the source for these files. It
doesn't go into the library.

## Phase 0: measure at full size (Mac, ~1 h)

The 355k test can't show the speed or the candidate count needed at 18M. Before writing the app's code, a script
(`library/vectors.py bench`) should run every eval query against all 18M passages:

1. **Candidates.** For N = 1,000, 2,000, 5,000 and 10,000 candidates from the 1-bit pass, check how much of the exact
   int8 top 50 the int8 re-ordering of those candidates recovers. Pick the smallest N that recovers about 95%. The
   eval used 400 at 355k. Expect a few thousand at 18M.
2. **Time.** Measure the query embedding (Ollama, warm and cold), the 1-bit pass, the reorder, and today's keyword
   search on the real index. The target is under 0.5 s added to a search. The 1-bit pass reads 579 MB per query;
   viewed as 4 × uint64 per row it should take about 0.2–0.4 s on Apple silicon.
3. **Memory.** Check resident memory with a chat model loaded. The files are memory-mapped, so only the 579 MB bits
   file is read in full, and the OS can drop it from memory under pressure.

If the 1-bit pass is too slow, the fallback is an IVF index: k-means into about 4,000 clusters, searching the 20–50
nearest ones. That's a day's more work, and Phase 0 decides whether it's needed.

## Phase 1: `library/vectors.py`, the vector side

- **`install SRC LIB`** turns `verify`'s folder into `<LIB>/vectors/`, in chunks of 1M rows so it never holds 9 GB in
  memory. It writes `bits.u8` and `int8.i8`, and copies `ids.u32` and `meta.json`. It refuses when the library's
  passage count or max id differ from the meta's.
- **`Vectors.open(lib)`** returns None, with a reason, when it can't search by meaning:
  - not on a Mac
  - no `vectors/` folder
  - the library doesn't match (passage count and max id; one quick query, not a hash of 18M ids)
  - numpy is missing

  Otherwise it memory-maps the three arrays.
- **`Vectors.search(qvec, n, keep=None)`**:
  - 1-bit pass to N candidates (`np.bitwise_count` on the XOR, then `argpartition`)
  - int8 reorder of the candidates
  - returns passage ids with their scores, best first

  `keep` filters ids, for the topic filter. With a topic set, it takes more candidates.
- **`embed_query(text)`** calls `POST /api/embed` with `embeddinggemma-2:270m`, the query prompt
  `task: search result | query: {q}`, and `keep_alive` 15m, so the model stays loaded beside the chat model. It cuts
  the vector to 256 numbers and normalizes it. On any error it returns None, so the search falls back to keywords
  only.

**New dependency: numpy.** It's the one package this needs, since pure Python can't scan 18M rows.
`packaging/build.sh` adds it to the Mac's pip install (about 15 MB for arm64). Windows can wait until it gets meaning
search. `search.py`'s note says "stdlib only", so update it to say numpy is used only for meaning search, imported
lazily.

## Phase 2: `library/search.py`

`Library.search()` keeps its signature and its keyword results. `Combined`, `attach_excerpts`, the fallback, the evals
and the tests all call it.

New methods:
- **`Library.related(query, topic, limit, skip_docs)`**: meaning hits, one per article, skipping articles already in
  the keyword section. It reuses the keyword search's result-building, which this change pulls into a helper: the row
  join, the one-per-article and same-body dedupe, the "official" flag. For a meaning hit, the snippet starts at the
  query word it finds, else at the passage start.
- **`Library.search_both(query, topic, words=…, meaning=…)`** returns
  `{"words": [...], "meaning": [...], "meaning_status": "on" | "no-model" | "no-vectors" | "not-mac" | "error"}`. The
  embedding call and the FTS query run at the same time (a thread), so the slower one sets the time.
- **`Library.hybrid(question, limit)`** is hybrid 1:2 (reciprocal rank fusion, k = 60, as `semantic_test.fuse`), for
  `attach_excerpts` and `_rescue`. With no vectors, it's the keyword search.

`myfiles.Combined`:
- `search_both` puts the person's own files in the words section, the strong ones first as today. The meaning section
  is the library's only, since their files have no vectors yet.
- `hybrid` follows the same rule.

## Phase 3: what the model sees (`core.py`)

`search_library` returns two headed sections: 8 keyword results, then 8 by meaning (`core.SEARCH_EACH`). The meaning
section leaves out articles already in the keyword one.

```
Matching words:
[id 1403312] Carbon monoxide poisoning (MedlinePlus (NIH))
…snippet…

Related by meaning (may not use your words):
[id 9921045] Using a portable generator safely (Ready.gov)
…snippet…
```

- With meaning search off, it's today's output, with no heading, so nothing changes on Windows.
- The tool description changes from "Keyword search" to "Searches the offline library by keywords and by meaning".
  It keeps "use a few specific keywords": the words half needs them, and the eval found the vector side does just as
  well on the model's keyword queries (0.76).
- The search event carries `"how": "words" | "meaning"` on each result, and `meaning_status`. `seen` keeps the field,
  so the done event's `seen` list can be split on screen.
- `attach_excerpts` and the `_rescue` fallback search use `library.hybrid(question, 4)`. That's the person's own words,
  where hybrid 1:2 scored 0.70 against keyword's 0.52.

## Phase 4: the server (`app/server.py`)

- **`/api/search`** returns:

  ```json
  {"results": […words…], "related": […meaning…], "meaning": "on"}
  ```

  That's 15 + 15 (today it's 25 keyword results). `results` keeps its name, so an older page still works.
- **`/api/status`** adds `meaning: {"status", "why", "model", "mb", "downloadable"}` (`"checking"` until the startup
  check finishes).
- **The embedding model.** `embeddinggemma-2:270m` (378 MB) downloads with the library, through the existing pull
  code, on a Mac with vectors installed. After the pull, the server checks that the digest is
  `3963be2b16735897054a438b91f1bc64bf454df624967280be2a2d41874131aa`. A different digest means Ollama republished the
  tag, and the documents and queries would no longer match. Then meaning search stays off, with status `"model-changed"`.
  `NOT_CHAT` already keeps it out of the chat model list.

## Phase 5: the app (`app/static/app.js`, `app.css`)

- **Search panel (`searchLibrary`).** Two sections, each with a heading and a count:
  - **Matching words · 15**
  - **Related by meaning · 15**

  The result buttons are the same as today's. When meaning search is off, there's one line under the words section:
  "Search by meaning isn't set up on this computer" (or "…turns on when its 378 MB model finishes downloading"). An
  empty section says so instead of disappearing.
- **Under an answer (`showSources`).**
  - "Sources it read" stays one list.
  - The unopened results ("It searched, but didn't open any of these", and the "Other search results" fold) split into
    the same two headings, using each result's `how`.
  - Saved chats from before this have no `how`, so they show as Matching words.
- **"How it found this" steps.** The line becomes: Searched the library for "…" · 8 matching words, 8 by meaning.
- Use the existing `.label` and `.sources` styles for the headings, so there's next to no new CSS.

## Phase 6: tests and evals

- **`tests/vectors_test.py`**, run by `tests/run_all.py`:
  - a 1,000-passage synthetic library with random vectors and a stubbed `embed_query`
  - the 1-bit + int8 order matches the exact order on a small set
  - the topic filter, and skipping articles already in the words section
  - the off states each fall back to keywords: no folder, a mismatched library, no model, an Ollama error, not a Mac
  - `/api/search`'s shape, and that `results` is still there
- **Finish the judged eval.** It's resumable:
  ```
  .venv/bin/python -u library/semantic_test.py eval --doc-vectors embeddings.noindex/cloud/test-vectors
  ```
  Its "in 8" column for `split: 4 keyword + 4 vector` against `hybrid 1:2` decides whether the model gets two sections
  (Phase 3) or one hybrid list. Either way, the person still sees two sections. Hours with the chat model; it can run
  overnight.
- **`evals/retrieval_eval.py` and `evals/citation_check.py`** run before and after, so answers and citations don't get
  worse with the new tool output.
- Run the app (`bin/dev`). Ask the eval's harder questions, such as ones worded unlike any title. Check both panels,
  that a chat with Wi-Fi off still works, and that Stop still works during a search.

## Phase 7, later: other people's Macs

The packs are separate builds with their own passage ids, so these vectors don't fit them as-is.
`packaging/make_packs.py` gains a step that maps each pack passage to the dev library's vector by a hash of its
title plus its passage text. Packs reuse the dev library's converted text (`reused_docs`), so nearly all should match.
It embeds the few that don't on this Mac with Ollama, then writes the pack's `vectors/`.

Sizes grow with the pack's passage count: about 290 bytes per passage (256 + 32 + 4). That's about 5.2 GB for all 18M
passages, less for the packs. So it should probably be a separate, optional download ("Search by meaning, +N GB") in
`library-packs.json`, marked Mac only, rather than part of the library zip.

Also later:
- Vectors for the person's own files (small: embed them with Ollama when a file is added).
- Re-embedding a rebuilt source (`build_library.py --rebuild` changes passage ids, which turns meaning search off
  until `vectors.py install` runs again).
- The Windows/Linux Q8_0 decision.

## Order and effort

| Phase | Work | Blocks |
|---|---|---|
| 0 | bench at 18M (deferred) | the candidate count; maybe IVF |
| 1–2 | vectors.py, search.py | |
| 3–5 | core.py, server.py, app.js | 1–2 |
| 6 | tests; judged eval (overnight) | which output the model gets (one-line change) |
| 7 | packs | later |

Phases 0–5 are about two days of work, plus the overnight eval. Nothing in them changes the library index itself,
and with `vectors/` absent the app behaves as it does today.
