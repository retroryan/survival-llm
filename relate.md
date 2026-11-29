# Plan: a topic graph for the library, in Relate

Goal: help the AI, and the person, find the right topic and follow where it leads: what a condition's symptoms and
treatments are, what a medicine doesn't mix with, what a generator is dangerous with, what to search for next. Today
the model gets passages that match its words (FTS5) and passages close in meaning (the 18M vectors,
[library/SEMANTIC_SEARCH.md](library/SEMANTIC_SEARCH.md)). Neither tells it how topics connect, so a miss on the first
wording is left to the model's guesses.

The graph goes in **Relate**, Neo4j's embedded graph database (released 2026-11-11, Apache-2.0, `pip install
relate-db`, v1.4.0 on 2026-11-27). It runs in-process from Python (a PyO3 module, no server), speaks Cypher, keeps a
graph in one `.rl` file, and has wheels for Mac arm64 and Windows x64 (about 10 MB each). The embedded Python API sends
no telemetry; only the standalone CLI does, and the app won't ship the CLI.

**The rule that shapes everything below: the graph holds topics and how they connect, never passage text or
vectors.** Every node and edge points at passage ids, which already live on disk in `index.sqlite`, the text shards
and `vectors/`. The model still reads the passage with `read_article` before it says anything. The graph routes; the
passages answer, so citations work as they do today.

## Status: no model calls are approved (2026-11-29)

**Models are on hold.** No step of this plan may call a language model, through OpenRouter, Ollama Cloud, a Runpod
pod or anything else, until the person approves it. That covers Phase 0's extractor test, the bake-off, and all of
Phase 2L. Nothing in the build needs a key, and `build_graph.py` has no command that calls a model. The plan is built
on links (Phase 1) and the library's own structure (Phase 2). The model sections below are kept as costed notes for
a later decision, not as work to do.

Progress is tracked in [Status and progress](#status-and-progress) at the end.

## Short answers

**Would neo4j-graphrag's chunking help?** No. The library already has 18,079,966 passages (`library/passages.py`:
about 1,500 characters, cut on paragraph boundaries, under their headings). FTS5, the vectors, `read_article` and the
citation check all key on those passage ids. graphrag's `FixedSizeSplitter` would make chunks that line up with none
of them. Our passages go into its extractor as they are, each as a `TextChunk` with its passage id in `metadata`.

**Would its entity extraction help?** Yes, as a build-time tool on the sources that matter most, not on all of
Wikipedia. `LLMEntityRelationExtractor` with a fixed `GraphSchema` (our topic kinds and relation types, with
`additional_node_types` and `additional_relationship_types` off) gives typed edges, such as *ibuprofen INTERACTS_WITH
warfarin* or *hypothermia TREATED_BY passive rewarming*, that neither keyword nor meaning search can give. We use its
extractor and schema classes and skip the rest:

| graphrag part | Use it? | Why |
|---|---|---|
| `FixedSizeSplitter`, `SimpleKGPipeline` | no | re-chunks the text (above) |
| `LLMEntityRelationExtractor`, `GraphSchema` | **yes, at build time** | the typed relations; runs without a database |
| lexical graph (`Chunk` nodes with text, `FROM_CHUNK`) | no (`create_lexical_graph=False`) | chunk text in the graph is what we can't afford; we keep passage ids on edges instead |
| `Neo4jWriter`, the entity resolvers | no | they assume a Neo4j server (APOC, its procedures); our resolver matches titles and redirects, below |
| `VectorRetriever`, `VectorCypherRetriever` | no | need a Neo4j vector index over chunk embeddings; `vectors.py` already does that search |

**What's the cheapest structure?** It's already in the ZIMs, with no LLM at all: the links between Wikipedia,
WikiMed, Appropedia, Energypedia, WikEM, Gardenology and WikiCiv articles, and their redirects (aliases). That covers
the whole library and costs a few hours on this Mac. Phase 1 builds it first. Typed edges from infoboxes and headings (Phase 2) then go
on top, where links can't say *how* two topics relate.

**Do we need a model at all?** Not for the first version. The ZIMs carry typed structure that can be read with
rules: WikiMed and Wikipedia infoboxes (Symptoms, Causes, Risk factors, Complications, Treatment, Medication,
Prevention, Differential diagnosis, Drug class) whose values link to articles, section headings ("Signs and
symptoms", "Management", "Adverse effects"), NHS medicine sections ("Cautions with other medicines", "Serious side
effects", "Related conditions"), MedlinePlus drug and encyclopedia sections, and Stack Exchange tags. Phase 2 builds
typed edges from these with no LLM. An LLM pass (Phase 2L) is optional, on a small slice, and only if the evals show
gaps that structure can't fill.

**Why not keep chunks in the graph?** Relate keeps the whole graph in RAM, with no paging or spill to disk (its
`docs/limitations.md`). 18M chunk nodes and their mention edges would take several GB on a 16 GB Mac that is already
running a 6–18 GB chat model. Passages stay on disk; the graph and two small id files point at them.

## What's in the library (for sizing)

| Group | Passages | Text | Graph role |
|---|---|---|---|
| Wikipedia | 16,268,875 | 12.2 GB | links and redirects only (Phase 1); no LLM pass |
| Medical and emergency: WikiMed, MedlinePlus, WikEM, NHS medicines, CDC, Ready.gov, the manuals and guides | 733,000 | 0.62 GB | links + infobox and section edges (Phase 2); an LLM slice only if needed (2L) |
| How-to: Appropedia, Energypedia, Gardenology, iFixit, the 10 Stack Exchange sites | 1,078,000 | 0.87 GB | links where they have them, mentions, tags (Phase 2) |

## Files the app reads

They go in `<library>/graph/`, beside `vectors/`, so they move with the library. The app works as today when the
folder is absent.

| File | Target size | What |
|---|---|---|
| `topics.sqlite` | medical build: 43 MB | topics, names and aliases (with a full-text index), typed edges with their section, source and evidence passages, and LINKS_TO. Always used. |
| `topics.rl` | ≤ 300 MB on disk, ≤ 1 GB in RAM (Phase 0 sets the caps) | the typed edges again as a Relate graph, used only for paths between two topics when `relate-db` is installed. Without it, the same two-step search runs in SQLite. |
| `mentions.u32` + `mentions.off` | ~60 MB | per topic, the passage ids that mention it, strongest first (capped at 500) |
| `doc_topics.u32` + `doc_topics.off` | ~100 MB | per doc, its topics, so a search result can name its topics |
| `meta.json` | | library passage count and max id (the same check `vectors.py` does), build date, counts, Relate version |

The two id files are memory-mapped with numpy, like the vectors, and stay out of Relate's RAM.

### The graph's shape

```
(:Topic:Condition {id, name, aliases, kind, doc_id, passage_id, mentions})
(:Topic:Medicine …)  (:Topic:Hazard …)  (:Topic:Procedure …)  …

(a)-[:TREATED_BY {weight, evidence: [passage ids, up to 3], how: "infobox" | "section" | "link" | "llm",
                   section: "Cautions with other medicines"}]->(b)
```

- **Topic kinds** (labels; about a dozen, fixed): Condition, Symptom, Treatment, Medicine, Hazard, Procedure,
  Equipment, Material, Food, Plant, Animal, Other.
- **Relation types** (fixed): `SYMPTOM_OF`, `CAUSES`, `RISK_FOR`, `COMPLICATION_OF`, `CONFUSED_WITH`
  (differential diagnosis: what else it could be), `SIDE_EFFECT_OF`, `TREATED_BY`, `PREVENTS`, `INTERACTS_WITH`,
  `NOT_WITH` (contraindications and unsafe pairings, like a generator and a garage), `NEEDS` (a procedure needs a tool
  or material), `SUBSTITUTE_FOR`, `IS_A`, `PART_OF`, `TOXIC_TO`, and `LINKS_TO` (Phase 1, weighted).
- **Every edge carries evidence**: up to 3 passage ids where it was found. That's what the agent tool prints, so the
  model can open the passage.
- **A topic's home article** (`doc_id`, `passage_id`) is the article with its title, when there is one.

**Entity resolution** uses the library itself as the dictionary: article titles plus ZIM redirects (Wikipedia has
millions of redirects such as "Heat stroke" → "Heat illness"). An extracted name matches an exact title or alias
first, then a normalized one (case, plurals, punctuation). Only unmatched names that appear in at least 3 passages
become new topics. No APOC, no fuzzy merge across the whole graph.

## Phase 0: spike (half a day, this Mac)

1. **Relate at size.** In `.venv`, load synthetic graphs with batched `UNWIND` writes (a few thousand rows per
   statement, durability `everysecond` for the load): 300k / 1M / 3M nodes, 10 edges each. Record resident memory
   after open, `.rl` size, cold open time, and the time of a 1-hop and a 2-hop query with a `LIMIT`. This sets the
   node and edge caps. Check a read-only open from the Python API, and reads from several threads at once (the server
   is threaded).
2. **The app's Python.** The wheel imports in the bundled Python 3.12 on Mac and in the Windows build.
3. **Structure. (The extractor test is on hold with the rest of 2L: no model calls are approved.)** First count what
   the ZIMs give for free: infoboxes and their fields across WikiMed and Wikipedia's medical articles, the NHS and
   MedlinePlus section headings, WikEM's differential lists, and Stack Exchange tags. The extractor test below waits
   until Phase 5 says 2L is needed. **The extractor:** `LLMEntityRelationExtractor` with our `GraphSchema` on 300
   hand-picked passages (burns, CO, hypothermia, water treatment, canning, medicines, generator wiring), with
   graphrag's `OpenAILLM` pointed at OpenRouter (`base_url="https://openrouter.ai/api/v1"`, key from
   `OPENROUTER_API_KEY`). Run the same 300 through each model in [Choosing the extraction
   model](#choosing-the-extraction-model): about $1 for the dearest, cents for the rest. Check that it runs without a
   Neo4j driver, that structured output works through OpenRouter for each model, and grade the edges by hand, blind
   to the model: precision on the medical ones is the bar. Record, per model, the input, cached and output tokens and
   the cost OpenRouter reports, so 2L's estimate uses real numbers. Run it on 2L's chosen slice only.
4. **The ZIMs.** Check what Kiwix's Wikipedia and WikiMed ZIMs keep: links (relative `href`s), redirects, and whether
   any categories survive (likely not).

Go/no-go: if 1M topics plus 10M edges doesn't fit in about 1 GB, Phase 1 keeps fewer `LINKS_TO` edges in Relate and
moves the rest into a flat CSR file like `mentions`.

## Phase 1: the link graph from the ZIMs (no LLM; about a day, plus a few hours of build)

`library/build_graph.py links`:

- Walk the wiki-style ZIMs with the existing iterator (`build_library.zim_docs`). For each article, collect links to
  other articles and the passage each link sits in (`html_to_text` is ours, so it can record anchor positions as it
  converts). Read redirects as aliases. Map titles to doc ids with the `docs_title` index.
- **Topics**: every article of the medical, emergency and how-to wikis, plus the Wikipedia articles they link to or
  that 20 or more articles link to. Phase 0's cap decides the cutoff.
- **`LINKS_TO` weight**: reciprocal links and links made from many articles count more. Keep the top 20 per topic.
- **Mentions** for sources without links (Stack Exchange, iFixit, manuals, MedlinePlus): match topic names and aliases
  in passage text (Aho-Corasick, `pyahocorasick`, a build-time dependency only). This writes `mentions` and
  `doc_topics`, and gives co-mention counts, which become `LINKS_TO` edges between topics that are often mentioned
  together.
- `build_graph.py check` prints counts, the biggest topics, and 50 random edges with their evidence passages for a
  read-through.

At the end of this phase the graph already answers "what's related to this" for every source, and it ships on its
own.

## Phase 2: typed edges from the library's own structure (no LLM; about two days)

`library/build_graph.py structure` reads the same ZIM walk as Phase 1 and writes the same JSONL records (`how` set to
`infobox` or `section`), so `build_graph.py load` handles both.

- **Infoboxes** (WikiMed, and the medical articles in the Wikipedia ZIM). The infobox tables survive in Kiwix's HTML
  with their links. For example, *Carbon monoxide poisoning* → Symptoms: Headache, Dizziness, Chest pain,
  Confusion; Differential diagnosis: Cyanide toxicity, Aspirin poisoning…; Treatment: Oxygen therapy, Hyperbaric
  oxygen therapy. Field → relation: Symptoms → `SYMPTOM_OF`, Causes → `CAUSES`, Risk factors → `RISK_FOR`,
  Complications → `COMPLICATION_OF`, Treatment and Medication → `TREATED_BY`, Prevention → `PREVENTS`, Differential
  diagnosis → `CONFUSED_WITH`, Drug class → `IS_A`. A linked value resolves directly to a topic; unlinked text goes
  through the Phase 1 name matcher. A sample of 1,656 WikiMed articles (2026-11-28) suggests about 1,500 conditions
  with Symptoms, about 860 with Treatment, about 690 with Differential diagnosis, and about 16,000 linked typed
  values in WikiMed alone; Phase 0 counts them properly. These edges are close to 100% precise: they're the
  article's own summary.
- **Topic kinds without a model.** A medical-condition infobox makes a Condition, a drug infobox (ATC code, Drug
  class) or an NHS or MedlinePlus drug page makes a Medicine, and a topic named in a Symptoms field becomes a Symptom.
  The rest default to Other until a rule or Phase 2L says otherwise.
- **Section headings.** A link or name match inside a section gets that section's relation, with the heading kept
  on the edge (`section`). Wikipedia/WikiMed: "Signs and symptoms" → `SYMPTOM_OF`, "Causes" → `CAUSES`,
  "Treatment"/"Management" → `TREATED_BY`, "Prevention" → `PREVENTS`, "Adverse effects" → `SIDE_EFFECT_OF`,
  "Interactions"/"Contraindications" → `INTERACTS_WITH`/`NOT_WITH`. NHS medicines (1,345 pages): "Cautions with
  other medicines" → `INTERACTS_WITH`, "Common side effects"/"Serious side effects" → `SIDE_EFFECT_OF`, "Related
  conditions" → `TREATED_BY`. MedlinePlus: "Why is this medication prescribed?" → `TREATED_BY`, "What side effects
  can this medication cause?" → `SIDE_EFFECT_OF`, "Causes", "Symptoms", and "Alternative Names" → aliases. WikEM's
  "Differential Diagnosis" lists → `CONFUSED_WITH` (Phase 0 checks its HTML).
- **Stack Exchange tags and iFixit's device tree** become topics and `IS_A`/`PART_OF` edges for the how-to side.
- **Precision is lower for sections than for infoboxes.** "Mentioned under Treatment" isn't "is a treatment":
  a section can say *don't* use something. So section edges are labelled as such in `explore_topic`'s output
  ("under 'Treatment' in Hypothermia"), keep their evidence passage, and need 2 or more passages, or an official
  source, before they're shown. The model reads the passage before saying anything, as it does today.
- `build_graph.py check` prints 100 random edges per `how` and per relation for a read-through. That's the
  precision check, and it takes an hour instead of a model bake-off.

**What's lost without a model**: relations stated only in prose, mostly in the sources that have no infoboxes or
useful headings, like the field manuals, ready.gov, post-disaster guides and Stack Exchange answers (*generator
NOT_WITH garage*). Also negation and direction ("don't give aspirin to children"): rules can't tell "do" from
"don't". Phase 1's links and co-mentions still connect those topics; they just aren't typed.

## Phase 2L (optional, on hold): LLM relations on a slice, with graphrag

**On hold: no model calls are approved.** Nothing here runs until the person says so. Only if Phase 5's eval, run on links plus structure, shows missed questions that typed prose relations would fix.
With reasoning likely needed, the slice matters more than the model. Costs below use DeepSeek V4.1 Flash at low and
medium reasoning (about $0.00054 and $0.00114 a passage):

| Slice | Passages | Low | Medium | Why |
|---|---|---|---|---|
| **Prose-only survival sources**: survival manuals, military medicine, first-aid guides, medical library, ready.gov, post-disaster, CDC travel, water, USDA canning, food prep, knots | ~41k | ~$22 | ~$46 | the most survival-specific text, with no infoboxes or useful headings |
| + official medical: MedlinePlus, WikEM, NHS medicines | ~211k | ~$115 | ~$240 | medicine interactions and contraindications from official text |
| Lead passages only (the first passage of every WikiMed, MedlinePlus, WikEM and NHS article) | ~95k | ~$52 | ~$110 | each article's own summary; much of it already covered by infoboxes |
| All medical and emergency | 733k | ~$400 | ~$840 | most of it is WikiMed, which structure already covers best |

The first slice is the one to try first. Even Gemini 3.5 Flash at medium reasoning would cost about $700 for it.
The rest of this section is the pipeline for whatever slice is chosen.

`library/build_graph.py extract` — our own small pipeline around graphrag's extractor, not `SimpleKGPipeline`:

```
passages (index.sqlite + text shards)
  → TextChunks(TextChunk(text=heading + passage, index=i, metadata={"passage_id": pid}))
  → LLMEntityRelationExtractor(llm, create_lexical_graph=False, on_error=IGNORE)  + GraphSchema (fixed)
  → our resolver (titles, redirects, aliases)
  → JSONL on disk, one line per passage (resumable, like cloud_embed.py)
  → build_graph.py load: merge into topics.rl with batched UNWIND
```

- **The model**: whichever model wins Phase 0's grading, called through OpenRouter with graphrag's `OpenAILLM`
  (OpenRouter is OpenAI-compatible, so it is only a `base_url` and a key). No GPU pod to start, watch or terminate.
  This is build time only: the app never calls OpenRouter and stays offline. What's sent is the library's own public
  text, never anything a person typed.
- **Request settings**, set once in `OpenAILLM`'s `model_params`, with the extras OpenRouter needs in `extra_body`:
  - Reasoning at the lowest level that passes Phase 0's grading (`"reasoning": {"effort": "none"}` or `"low"`).
    Reasoning tokens are billed as output: 500 of them per passage roughly doubles the cost. But AA's scores are
    all with reasoning on, so "off" can't be assumed to be good enough.
  - The fixed part of the prompt (instructions, schema, examples, about 1,100 tokens) first and byte-identical on
    every call, the passage last, so the provider's prompt cache serves the prefix at the cache price. DeepSeek,
    Gemini and OpenAI models cache on their own; Anthropic models need a `cache_control` mark on the prefix.
  - `"provider": {"require_parameters": true}`, so OpenRouter routes only to hosts that support structured output,
    and a pinned, dated model slug (for example `deepseek/deepseek-v4.1-flash-1017`, not a `~…-latest` alias), so the
    model can't change mid-run.
  - `"usage": {"include": true}`, so each response carries its cost. The run adds it up and stops at a budget cap
    (`--max-dollars`).
- **The run**: a command the person starts and leaves (`python library/build_graph.py extract --tier medical
  --model … --max-dollars …`), resumable like `cloud_embed.py`: one JSONL line per passage, skip ids already written,
  retry 429s and 5xx with backoff, and a `verify` that lists missing and failed ids. See [Parallelizing the
  work](#parallelizing-the-work) for how many requests it keeps in flight.
- **Per-passage assumptions** behind every cost here: about 1,100 cached prefix tokens, 400 passage tokens, and
  300 output tokens plus reasoning. Wall time is set by concurrency, not hardware: the 41k-passage slice takes
  about 35 minutes at 64 requests in flight, and all 733k medical passages about 10 hours.
- **No Wikipedia pass**: 16M passages would be about $4,000 even with the cheapest good model, and its links already
  cover it.
- **Keep an edge only** if its relation fits the schema's patterns (graphrag's pruning, or ours), both ends resolve,
  and it comes from an official source or from 2 or more passages. Medicine edges (`INTERACTS_WITH`, `NOT_WITH`)
  need an official source (MedlinePlus, NHS medicines, WikEM, WikiMed). Each edge keeps up to 3 evidence passages.

### Choosing the extraction model

Sources: Artificial Analysis (AA) on 2026-11-29 (`aa-models-20261129T054243Z.csv`, plus parameter counts and licences
from AA's model pages in `aa-open-weights-params-20261129.csv` in the octomens data folder), and OpenRouter's live
price list on 2026-11-28 (dollars per million tokens). Please credit Artificial Analysis if this table is shared.

**AA's scores are measured with reasoning on**, at each model's default or highest effort ("DeepSeek V4.1 Flash 1017
(Max)", "Qwen3.8 27B (Xhigh)"). Without reasoning they drop a lot: DeepSeek V4.1 Flash's intelligence index falls from
32.4 to 18.5, and Qwen3.8 27B's healthcare score from 34.6 to 18.6. So the healthcare column shows each model's
ceiling, not what it does with reasoning off. Extraction is easier than AA's medical questions, so how much reasoning
it needs is an open question that Phase 0 has to answer. The costs below are for all 733k medical and emergency passages (the largest slice), with reasoning
off, low (about 500 extra output tokens per passage) and medium (about 1,500).

| Model (OpenRouter slug) | Open weights, total / active | Intel. | Health | In / out / cached | 733k off | low | medium |
|---|---|---|---|---|---|---|---|
| `deepseek/deepseek-v4.1-flash-1017` | yes, MIT, 552B / 16B | 32.4 | 41.3 | 0.15 / 0.60 / 0.003 | $180 | $400 | $840 |
| `meta/muse-ember` | no | 36.1 | 41.3 | 0.10 / 0.50 / 0.004 | $140 | $330 | $690 |
| `thinkingmachines/inkling-2-small` | yes, Apache 2.0, 594B / 17B | 30.7 | 40.8 | 0.15 / 0.50 / 0.03 | $180 | $360 | $730 |
| `anthropic/claude-haiku-5.5` | no | 36.5 | 37.5 | 0.10 / 0.50 / 0.01 | $150 | $330 | $700 |
| `minimax/minimax-m3.1-flash` | yes, MiniMax licence, 428B / 23B | 29.1 | 36.8 | 0.15 / 0.60 / 0.015 | $190 | $410 | $850 |
| `z-ai/glm-5.3-flash` | yes, MIT, 320B / 18B | 27.7 | 36.6 | 0.15 / 0.50 / 0.03 | $180 | $360 | $730 |
| `qwen/qwen3.8-flash` (AA: Qwen3.8 Flash Next) | yes, Qwen licence, 180B / 6B | 28.5 | 36.4 | 0.15 / 0.47 / 0.016 | $160 | $330 | $680 |
| `xiaomi/mimo-v2.6-flash` | yes, MIT, 309B / 15B | 26.8 | 35.1 | 0.14 / 0.28 / 0.0028 | $105 | $210 | $410 |
| `google/gemini-3.8-flash` | no | 30.7 | 38.3 | 0.825 / 4.125 / 0.0825 | $1,215 | $2,730 | $5,750 |
| `google/gemini-3.5-flash` | no | not scored | not scored | 1.50 / 9.00 / 0.15 | $2,540 | $5,840 | $12,400 |
| `google/gemini-4-hydrogen` (reference) | no | 54.1 | 53.3 | 1.50 / 7.50 / 0.075 | $2,150 | | |

For a slice, scale by its size: the 41k prose slice is about 5.5% of these figures.

- **Gemini 3.5 Flash has no AA scores in any variant** (High, Medium, Minimal). AA's site says "Intelligence Index:
  Unknown", so there's nothing to rank it on. It isn't cheap at this volume: its prices are 10× DeepSeek V4.1
  Flash's on OpenRouter for input and 15× for output. Gemini 3.8 Flash is scored and costs about half as much.
  Flash-Lite scores too low for medical edges (healthcare 20.5). Gemini 3.5 Flash goes into the bake-off anyway,
  since 300 passages cost about $1.
- **Small one-GPU models are weak here.** Mistral Small 4 (healthcare 8.8), Gemma 4 26B-A4B and 31B (intelligence
  about 4, no healthcare score) and Inkling 2 Mini (no healthcare score) are all well short. Qwen3.8 27B reaches
  34.6 only at Xhigh reasoning. The good open models are all 180B–600B mixture-of-experts.
- **The bake-off**: DeepSeek V4.1 Flash, Muse Ember, Qwen3.8 Flash, MiMo-V2.6-Flash, Claude Haiku 5.5, Gemini 3.8
  Flash and Gemini 3.5 Flash, all on the same 300 passages, each with **reasoning off and low**. Gemini 4 Hydrogen
  runs too, at its default reasoning, as a quality reference to grade against, not as a candidate. Record each
  model's reasoning tokens as well as its output tokens.
- **The rule**: choose the cheapest model and reasoning setting whose medical-edge precision is within a few points
  of the best, and whose structured output parses at least 99% of the time. At these prices, precision matters more
  than the dollars.
- **`:batch` variants.** OpenRouter lists `:batch` slugs at about half price (DeepSeek V4.1 Flash `:batch`: all
  733k passages for about $45 with reasoning off). Phase 0 checks how they work (asynchronous, a turnaround limit?) and whether
  graphrag's extractor can use them.

### Where to run it: OpenRouter, Ollama Cloud or a Runpod GPU

Prices read on 2026-11-28: Runpod from its GPU catalog, Ollama Cloud from ollama.com/pricing.

- **Runpod, self-hosted with vLLM.** The earlier "~$20 for the 733k medical passages" assumed a small model on one H100, and no small
  model is good enough (above). The smallest good open model is Qwen3.8 Flash Next: 180B total, 6B active, about
  180 GB at FP8. That's 2× H200 (Community $3.59/hr each, $7.18/hr together), or one B300 (Secure only, $10.49/hr).
  With only 6B active, throughput should be high; 8,000–15,000 output tokens/s is a guess for Phase 0 to measure on
  a short pod run (about $10). On that guess, the 733k medical passages cost about $30–55 with reasoning off, about $80–150 at low, and
  about $175–330 at medium. Against Qwen3.8 Flash through OpenRouter ($160 / $330 / $680), that's roughly a 2–5×
  saving: about $100–350. For the 41k prose slice, a pod saves only a few dollars. In return: a pod to run per
  `library/runpod-runbook.md`, a 180B model to download, and a guessed throughput.
- **Where self-hosting does pay: the Wikipedia pass.** 16M passages is 22× the medical set: roughly $700–3,500 self-hosted
  against $3,500–15,000 through an API, depending on reasoning. It's still out of scope unless Phase 5's eval shows
  typed edges beat links by a lot.
- **Ollama Cloud.** It isn't cheaper per token for the same model: DeepSeek V4.1 Flash is $0.30 / $0.006 / $1.20
  at peak and $0.15 / $0.003 / $0.60 off-peak (outside 12:00–18:00 UTC on weekdays, and all weekend), the same as
  OpenRouter. MiMo-V2.6-Flash and MiniMax M3.1 Flash cost the same on both. Its cheap models without OpenRouter
  equivalents (`gpt-oss:20b`, `nemotron-3-super`, `gemma4`) have no AA healthcare score, or a low one. The catch is
  concurrency: 3 requests at once on pay-as-you-go and Pro, 10 on Max, so the 733k medical passages take about 2.5 days at 10 (more with
  reasoning) or about 8 days at 3, against about 10 hours at 64 on OpenRouter. The one real saving is the Max plan,
  which is $100 a month for $300 of credits. If it's still sold to new accounts (a report says new Max sign-ups were
  paused), the 733k medical passages fit inside one or two months' credits. The 41k slice fits in pay-as-you-go.
- **The decision**: the bake-off settles the model and the reasoning level. If the winner is an open model and needs
  reasoning, self-hosting it on Runpod saves enough to be worth a pod (measure throughput first). If it works with
  reasoning off, the API costs $105–180 for all 733k medical passages and isn't worth a pod. For the small slices, always use the API. A closed winner (Muse Ember, Haiku) can only
  run through an API.

## Phase 3: the agent (`core.py`)

**A new tool, `explore_topic`:**

```json
{"name": "explore_topic",
 "description": "Look up a topic in the library's topic map: its main article, symptoms, causes, treatments, what not to combine it with, and related topics, each with an id for read_article. Use it to find what to read next, or when a search missed.",
 "parameters": {"topic": "a name, e.g. 'hypothermia' or 'ibuprofen'"}}
```

What the model gets back (short, with ids it can open):

```
Hypothermia (condition) · mentioned in 4,812 passages · main article: [id 1403312] Hypothermia (WikiMed)
Symptoms: shivering [id 1403320], confusion [id 1403320], slurred speech [id 8812004]
Treated by: passive rewarming [id 1403331], warm sweet drinks [id 77120]
Caused by: cold water immersion [id 2209981], wet clothing [id 77118]
Not with: rubbing the skin [id 1403331], alcohol [id 77120]
Related: frostbite, trench foot, cold shock response
```

- Name to topic: exact name or alias in Relate, then Relate's fulltext index, then the existing title search, then
  meaning search (the nearest passages' topics, by vote). An unknown name says so and suggests `search_library`.
- The printed `[id N]`s match `KNOWN_ID`, so `read_article` accepts them and the `UNSEEN_ID` guard keeps working.
- **One line added to `search_library`**: "Topics in these results: hypothermia, frostbite, cold water immersion
  (explore_topic)", from `doc_topics` of the top results. About 20 tokens. It gives the model better second wordings.
  Phase 5 decides whether it stays.
- The system prompt's search rule gains a clause: when a search misses, or the question is about combining things
  (medicines, chemicals, fuels), use `explore_topic`.
- With no `graph/`, the tool isn't offered and `search_library`'s output is unchanged.

**Graph and memory (later in this phase).** Memory notes stay the plain text file the person edits (`memory.py`). At
the start of a chat, the app matches each note to topics ("daughter is allergic to penicillin" → Penicillin). When a
search result or `explore_topic` reaches a topic within two `IS_A` / `INTERACTS_WITH` / `NOT_WITH` hops of a noted one,
the result carries one line: "Their memory notes say: daughter allergic to penicillin. Amoxicillin IS_A penicillin
[id …]." That's the safety check a list of notes can't do. The matched notes are held in a small in-memory Relate
graph (`:memory:`), rebuilt when the notes change, so the shipped `topics.rl` is never written.

## Phase 4: the server and app

- **`/api/topic?name=…`** and **`/api/topic/<id>`**: the topic, its relations grouped by type, each with its
  evidence passages, and its top mentioning passages. **`/api/status`** adds `graph: {"status", "topics", "edges"}`.
- **Topic chips.** Under the search panel's results and under an answer's sources, a row of the results' topics. A
  chip opens a topic page: the relations as grouped lists (the same groups the model sees), each item opening its
  passage in the existing reader, and related topics as chips again, with a back trail. That's "explore" for the
  person.
- **"How it found this"** shows an `explore_topic` step like a search: Looked up "hypothermia" in the topic map.
- **The Topic map page** (`/map`, built 2026-11-29 at the person's request): pictures drawn by
  [neo4j-viz](https://pypi.org/project/neo4j-viz/) in the server, with no Neo4j database, from `topics.sqlite`. It has
  three modes: one topic's neighbourhood (one or two steps out), how two topics connect, and a slice (kinds, source,
  relation; the 1,200 strongest edges). Clicking a topic grows the map from it and shows its details in a side
  panel. Clicking a line shows the passage it came from. It opens from a header button and from each topic page,
  in a window of its own in the app and in a tab in a browser.

## Phase 5: tests and evals

- **`tests/graph_test.py`**, run by `tests/run_all.py`: a tiny synthetic library and graph; name resolution through
  each fallback; `explore_topic`'s output and ids; the memory warning; the no-`graph/` and mismatched-library states
  fall back cleanly; `/api/topic`'s shape.
- **Retrieval**: the `semantic_questions.json` set plus about 40 new questions the graph should help with: combining
  questions ("can I take ibuprofen with warfarin"), substitutes ("what can I use instead of a tourniquet"), and
  questions worded unlike any title. Measure whether a good passage is in what the model saw ("in 8"), with and
  without the topics line and the tool.
- **End to end**: `evals/retrieval_eval.py` and `evals/citation_check.py` before and after, on each recommended model.
  Granite 8B and Gemma E4B matter most: a fourth tool can confuse a small model, and if it does, they get the topics
  line only. The judged accuracy and safety run must not gain a harmful answer.
- **Speed**: `explore_topic` under 50 ms warm; opening `topics.rl` at startup under 2 s, warmed in the background like
  the vectors check.

## Phase 6: packs and other people's computers

- Topics key on titles, so a pack's graph is the dev graph cut to the pack's docs: map titles to the pack's doc ids,
  drop topics with no article and no mentions left, and remap evidence passages by title plus passage-text hash (the
  same mapping `SEMANTIC_SEARCH.md` Phase 7 needs).
- **Small enough to go inside the library download** (target ≤ 300 MB for Everything, much less for Essentials),
  rather than a separate optional download like the vectors.
- **Works on Windows too.** Nothing in the graph needs Ollama embeddings except the last name-resolution fallback, so
  Windows gets the topic map even while meaning search is Mac only.
- `build_library.py --rebuild` changes passage ids; `meta.json`'s check then turns the graph off until
  `build_graph.py` runs again, as with the vectors.

## Parallelizing the work

Most of this plan doesn't depend on itself. Once a few interfaces are fixed, five streams can run at once, each in
its own git worktree (or a subagent's) and owning its own files, so they merge without conflicts.

**First, before anything forks:**

1. **Commit the meaning-search work** now sitting uncommitted in `core.py`, `server.py`, `app.js`, `search.py` and
   others. Worktrees branch from a commit, and Stream D edits the same files.
2. **Fix the contracts** in one short commit (about half a day):
   - `library/graph.py`, the only module the app imports: `Graph.open(dir) -> Graph | None`,
     `resolve(name) -> [Topic]`, `explore(topic_id, limit=6) -> dict` (the `explore_topic` JSON above),
     `doc_topics(doc_ids) -> {doc_id: [Topic]}`, `status() -> dict`. Plus a `FakeGraph` with about 50 hand-written
     topics (burns, CO, hypothermia, ibuprofen, generator…) and their real passage ids, so the app side can be built
     and tested before any real graph exists.
   - The file formats in `<library>/graph/`: `meta.json`'s fields, the `.u32` / `.off` layout, and the Cypher node
     and edge properties.
   - The JSONL record that both Phase 1 and Phase 2 write and `build_graph.py load` reads:
     `{"passage_id", "nodes": [{"name", "label"}], "edges": [{"from", "rel", "to", "section"}], "how": "link"|"infobox"|"section"|"llm",
     "model"}`.
   - `GraphSchema` and the infobox/heading → relation tables in one module (`library/graph_schema.py`), shared by
     Phase 2's rules and, if it happens, 2L.
3. **Split the build script**, so streams B and C don't both edit it: `build_graph.py` is a thin CLI over
   `graph_links.py` (Phase 1), `graph_structure.py` (Phase 2), `graph_extract.py` (2L, later) and `graph_load.py`
   (load, check).

**Then, in parallel:**

| Stream | Work | Owns | Needs | Ends with |
|---|---|---|---|---|
| A | Relate at size; the wheel in bundled Python on Mac and Windows (Phase 0.1–0.2) | scratch scripts, `graph_load.py` | — | caps; `load` working |
| B | Structure counts (Phase 0.3), then infobox and section edges (Phase 2) | `graph_structure.py`, `graph_schema.py` | C's name matcher | typed edges, no LLM |
| C | ZIM check, then the link graph and mentions (Phase 0.4, Phase 1) | `graph_links.py` | A's caps before the full build | first real `graph/` |
| D | `explore_topic`, the topics line, the memory check, endpoints, chips and pages (Phases 3–4) | `core.py`, `server.py`, `app.js`, `app.css` | `FakeGraph` | the app working on any graph |
| E | Tests, the ~40 new eval questions and their expected topics (Phase 5) | `tests/graph_test.py`, `evals/` | the contracts | a harness ready to score |

**Joins, in order:**

1. C's first graph lands. D switches from `FakeGraph` to it, and E runs the first scoring: links only.
2. B's typed edges load alongside the links. You read through `check`'s 100 random edges per relation.
3. E scores again, links plus typed edges. That decides whether 2L is needed (and on which slice), the topics line
   and the small-model question.
4. Phase 6 (packs, Windows) once the rest has settled.

With no model in the plan, nothing waits on hand-grading or a long run. All five streams are agent-sized, and the
calendar is about two to three days to links plus typed edges in the app. Your part is the read-through of `check`'s
sample edges and the eval questions. If 2L happens later, its bake-off and grading become the critical path.

**Parallelism inside the extraction run.** OpenRouter does the serving, so the run's speed is the number of requests
in flight:

- graphrag's extractor takes a `max_concurrency`; start at 32, raise it to 64–128 while 429s stay rare. At about
  3 s a request, 64 in flight is about 20 passages a second: the 41k prose slice in about 35 minutes, and all
  733k medical passages in about 10 hours.
- Shard by passage id (`--shard 0/4`), one JSONL file per shard, so several processes, or several machines, can each
  take a shard, and a crash loses at most the requests in flight.
- OpenRouter's rate limits depend on the account and the model's providers; Phase 0 measures the real ceiling.
- The budget cap is counted across shards (each shard writes its spend to its JSONL; `--max-dollars` reads them all).

## Risks

- **Relate is three weeks old.** It ships in the Mac app, but optional. As built, Relate holds only the typed
  edges, for paths between two topics. Every
  other lookup uses `topics.sqlite` and the memmaps, and the app falls back to SQLite when `relate-db` is missing.
  Pin `relate-db==1.4.0`. It imports and opens in the bundled Python 3.12.
- **neo4j-viz brings IPython.** neo4j-viz 0.5.0 needs IPython, jedi, pydantic and others, about 32 MB unpacked in
  the Mac app. It loads only when the Topic map page is first used (about 0.25 s), not at start-up. Each picture is
  about 1.8 MB of HTML, because NVL is inlined so the page works offline. That is fine on 127.0.0.1. If it ever
  matters, NVL's script can be served once as a static file.
- **Wrong edges from structure**: headings and bullets misread. As built, these are the noise below in Status and
  progress. They are mitigated by evidence on every edge, the "not checked by a person" note on every view, and the
  model reading the passage first.
- **Wrong edges from the LLM** (on hold), worst for medicines. Mitigated by the official-source rule, evidence on every edge,
  and the model reading the passage before it states anything. The tool's output is labelled as a map, not as facts.
- **OpenRouter during the run.** A model can be retired or rerouted, a provider can go down, prices can change. A
  pinned dated slug, `require_parameters`, the budget cap and resumable shards cover these. If the chosen model
  disappears, the run resumes on the runner-up from the bake-off, and the JSONL records which model wrote each line.
- **RAM.** Phase 0's caps, and Relate's `--logical-graph-size-limit` equivalent set at open, so a bad build fails
  loudly instead of swapping.
- **Prompt size.** `explore_topic`'s output is capped (about 6 items per group, about 600 tokens), and `trim()` shortens
  old results like other tool output.

## Order and effort

| Phase | Work | Blocks |
|---|---|---|
| 0 | spike: Relate at size, ZIM links, infobox and heading counts | the caps; Phase 2's rules |
| 1 | link graph, mentions, `doc_topics` (no LLM) | 0 |
| 2 | typed edges from infoboxes, headings and tags (no LLM) | 0's structure counts; 1's name matcher |
| 2L | **on hold**: optional LLM pass on a slice (41k prose passages ~$22–46) | your approval, and 5 shows gaps |
| 3 | `explore_topic`, the topics line, the memory check | 1 (2 makes it richer) |
| 4 | server endpoints, topic chips and pages | 3 |
| 5 | tests and evals | decides the topics line, 2L, small models |
| 6 | packs, Windows | 1–5 |

Phases 0–4 are about six days of work done one after another, or about three run as the parallel streams above,
and give a topic map with typed medical edges and no LLM spend. Phase 2L, if the evals ask for it, adds a day of
pipeline work and, for the 41k prose slice, well under $50 and under an hour of run time.

## Status and progress

Updated 2026-11-29. **No model calls are approved; models are on hold.** Everything built so far uses links and
the library's own structure only.

**Built (uncommitted):**

| Piece | Files | State |
|---|---|---|
| Phase 1: links, names, mentions, doc topics | `library/build_graph.py`, `graph_links.py`, `graph_load.py` | done |
| Phase 2: typed edges from infoboxes, headings, bullets and tags | `library/graph_schema.py`, `graph_load.py` | done for the medical sources; iFixit's tree is deferred |
| The app's reader | `library/graph.py` (fails soft: no-graph, no-numpy, mismatch) | done |
| Phase 3: `explore_topic` tool, the topics line under search results, prompt line | `core.py` | done; offered only when the library has a map |
| Phase 4: `/api/topic`, `/api/status` graph, topic chips and topic pages | `app/server.py`, `app/static/app.js`, `app.css` | done |
| Topic map page | `library/graph_viz.py`, `app/static/map.html`, `map.js`, `map.css`, `/api/graph/*`, `/api/window` | done; checked in a browser in all three modes and with expand on click |
| Phase 5: tests | `tests/graph_test.py` (a hand-written six-topic map; 54 checks), in `run_all.py` | done; the retrieval and end-to-end evals are not run yet |
| Packaging | `packaging/build.sh` ships `graph.py`, `graph_schema.py`, `graph_viz.py`, `neo4j-viz==0.5.0` and `relate-db==1.4.0` (Mac; Relate optional) | done; not yet built into an app. Both import and work in the bundled Python 3.12 |

**Design change from the plan above.** Relate holds only the typed edges, for paths. Topics, names, edges with
evidence, and links live in `topics.sqlite`. Mentions and doc topics live in CSR memmaps. This keeps the app's RAM
small, and the app works the same with `relate-db` missing.

**Measured on this Mac, on the full build (2026-11-29).** All of the library's 18,079,966 passages and every wiki
and Stack Exchange site (`build_graph.py all`).

| | |
|---|---|
| Walk (links) | about 45 min: Wikipedia is 2,431 s for 7.55 million entries (2,531,710 pages, 4,171,631 redirects); the rest take seconds each. 1.1 GB of walk files in `graph-work/` |
| Load | 531 s (8.9 min), 10.5 GB peak |
| Size | 696,049 topics, 109,428 typed edges, 12,223,867 links; 936 MB in `graph/` (`topics.sqlite` 667 MB, mentions 222 MB, Relate 20 MB) |
| Mentions | 85,485,131 found, 55,595,718 kept; 293 names too common to count |
| Opening in the app | 0.39 s; with the map open the process is 119–185 MB |
| Lookups | a name or whole question 1–60 ms; `explore_topic` 2–60 ms; a path through Relate 12 ms |
| Topic map page | options 0.18 s; a slice of Condition and Medicine 0.34 s (1,063 topics, 1,200 lines, 2.1 MB page); two steps out from Dehydration 44 ms (589 topics) |

Typed edges grow only 7% over the medical build. They come from medical infoboxes and headings, and Wikipedia's
general articles add few. Wikipedia adds the topics, names, links and mentions.

At full size the check showed new noise, fixed in the build on 2026-11-29 (needs `build_graph.py load` again):
- **One stray edge gave a topic its kind.** "Take" (the song article, matched in an NHS side-effects list), Fire
  and Bleach came out as symptoms. A kind from edges now needs two edges and more than half the weight.
- **Question words are not matched as names in text** (take, use, keep, find and the rest of `QUERY_WORDS`).
- **"Prevented by" from a Prevention heading can't be a condition or symptom.** MedlinePlus's "drink fluids when
  you have diarrhea, fever or vomiting" gave "Dehydration: prevented by Diarrhea".
- **"Not with" from a heading needs a medicine at one end.** MedlinePlus's first-aid "Do not" lists gave
  "Frostbite: not with Injury, Hair, Smoke".
- **General topics are left out of Related topics** too, not only typed edges (Signs and symptoms, Death).
- **Name lookup leaves out films, songs and the like** when it finds the thing itself: "fire" finds Fire, not
  "Fire (1996 film)". This one is in the app's reader and works on the current map.

**Checked after the rebuild (2026-11-29 09:03).** 696,049 topics, 108,722 typed edges, 12,219,516 links. Take, Fire,
Bleach and Giardia have no kind now. Symptoms went from 2,477 to 1,034 (275 of them from Wikipedia, down from 588) and
Treatments from 2,181 to 911; Shivering, Oral rehydration therapy and Tourniquet kept theirs. "Dehydration: prevented
by" is now Electrolyte and Drink, and Frostbite has no "Not with". Dehydration's related topics are Cholera, Diarrhea,
Dizziness, Fatigue, Vomiting and the like. In the dev app (`bin/dev`, topic-map @ 639e0d3): status shows the map, a
topic picture 0.02 s (72 topics), the Condition and Medicine slice 0.08 s (1,058 topics), a path 0.01 s, expand 4 ms,
search by words and meaning 1.5–1.9 s.

The check then found 1,802 typed edges with a film, album or TV series at one end ("Allopurinol: interacts with
Transplant (TV series)", "Interstitial cystitis: treated by Nuts (1987 film)"): a list item's link resolved to the
media article. The build now drops an edge when either end is a media title (needs `build_graph.py load` again). A
better fix would send those to the thing itself (Organ transplantation, Nut (fruit)).

**Second rebuild (2026-11-29, 519 s, 10.6 GB peak).** 696,049 topics, 107,377 typed edges, 12,220,741 links. The edge
filter alone caught 2 of the 1,802 film edges: the rest came from NHS and MedlinePlus text, where the name matcher
took the first topic for a name and a bare title ("transplant" from "Transplant (TV series)") came before the real
one's redirect. The matcher now takes titles, then bare titles, then redirects; a film's bare title never matches;
and a bare title several articles share ("mental", "run") doesn't match unless a title or redirect claims it. Film
edges left: 0. Allopurinol's are its NHS interactions (Azathioprine, Warfarin, Furosemide...).

The same check found two more kinds of wrong target, each a few dozen edges:
- **An acronym took the plain word's name.** "Acid" and "ACID" (the database term) are one normalized name, and
  ACID came first, so "acid" in a list went to ACID (14 edges), and the same for FITS. The plain title now wins
  inside a source; this needs `build_graph.py load` again.
- **Redirects from odd titles.** A Wikipedia redirect gives "run" to Linux, so a "Run" bullet under Achilles
  tendinitis's treatment says "Linux"; "rest" goes to REST (11 edges), since Wikipedia has no plain "Rest" article.
  Not fixed.

**Third rebuild (2026-11-29, 448 s, 11.9 GB peak).** Same counts: 107,377 typed edges, film edges 0. "acid" is Acid
now (FITS stays the file format: Wikipedia has no plain "Fits"). The acronyms left in section edges are medical
(HIV/AIDS, COVID-19, CYP3A4, ALS, MDMA, SIDS). Next found: the matcher kept a name found inside a longer one, so NHS's
"antibiotics such as fusidic acid" gave Atorvastatin both Fusidic acid and Acid, "hepatitis C" gave Hepatitis too,
and "herbal medicine" gave Herbal. Text matching now keeps only the longest name at each place (needs `load`).

**Fourth rebuild (2026-11-29, 497 s, 12.5 GB peak).** 102,767 typed edges (from 107,377), 11,851,505 mentions kept
(from 11,889,824), section matches 347,074 (from 456,754). For Atorvastatin, Ibuprofen, Paracetamol and Dehydration,
10 of 204 edges went: Acid, Herbal, Hepatitis and Blood pressure (inside "high blood pressure"), Supplement
(publishing), Electrolyte, and Pseudoephedrine. The last came from MedlinePlus's "Dayquil (containing
Acetaminophen, Dextromethorphan, Pseudoephedrine)": matching ignored commas, so "acetaminophen, dextromethorphan"
read as the Acetaminophen/dextromethorphan product and hid the single medicines. Names no longer match across a comma
or semicolon (needs `load`).

**Fifth rebuild (2026-11-29, 607 s, 11.2 GB peak).** 696,049 topics, 102,782 typed edges, 12,221,013 links; film
edges 0. Pseudoephedrine is back for Ibuprofen and Paracetamol, and nothing else in the 204-edge sample changed.
Kinds: Condition 9,959, Symptom 908, Treatment 899, Medicine 12,193, Plant 17,353. The text pass took 147 s and
mentions 220 s (81–110 s and 151–162 s before), so splitting at commas costs about a minute. The peak memory of the
five loads (10.5, 10.6, 11.9, 12.5, 11.2 GB) goes up and down with the Mac's state, not the code.

**Sixth rebuild (2026-11-29, 514 s, 13.2 GB peak).** 696,049 topics, 102,581 typed edges, 12,221,100 links. Two new
rules. Redirect titles that aren't plain names (".run" to Linux, "Drink!", "ReST", "HeAT") are no longer names. An
acronym (a name whose every spelling is in capitals: REST, FAST, FITS, NSAID) is matched only where the text writes it
with two capitals or more, so "Rest" and "Fits" in a list no longer count, while "NSAIDs", "hCG" and "HIV/AIDS" do.
Against the fifth map, 208 edges went and 7 came. The ones that went are REST (11), FAST (27), FITS, DIC
Entertainment, Flower Boy, Study of Transition, Outcomes, and Gender, band and TV-station names, and "1" to "5" as
symptoms of schizophrenia. Only five "treated by hCG" edges were real, and two of those (molar pregnancy, teratoma)
read a marker as a treatment. The first try flagged "diarrhoea" as an acronym because "DIARRHOEA" is also a redirect,
and lost 66 Diarrhea and 49 NSAID edges; a name is an acronym now only if none of its spellings is a plain word.

**Seventh rebuild (2026-11-29, 552 s, 10.6 GB peak).** 102,565 typed edges. Counting words (one, two, four, third,
both, dozen…) and topics that are numbers ("1", "50 (number)") are no longer names in text, so "one or more hard
lumps" in MedlinePlus's Symptoms list is no longer a symptom called 1. Against the sixth map, 16 edges went and none
came. All 16 came from counting words: "1" and "2", 5Star, Four (New Zealand
TV channel), Three (TV channel) and Third (curling). The first try left out only the number topics, and "one" then
went to OnePlus.

Still there: "advil" finds WikiMed's Advil, a real article about the brand (it links to Ibuprofen), not a wrong match.
The Dayquil ingredient list no longer gives an edge. The one Paracetamol–Pseudoephedrine edge left comes from NHS's
"Taking pseudoephedrine with painkillers", a real warning. Giardia (the organism) gets "Symptom of Giardiasis" from
MedlinePlus's Symptoms section. Five "treated by hCG" edges went in the sixth rebuild, two of them wrong.

**Measured on this Mac, on the medical build.** The build covered WikiMed, NHS medicines, MedlinePlus, WikEM and
Outdoors Stack Exchange (`build_graph.py load --only wikimed,nhs-medicines,medlineplus,wikem,se-outdoors`).

| | |
|---|---|
| Build | about 48 s, 2.8 GB peak |
| Size | 126,814 topics, 102,390 typed edges, 859,395 links |
| Opening in the app | 0.4 s; `check` alone peaks at 128 MB RSS |
| `explore_topic` | under 0.07 s warm; a path through Relate about 6 ms |
| Topic map pictures | 0.01–0.1 s to build; a slice of 1,200 edges draws in about a second |

**Quality notes.**
- Ibuprofen and warfarin now connect directly. This needed the NHS headings that name the drug, and the rest of a
  bullet line scanned after the first match.
- Cleaned up on 2026-11-29, with no model:
  - **General topics are left out of typed edges.** `graph_schema.GENERIC_TOPICS` holds 20 names, such as Death,
    Heart rate, Drug and Endocrine system.
  - **List items that say a thing is missing are skipped** ("Impaired shivering", "No shivering").
  - **Topics with no kind from their own page take the kind most of their edges imply**, weighted, instead of the
    kind from the first edge seen.
  - **`SAME_TOPIC` joins titles no redirect joins**: Giardia infection is now Giardiasis.
- Noise that remains:
  - "Sugar" under Hypothermia's Treated by. WikiMed's infobox does say "Medication: Sugar".
  - "Ibuprofen: Symptom of Kawasaki disease" and "Prevents Peptic ulcer disease". These are section matches on
    other articles.
- Name lookup drops question words (`graph_schema.QUERY_WORDS`). Failing that, it tries the longest run of the
  question's words that is a topic name:
  - "how to start a fire" finds Fire.
  - "can I take advil with warfarin" finds Ibuprofen and Warfarin.

**Not done yet.**
- The full build with the Wikipedia walk: `.venv/bin/python library/build_graph.py all`. It takes about an hour,
  and its RAM at full size is not yet measured.
- The retrieval and end-to-end evals (Phase 5), which decide whether small models get `explore_topic` or only the
  topics line.
- Windows: the topic map needs numpy, which the Windows app doesn't ship yet.
- Packs (Phase 6).

**Fixed after a review of all the changes (2026-11-29).**
- **A name can't run script in the picture any more.** neo4j-viz writes the nodes into a `<script>` without escaping
  `</script>`, so a topic name or heading from a pack or someone's own files could have run script with the app's
  token. `graph_viz` now gives it JSON with `<`, `>` and `&` escaped.
- **A short or empty graph file reads as "mismatch"** instead of breaking `/api/topic` and the map page. Closing a
  graph now lets go of its files and waits for the Relate thread.
- **Expanding a node sends the topics already on screen**, so lines to them come back and the clicked topic keeps its
  look. An unknown id gets a 404.
- **When Ollama is too slow to embed a query, searches skip search by meaning for a minute**, instead of each
  waiting 10 s. The status reads "slow".
- **The dev app gets numpy, neo4j-viz and Relate**, so the new features can be tried in it.
- **The build reads each article's real passage ids** instead of counting from the first one.
- `cloud_embed.py` works with torch older than 2.1.
- **A map is matched to its library by a fingerprint too**, not only the passage count, max id and version.
  `graph_schema.fingerprint` hashes 256 passages spread over the ids, with their place in the text files and their
  article's title (about 50 ms on the full library). A library rebuilt to the same counts with different text then
  turns the old map off. Maps built before this have no fingerprint and still open.

**Found on the way, and fixed.** `search.read()` and `document()` looked up `WHERE doc_id=?`, and
`passages.doc_id` has no index, so each call cost about 0.35 s on the full library. They now walk the run of
passage ids around the one asked for, which works because the builders write an article's passages one after
another. That takes about 2 ms, with the same passages, and needs no index or change to existing libraries.
