"""Prototype: does adding vector search to the keyword search find better articles? A test, not the app's search.

    .venv/bin/python library/semantic_test.py embed      # embed the test sources (resumable; adds new sources)
    .venv/bin/python library/semantic_test.py queries    # ask the chat model for its search_library queries
    .venv/bin/python library/semantic_test.py eval       # compare keyword, vector and hybrid on the questions

embed reads passages of the test sources from library.noindex/index.sqlite (read-only) and stores their vectors in
embeddings.noindex/test/ (ids.u32, vectors.f32, meta.json). Re-running embeds only passages it doesn't have yet, so
adding a source to SOURCES costs only that source.
queries gives the chat model each natural question with the app's system prompt and tools, and saves the
search_library queries it writes (queries.json). Those are what the app's keyword search actually receives.
eval runs the questions in semantic_questions.json two ways, as the app would route them: the person's own words
(vector-weighted hybrid) and the model's queries plus terse keyword queries (keyword-weighted hybrid). For each it
compares keyword search alone (the app today), vector search alone at several sizes, and fusions at several
weights, plus a "two sections" split (4 keyword hits, then 4 vector hits). It scores by answer key (an article title
matching the question's regex) and then by the chat model judging each passage shown (resumable, cached in
judged.json; --no-judge skips it), and writes every result list to report.md.
eval --doc-vectors DIR scores other document vectors (cloud_embed.py's) with the same queries, next to --out's.
Needs numpy (eval only): .venv/bin/pip install numpy
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
import urllib.request
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from search import AUTHORITY, query_words  # noqa: E402

HOST = "http://" + os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").removeprefix("http://")
DB = os.path.join(HERE, "..", "library.noindex", "index.sqlite")
OUT = os.path.join(HERE, "..", "embeddings.noindex", "test")
SOURCES = ["wikem", "medlineplus", "ready-gov", "first-aid-guides", "survival-manuals", "medical-library",
           "cdc-travel", "water", "food-prep", "knots", "post-disaster", "military-medicine", "nhs-medicines",
           "usda-canning",
           # outdoors, gardening, radio and off-grid power, for the non-medical questions (~145k passages)
           "se-outdoors", "se-gardening", "se-ham", "wikiciv", "energypedia"]
DOC_PROMPT = "title: {title} | text: {text}"       # EmbeddingGemma's prompts for retrieval
QUERY_PROMPT = "task: search result | query: {q}"
QUESTIONS = json.load(open(os.path.join(HERE, "semantic_questions.json")))["questions"]
CHAT_MODEL = "inkling-2-mini:latest"


def ollama(path, body, timeout=600):
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(5)
    raise AssertionError("unreachable")


def ollama_embed(model, texts):
    return ollama("/api/embed", {"model": model, "input": texts})["embeddings"]


def connect():
    return sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)


def test_passages(db):
    marks = ",".join("?" * len(SOURCES))
    return db.execute(
        "SELECT p.id, d.title, f.path, p.offset, p.length FROM passages p JOIN docs d ON d.id = p.doc_id "
        f"JOIN sources s ON s.id = d.source_id JOIN files f ON f.id = d.file_id WHERE s.key IN ({marks}) "
        "ORDER BY p.id", SOURCES).fetchall()


def embed(a):
    os.makedirs(a.out, exist_ok=True)
    rows = test_passages(connect())[:a.limit or None]
    ids_path, vec_path, meta_path = (os.path.join(a.out, n) for n in ("ids.u32", "vectors.f32", "meta.json"))
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        if meta["model"] != a.model:
            sys.exit(f"{a.out} holds {meta['model']} vectors; delete it or pass --out to start over with {a.model}")
        dims = meta["dims"]
        rows_done = min(os.path.getsize(ids_path) // 4, os.path.getsize(vec_path) // (4 * dims))
        for path, size in ((ids_path, rows_done * 4), (vec_path, rows_done * 4 * dims)):
            with open(path, "r+b") as f:  # drop a half-written batch
                f.truncate(size)
        have = set(array("I", open(ids_path, "rb").read()))
    else:
        dims = len(ollama_embed(a.model, ["test"])[0])
        meta = {"model": a.model, "dims": dims, "doc_prompt": DOC_PROMPT, "query_prompt": QUERY_PROMPT}
        open(ids_path, "wb").close()
        open(vec_path, "wb").close()
        have = set()
    meta["sources"] = sorted(set(meta.get("sources", [])) | set(SOURCES))
    json.dump(meta, open(meta_path, "w"), indent=1)
    todo = [r for r in rows if r[0] not in have]
    print(f"{len(rows):,} passages from {len(SOURCES)} sources; {len(rows) - len(todo):,} already embedded",
          flush=True)
    text_dir = os.path.join(os.path.dirname(os.path.abspath(DB)), "text")
    handles = {}

    def text(row):
        _, title, path, offset, length = row
        if path not in handles:
            handles[path] = open(os.path.join(text_dir, path), "rb")
        f = handles[path]
        f.seek(offset)
        return DOC_PROMPT.format(title=title or "none", text=f.read(length).decode("utf-8", "replace"))

    start, step = time.monotonic(), a.batch * a.parallel * 8
    with concurrent.futures.ThreadPoolExecutor(a.parallel) as pool, \
            open(ids_path, "ab") as ids_f, open(vec_path, "ab") as vec_f:
        for i in range(0, len(todo), step):
            chunk = todo[i:i + step]
            batches = [chunk[j:j + a.batch] for j in range(0, len(chunk), a.batch)]
            texts = [[text(r) for r in b] for b in batches]
            for b, vecs in zip(batches, pool.map(lambda t: ollama_embed(a.model, t), texts)):
                array("I", [r[0] for r in b]).tofile(ids_f)
                array("f", [x for v in vecs for x in v]).tofile(vec_f)
            ids_f.flush()
            vec_f.flush()
            n = i + len(chunk)
            rate = n / (time.monotonic() - start)
            print(f"    {len(rows) - len(todo) + n:>9,} / {len(rows):,}  {rate:5.1f}/s  "
                  f"about {(len(todo) - n) / rate / 60:.0f} min left", flush=True)
    print(f"done: {os.path.normpath(a.out)}")


def queries(a):
    """The search_library queries the chat model writes for each natural question, given the app's own prompt."""
    sys.path.insert(0, os.path.dirname(HERE))
    import core

    class Labels:
        def labels(self):
            return [r[0] for r in connect().execute("SELECT label FROM sources WHERE done=1 ORDER BY docs DESC")]

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "queries.json")
    saved = json.load(open(path)) if os.path.exists(path) else {}
    if saved.get("model") != a.chat_model:
        saved = {"model": a.chat_model, "queries": {}}
    caps = core.capabilities(a.chat_model)
    if not caps:
        sys.exit(f"{a.chat_model} is not in Ollama. Pass --chat-model, or run: ollama pull {a.chat_model}")
    think = core.think_setting(a.chat_model, caps, "off")
    system = core.system_prompt(Labels())
    natural = [q["q"] for q in QUESTIONS if q["kind"] == "natural"][:a.limit or None]
    for n, question in enumerate(natural, 1):
        if question in saved["queries"]:
            continue
        body = {"model": a.chat_model, "stream": False, "tools": core.TOOLS,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
                "options": {**core.SAMPLING.get(core.family(a.chat_model), {}), "seed": 1, "num_predict": 2048}}
        if think is not None:
            body["think"] = think
        msg = ollama("/api/chat", body)["message"]
        found = [c["function"]["arguments"].get("query", "") for c in msg.get("tool_calls") or []
                 if c["function"]["name"] == "search_library"]
        if not found:  # a call written out as text
            found = re.findall(r'"query"\s*:\s*"([^"]+)"', msg.get("content") or "")
        saved["queries"][question] = [q for q in found if q.strip()]
        print(f"{n:>3}/{len(natural)}  {question[:60]:<60} -> {saved['queries'][question] or '(no search)'}",
              flush=True)
        json.dump(saved, open(path, "w"), indent=1)
    print(f"done: {os.path.normpath(path)}")


class Keyword:
    """The app's keyword search (library/search.py) over an FTS index of just the embedded passages, built the
    way build_library.py builds the real one. Filtering the 18M-passage index to these sources is far too slow."""

    def __init__(self, out, ids, info):
        path = os.path.join(out, "keyword.sqlite")
        self.db = sqlite3.connect(path)
        self.info = info
        # Keyed on the passage ids, not their count: a rebuilt source gets new ids, often as many as before.
        stamp = hashlib.blake2b(ids.tobytes(), digest_size=16).hexdigest()
        have = self.db.execute("SELECT COUNT(*) FROM sqlite_master WHERE name='meta'").fetchone()[0] and \
            self.db.execute("SELECT value FROM meta WHERE key='ids'").fetchone()
        if have and have[0] == stamp:
            return
        print(f"building a keyword index of the {len(ids):,} passages (once) ...", flush=True)
        self.db.executescript("DROP TABLE IF EXISTS fts; DROP TABLE IF EXISTS meta;"
                              "CREATE VIRTUAL TABLE fts USING fts5(title, body, content='', "
                              "tokenize='porter unicode61 remove_diacritics 2');"
                              "CREATE TABLE meta(key TEXT PRIMARY KEY, value)")
        text_dir = os.path.join(os.path.dirname(os.path.abspath(DB)), "text")
        src = connect()
        wanted = set(int(i) for i in ids)
        handles = {}
        for pid, title, path_, offset, length in test_passages(src):
            if pid not in wanted:
                continue
            if path_ not in handles:
                handles[path_] = open(os.path.join(text_dir, path_), "rb")
            f = handles[path_]
            f.seek(offset)
            self.db.execute("INSERT INTO fts(rowid, title, body) VALUES(?,?,?)",
                            (pid, title, f.read(length).decode("utf-8", "replace")))
        self.db.execute("INSERT INTO meta VALUES('ids', ?)", (stamp,))
        self.db.commit()

    def search(self, query, n):
        """(results, all_words): all_words is False when it fell back to matching any word."""
        words = query_words(query)
        terms = ['"' + w.replace('"', "") + '"' for w in words]
        hits, joiner = [], " "
        for joiner in (" ", " OR "):
            hits = self.db.execute(
                "SELECT rowid, rank FROM fts WHERE fts MATCH ? AND rank MATCH 'bm25(4.0, 1.0)' "
                "ORDER BY rank LIMIT 300", (joiner.join(terms),)).fetchall() if terms else []
            if len(hits) >= 3 or len(words) == 1:
                break
        hits.sort(key=lambda h: h[1] * AUTHORITY.get(self.info[h[0]][2], 1.0))
        return first_per_doc(((pid, self.info[pid][0]) for pid, _ in hits), n), bool(terms) and joiner == " "


def fuse(lists, weights, k=60):
    fused = {}
    for lst, w in zip(lists, weights):
        for rank, (pid, doc) in enumerate(lst):
            total, best = fused.get(doc, (0.0, pid))
            fused[doc] = (total + w / (k + rank), best)
    return [(p, d) for d, (_, p) in sorted(fused.items(), key=lambda x: -x[1][0])][:50]


def first_per_doc(pairs, n):
    out, seen = [], set()
    for pid, doc in pairs:
        if doc not in seen:
            seen.add(doc)
            out.append((pid, doc))
            if len(out) == n:
                break
    return out


# Fusions tried: (keyword weight, vector weight), or "adaptive" = (2, 1) when every keyword matched, else (1, 2).
WEIGHTS = [(1, 1), (2, 1), (3, 1), (1, 2), (1, 3), "adaptive"]
SPLIT = "split: 4 keyword + 4 vector"  # two sections, as the model would see them: keyword hits, then meaning hits
# Methods the judge scores (the others are scored by answer key only), and how many results the model sees.
JUDGED = ["keyword (today)", "vector 256d int8", "vector 256d 1-bit + int8", "hybrid 1:1", "hybrid 1:2", SPLIT]
SHOWN = 8  # search_library returns 8 results
# Sources that a bigger one copies whole (as library/build_library.py's SUPERSETS): the copies are left out.
SUPERSETS = {"post-disaster": ("medical-library", "water", "food-prep", "knots")}
JUDGE_PROMPT = """Someone asked: {q}

A passage from an offline reference library:
Title: {title}
{text}

Does this passage give information that helps answer what they asked (what to do, whether it is safe, how to do it)? A passage that only mentions the topic in passing, or is about something else, does not. Reply with one word: yes or no."""


class Judge:
    """The chat model reads each passage a method returned and says whether it helps answer the question. Title
    keys can't credit a long manual (its title never says "seizure") or a Q&A thread worded differently."""

    def __init__(self, out, model, passage_text, reasoning):
        sys.path.insert(0, os.path.dirname(HERE))
        import core
        self.core, self.model, self.text = core, model, passage_text
        # Room for the thinking plus the one-word answer (Ollama counts both); an answer cut off counts as "no".
        self.limit = max(core.REASONING_LIMITS.get(reasoning, 0), 400) + 100
        self.path = os.path.join(out, f"judged-{reasoning}.json")  # one file per setting, so verdicts never mix
        saved = json.load(open(self.path)) if os.path.exists(self.path) else {}
        self.verdicts = saved.get("verdicts", {}) if saved.get("model") == model and \
            saved.get("prompt") == JUDGE_PROMPT else {}
        caps = core.capabilities(model)
        if not caps:
            sys.exit(f"{model} is not in Ollama. Pass --chat-model, or --no-judge to score by answer key only")
        self.think = core.think_setting(model, caps, reasoning)

    @staticmethod
    def key(question, pid):
        return f"{pid}\t{question}"

    def ask(self, question, pid, title):
        body = {"model": self.model, "stream": False, "keep_alive": "15m",
                "messages": [{"role": "user", "content": JUDGE_PROMPT.format(
                    q=question, title=title or "none", text=self.text(pid)[:2500])}],
                "options": {"temperature": 0, "seed": 1, "num_predict": self.limit}}
        if self.think is not None:
            body["think"] = self.think
        answer = (ollama("/api/chat", body)["message"].get("content") or "").strip().lower()
        return answer.lstrip("*\"' ").startswith("yes")

    def run(self, pairs, parallel):
        todo = sorted({p for p in pairs if self.key(p[0], p[1]) not in self.verdicts})
        if not todo:
            return
        print(f"judging {len(todo):,} passages with {self.model} ({len(self.verdicts):,} already judged; "
              "resumable) ...", flush=True)
        start, failed = time.monotonic(), 0
        # Not a with-block: leaving one waits for every queued call, so an error or Ctrl-C would sit unseen for hours.
        pool = concurrent.futures.ThreadPoolExecutor(parallel)
        try:
            futures = {pool.submit(self.ask, *p): p for p in todo}
            for n, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                q, pid, _ = futures[fut]
                try:
                    self.verdicts[self.key(q, pid)] = fut.result()
                except Exception as e:  # left unjudged, so the next run asks again
                    failed += 1
                    if failed <= 3:
                        print(f"    judging passage {pid} failed: {e!r}", flush=True)
                if n % 50 == 0 or n == len(todo):
                    rate = n / (time.monotonic() - start)
                    print(f"    {n:>6,} / {len(todo):,}  {rate:4.1f}/s  about {(len(todo) - n) / rate / 60:.0f} min left"
                          + (f"  ({failed} failed)" if failed else ""), flush=True)
                    self.save()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            self.save()
        if failed:
            sys.exit(f"{failed} passages could not be judged (was the library rebuilt during the run?). "
                     "Run eval again: it asks only about those.")

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"model": self.model, "prompt": JUDGE_PROMPT, "verdicts": self.verdicts}, f)
        os.replace(tmp, self.path)

    def __call__(self, question, pid):
        return self.verdicts.get(self.key(question, pid))


def evaluate(a):
    import numpy as np
    meta = json.load(open(os.path.join(a.out, "meta.json")))
    ids = np.fromfile(os.path.join(a.out, "ids.u32"), dtype=np.uint32)
    full = np.fromfile(os.path.join(a.out, "vectors.f32"), dtype=np.float32)[:len(ids) * meta["dims"]]
    full = full.reshape(len(ids), meta["dims"])
    db = connect()
    info, loc = {}, {}
    for pid, doc, title, key, path, offset, length in db.execute(
            "SELECT p.id, p.doc_id, d.title, s.key, f.path, p.offset, p.length FROM passages p "
            "JOIN docs d ON d.id = p.doc_id JOIN sources s ON s.id = d.source_id JOIN files f ON f.id = d.file_id "
            "WHERE s.key IN (%s)" % ",".join("?" * len(SOURCES)), SOURCES):
        info[pid] = (doc, title, key)
        loc[pid] = (path, offset, length)
    for big, parts in SUPERSETS.items():  # a library built before the SUPERSETS fix still has the copies
        copied = {t for _, t, k in info.values() if k in parts}
        info = {pid: v for pid, v in info.items() if not (v[2] == big and v[1] in copied)}
    embedded = set(info[int(i)][2] for i in ids if int(i) in info)
    missing = [s for s in SOURCES if s not in embedded]
    if missing:
        print(f"not embedded yet: {', '.join(missing)} (run embed); scoring only what is", flush=True)
    keep = np.array([int(i) in info for i in ids])
    ids, full = ids[keep], full[keep]

    def unit(m):
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    cloud = None  # other document vectors (--doc-vectors), in the same order as ids
    if a.doc_vectors:
        cmeta = json.load(open(os.path.join(a.doc_vectors, "meta.json")))
        cids = np.fromfile(os.path.join(a.doc_vectors, "ids.u32"), dtype=np.uint32)
        cvec = np.fromfile(os.path.join(a.doc_vectors, "vectors.f16"), dtype=np.float16)
        cvec = cvec.reshape(len(cids), cmeta["dims"])
        order = np.argsort(cids)
        pos = np.minimum(np.searchsorted(cids[order], ids), len(cids) - 1)
        found = cids[order][pos] == ids
        if not found.all():
            print(f"{int((~found).sum()):,} passages have no vector in {a.doc_vectors}; scoring the "
                  f"{int(found.sum()):,} that do", flush=True)
        ids, full = ids[found], full[found]
        cloud = cvec[order[pos[found]]].astype(np.float32)
        d = min(cloud.shape[1], full.shape[1])
        cos = (unit(full[:, :d]) * unit(cloud[:, :d])).sum(1)
        print(f"{cmeta.get('model')} ({cmeta.get('runtime')}) vs {meta['model']}, {d} numbers: cosine median "
              f"{np.nanmedian(cos):.4f}, 1st percentile {np.nanpercentile(cos, 1):.4f}, lowest {np.nanmin(cos):.4f}; "
              f"passages with NaN: {int(np.isnan(cloud).any(axis=1).sum())}", flush=True)
    info = {pid: v for pid, v in info.items() if v[2] in embedded}
    doc_of = np.array([info[int(i)][0] for i in ids])
    print(f"{len(ids):,} embedded passages ({meta['model']}, {meta['dims']} dims)", flush=True)
    text_dir = os.path.join(os.path.dirname(os.path.abspath(DB)), "text")

    def passage_text(pid):
        path, offset, length = loc[pid]
        with open(os.path.join(text_dir, path), "rb") as f:
            f.seek(offset)
            return f.read(length).decode("utf-8", "replace")

    def make_variants(full):
        v256 = unit(full[:, :256])
        q8 = np.round(v256 * 127).astype(np.int8)
        q8f = q8.astype(np.float32)  # int8 values; float matmul is faster than numpy integer matmul
        q8_128 = np.round(unit(full[:, :128]) * 127).astype(np.float32)
        bits = np.packbits(v256 > 0, axis=1)
        variants = {}
        if full.shape[1] >= 768:
            v768 = unit(full)
            variants["vector 768d float"] = lambda q: v768 @ q
        variants["vector 256d int8"] = lambda q: q8f @ np.round(unit(q[None, :256])[0] * 127)
        variants["vector 128d int8"] = lambda q: q8_128 @ np.round(unit(q[None, :128])[0] * 127)

        def binary(q):  # 1 bit per number to find 400 candidates, then int8 to order them
            qb = np.packbits(unit(q[None, :256])[0] > 0)
            cand = np.argpartition(np.bitwise_count(bits ^ qb).sum(axis=1), 400)[:400]
            scores = np.full(len(ids), -1 << 30, dtype=np.int64)
            scores[cand] = q8[cand].astype(np.int32) @ np.round(unit(q[None, :256])[0] * 127).astype(np.int32)
            return scores
        variants["vector 256d 1-bit + int8"] = binary
        return variants

    def vector(fn, q, n):
        scores = fn(q)
        top = np.argpartition(-scores, 300)[:300]
        top = top[np.argsort(-scores[top])]
        return first_per_doc(((int(ids[i]), int(doc_of[i])) for i in top), n)

    # The two routes the app would use. "question": the person's own words, as core.py passes them to
    # library.search() for the excerpts. "query": what search_library receives, the model's queries (from
    # queries.json) and the hand-written keyword-style ones.
    qpath = os.path.join(a.out, "queries.json")
    model_q = json.load(open(qpath))["queries"] if os.path.exists(qpath) else {}
    routes = {"question": [], "query": []}
    for q in QUESTIONS:
        if q["kind"] == "natural":
            routes["question"].append((q["q"], q["key"], q["q"]))
            for mq in model_q.get(q["q"], [])[:1]:  # its first query; later ones follow a first miss
                routes["query"].append((mq, q["key"], q["q"]))
        else:
            routes["query"].append((q["q"], q["key"], q["q"]))
    if not model_q:
        print("no queries.json yet (run: semantic_test.py queries); the query route has only the hand-written "
              "keyword-style queries", flush=True)

    keyword = Keyword(a.out, ids, info)
    texts = sorted(set(t for r in routes.values() for t, _, _ in r))
    qvec = dict(zip(texts, np.array(ollama_embed(meta["model"], [QUERY_PROMPT.format(q=t) for t in texts]),
                                    dtype=np.float32)))
    fusions = [f"hybrid {w if isinstance(w, str) else '%d:%d' % w}" for w in WEIGHTS]

    def build(variants):
        timing = {m: 0.0 for m in ["keyword (today)", *variants]}
        cases = {route: [] for route in routes}  # (text, pattern, origin, {method: results})
        for route, items in routes.items():
            for text, pattern, origin in items:
                lists = {}
                t = time.monotonic()
                lists["keyword (today)"], all_words = keyword.search(text, 50)
                timing["keyword (today)"] += time.monotonic() - t
                for name, fn in variants.items():
                    t = time.monotonic()
                    lists[name] = vector(fn, qvec[text], 50)
                    timing[name] += time.monotonic() - t
                kw, vec = lists["keyword (today)"], lists["vector 256d int8"]
                for w, name in zip(WEIGHTS, fusions):
                    lists[name] = fuse((kw, vec), ((2, 1) if all_words else (1, 2)) if w == "adaptive" else w)
                half = SHOWN // 2
                lists[SPLIT] = first_per_doc(kw[:half] + vec + kw[half:], SHOWN)  # meaning hits fill the 2nd half
                cases[route].append((text, pattern, origin, lists))
        return cases, timing

    # With --doc-vectors the tables score those vectors, and a last table compares them with --out's.
    variants = make_variants(cloud if cloud is not None else full)
    cases, timing = build(variants)
    mac_cases = build(make_variants(full))[0] if cloud is not None else None
    methods = ["keyword (today)"] + list(variants) + fusions + [SPLIT]

    judge = None
    if not a.no_judge:
        judge = Judge(a.out, a.chat_model, passage_text, a.judge_reasoning)
        judge.run([(origin, pid, info[pid][1]) for built in (cases, mac_cases or {}) for cs in built.values()
                   for _, _, origin, lists in cs for m in JUDGED for pid, _ in lists[m][:SHOWN]], a.parallel)

    def by_key(pattern):
        good = re.compile(pattern, re.I)
        return lambda _origin, pid: bool(good.search(info[pid][1] or ""))

    def by_judge(pattern):
        key, j = by_key(pattern), judge
        assert j is not None
        return lambda origin, pid: key(origin, pid) or bool(j(origin, pid))

    def rank(lst, ok, origin, depth):
        return next((i + 1 for i, (pid, _) in enumerate(lst[:depth]) if ok(origin, pid)), None)

    def rr(r):
        return 1 / r if r else 0.0

    def compare(rs, base):
        """MRR change against keyword, its 95% margin (paired), and how many questions got better / worse."""
        n = len(rs)
        diffs = [rr(r) - rr(b) for r, b in zip(rs, base)]
        mean = sum(diffs) / n
        sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / max(n - 1, 1))
        return f"{mean:+.2f} ±{1.96 * sd / math.sqrt(n):.2f}  {sum(d > 0 for d in diffs):>3}↑ {sum(d < 0 for d in diffs):>3}↓"

    def table(title, graded, names, depth, shown_col):
        print(f"\n{title}")
        for route, cs in cases.items():
            print(f"  route '{route}': {len(cs)} "
                  + ("of the person's own questions" if route == "question" else "queries (model's + hand-written)"))
            print(f"    {'':<28} {'top 5':>9} {'MRR':>5}" + (f" {'in ' + str(SHOWN):>9}" if shown_col else "")
                  + "   vs keyword: MRR change, questions better/worse")
            ranks = {m: [rank(lists[m], graded(pattern), origin, depth) for _, pattern, origin, lists in cs]
                     for m in names}
            for m in names:
                rs = ranks[m]
                n = len(rs)
                line = f"    {m:<28} {sum(1 for r in rs if r and r <= 5):>4}/{n:<4} {sum(map(rr, rs)) / n:5.2f}"
                if shown_col:
                    found = sum(1 for _, pattern, origin, lists in cs
                                if rank(lists[m], graded(pattern), origin, SHOWN))
                    line += f" {found:>4}/{n:<4}"
                if m != "keyword (today)":
                    line += "   " + compare(rs, ranks["keyword (today)"])
                print(line)

    table("Scored by answer key (article title), as before; MRR over the top 10:", by_key,
          [m for m in methods if m != SPLIT], 10, False)
    if judge:
        table(f"Scored by answer key or {a.chat_model}'s reading of the passage (reasoning {a.judge_reasoning}); "
              "MRR over the top 5; "
              f"in {SHOWN} = an answer among the {SHOWN} results search_library shows the model:",
              by_judge, JUDGED, 5, True)
        agree = [judge(origin, pid) for cs in cases.values() for _, pattern, origin, lists in cs
                 for m in JUDGED for pid, _ in lists[m][:SHOWN] if by_key(pattern)(origin, pid)]
        agree = [v for v in agree if v is not None]
        if agree:
            print(f"\njudge check: of {len(agree):,} results whose title matched the answer key, the judge said yes "
                  f"to {sum(agree) / len(agree):.0%} (a judge saying no to many good titles is too strict)")
    if mac_cases is not None:
        graded, depth = (by_judge, 5) if judge else (by_key, 10)
        print(f"\n{a.doc_vectors} vs {os.path.normpath(a.out)}: the same queries and keyword search, paired; MRR over "
              f"the top {depth}, scored by answer key" + (" or the judge" if judge else "")
              + ". Go: no change whose ± margin excludes 0 on the minus side.")
        for route, cs in cases.items():
            print(f"  route '{route}'")
            print(f"    {'':<28} {'Mac MRR':>7} {'cloud':>6}   cloud − Mac, questions better/worse")
            for m in methods[1:]:
                rs = [rank(lists[m], graded(p), o, depth) for _, p, o, lists in cs]
                base = [rank(lists[m], graded(p), o, depth) for _, p, o, lists in mac_cases[route]]
                print(f"    {m:<28} {sum(map(rr, base)) / len(cs):7.2f} {sum(map(rr, rs)) / len(cs):6.2f}   "
                      + compare(rs, base))
    total = sum(len(r) for r in routes.values())
    print("\nms per query: " + ", ".join(f"{m} {timing[m] / total * 1000:.0f}" for m in ["keyword (today)", *variants]))
    print("(A change whose ± margin is larger than the change itself is noise. Hybrid time = keyword + vector +\n"
          " one embedding call.)")

    report = ["# Keyword vs vector vs hybrid search\n", f"{len(ids):,} passages from {', '.join(sorted(embedded))}; "
              f"{meta['model']}. Hybrids fuse keyword with 256d int8 vectors; k:v = keyword weight : vector weight. "
              "A title in **bold** matched the answer key; ✓ / ✗ = the judge's verdict on the passage.\n"]
    for route, cs in cases.items():
        report.append(f"\n# Route: {route}\n")
        for text, pattern, origin, lists in cs:
            good = re.compile(pattern, re.I)
            report.append(f"\n## {text}\n\n" + (f"For: {origin}\n\n" if origin != text else "") +
                          f"Answer key: `{pattern}`\n")
            for m in methods:
                r = rank(lists[m], by_key(pattern), origin, 10)
                shown = []
                for pid, _ in lists[m][:5]:
                    title = info[pid][1] or ""
                    v = judge(origin, pid) if judge else None
                    shown.append(("**%s**" % title if good.search(title) else title) + f" ({info[pid][2]})"
                                 + ("" if v is None else " ✓" if v else " ✗"))
                report.append(f"- {m} ({'rank ' + str(r) if r else 'miss'}): " + " · ".join(shown))
    path = os.path.join(a.doc_vectors or a.out, "report.md")
    with open(path, "w") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nevery result list: {os.path.normpath(path)}")
    titles = [t or "" for _, t, _ in info.values()]
    unmatched = sorted(set(q["key"] for q in QUESTIONS if not any(re.search(q["key"], t, re.I) for t in titles)))
    if unmatched:
        print("answer keys matching no title at all (fix them):", unmatched)


def main():
    ap = argparse.ArgumentParser(description="Prototype vector search on part of the library.")
    ap.add_argument("command", choices=["embed", "queries", "eval"])
    ap.add_argument("--model", default="embeddinggemma-2:270m")
    ap.add_argument("--chat-model", default=CHAT_MODEL, help="writes the queries and judges the results")
    ap.add_argument("--no-judge", action="store_true", help="eval: score by answer key only (fast)")
    ap.add_argument("--judge-reasoning", default="short", choices=["off", "short", "medium"],
                    help="eval: how long the judge may think, as the app's Reasoning setting (default short)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--doc-vectors", metavar="DIR",
                    help="eval: score these document vectors (ids.u32, vectors.f16, meta.json, as cloud_embed.py "
                         "verify writes them) against the ones in --out, with the same queries")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="embed the first N passages / ask N questions (a trial)")
    a = ap.parse_args()
    {"embed": embed, "queries": queries, "eval": evaluate}[a.command](a)


if __name__ == "__main__":  # cloud_embed.py imports SOURCES and the prompts
    main()
