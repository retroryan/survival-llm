"""Checks for search by meaning (library/vectors.py, search.py's search_both and hybrid, core.py's two sections and
/api/search), on a small made-up library with random vectors. No Ollama needed: the query's vector is stubbed.

Usage: .venv/bin/python tests/vectors_test.py
"""
import json
import os
import sqlite3
import sys
import tempfile
import threading
import urllib.request

TMP = tempfile.mkdtemp(prefix="vectors-test-")
LIB = os.path.join(TMP, "library")
os.environ.update(SURVIVAL_LLM_APP_DIR=os.path.join(TMP, "settings"), SURVIVAL_LLM_FILES=os.path.join(TMP, "files"),
                  SURVIVAL_LLM_LIBRARY=LIB, OLLAMA_HOST="127.0.0.1:9", SURVIVAL_LLM_MEANING="1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

import numpy as np  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {detail}"))
    if not ok:
        failures.append(name)


# ---------- a made-up library: 1,000 articles of one passage each, in two sources ----------

N = 1000
rng = np.random.default_rng(7)
os.makedirs(os.path.join(LIB, "text"))
db = sqlite3.connect(os.path.join(LIB, "index.sqlite"))
db.executescript("""
    CREATE TABLE sources(id INTEGER PRIMARY KEY, key TEXT UNIQUE, label TEXT, topic TEXT, origin TEXT,
                         docs INT DEFAULT 0, done INT DEFAULT 0, license TEXT);
    CREATE TABLE files(id INTEGER PRIMARY KEY, path TEXT UNIQUE);
    CREATE TABLE docs(id INTEGER PRIMARY KEY, source_id INT, title TEXT, url TEXT, file_id INT, offset INT, length INT);
    CREATE TABLE passages(id INTEGER PRIMARY KEY, doc_id INT, offset INT, length INT);
    CREATE VIRTUAL TABLE fts USING fts5(title, body, content='', contentless_delete=1,
                                        tokenize='porter unicode61 remove_diacritics 2');
""")
db.execute("INSERT INTO sources VALUES (1, 'medlineplus', 'MedlinePlus', 'medical', '', ?, 1, '')", (N // 2,))
db.execute("INSERT INTO sources VALUES (2, 'ifixit', 'iFixit', 'repair', '', ?, 1, '')", (N // 2,))
db.execute("INSERT INTO files VALUES (1, 'all.txt')")
WORDS = "water filter boil generator battery splint bandage stove radio rope tarp knot fire salt bleach".split()
pid_of = {}  # article number -> passage id (with gaps, as in a real library)
with open(os.path.join(LIB, "text", "all.txt"), "wb") as f:
    for i in range(N):
        title = f"Article {i}"
        body = f"Article {i} is about {WORDS[i % len(WORDS)]} and {WORDS[(i * 7) % len(WORDS)]} number{i}."
        head = f"{title}\n\n".encode()
        start = f.tell()
        f.write(head + body.encode() + b"\n")
        pid = 10 + i * 3
        pid_of[i] = pid
        db.execute("INSERT INTO docs VALUES (?, ?, ?, '', 1, ?, ?)",
                   (i + 1, 1 if i < N // 2 else 2, title, start, len(head) + len(body)))
        db.execute("INSERT INTO passages VALUES (?, ?, ?, ?)", (pid, i + 1, start + len(head), len(body)))
        db.execute("INSERT INTO fts(rowid, title, body) VALUES (?, ?, ?)", (pid, title, body))
db.commit()
db.close()

# what cloud_embed.py verify leaves: ids.u32, vectors.f16 (768 numbers each), meta.json
SRC = os.path.join(TMP, "verified")
os.makedirs(SRC)
full = rng.standard_normal((N, 768)).astype(np.float32)
full /= np.linalg.norm(full[:, :256], axis=1, keepdims=True)
ids = np.array([pid_of[i] for i in range(N)], np.uint32)
ids.tofile(os.path.join(SRC, "ids.u32"))
full.astype(np.float16).tofile(os.path.join(SRC, "vectors.f16"))
with open(os.path.join(SRC, "meta.json"), "w") as f:
    json.dump({"count": N, "dims": 768, "model": "embeddinggemma-2", "ids_hash": "x"}, f)

from library import search, vectors  # noqa: E402

search.use_folder(LIB)
vectors.install(SRC, LIB)
folder = vectors.folder_of(LIB)
sizes = {name: os.path.getsize(os.path.join(folder, name)) for name in ("ids.u32", "bits.u8", "int8.i8", "source.u16")}
check("install writes the four files at their sizes",
      sizes == {"ids.u32": 4 * N, "bits.u8": 32 * N, "int8.i8": 256 * N, "source.u16": 2 * N}, sizes)
meta = vectors.read_meta(LIB)
check("install's meta has the count, max id and model",
      (meta["count"], meta["max_id"], meta["ollama_model"]) == (N, pid_of[N - 1], vectors.MODEL), meta)
check("install leaves no partial folder", not os.path.exists(folder + ".partial"))

# a library whose ids differ from the vectors': refused
bad = os.path.join(TMP, "bad")
os.makedirs(bad)
(ids + 1).tofile(os.path.join(bad, "ids.u32"))
full.astype(np.float16).tofile(os.path.join(bad, "vectors.f16"))
with open(os.path.join(bad, "meta.json"), "w") as f:
    json.dump({"count": N, "dims": 768}, f)
try:
    vectors.install(bad, LIB)
    check("install refuses vectors for other passage ids", False, "installed")
except SystemExit as e:
    check("install refuses vectors for other passage ids", "differ" in str(e) or "passages" in str(e), e)
check("a refused install leaves the installed vectors alone", vectors.read_meta(LIB)["count"] == N)

# ---------- the vector search itself ----------

unit = full[:, :256] / np.linalg.norm(full[:, :256], axis=1, keepdims=True)


def near(i, noise=0.3):
    """A query vector close to article i's."""
    q = unit[i] + noise * rng.standard_normal(256).astype(np.float32) / 16
    return q / np.linalg.norm(q)


lib = search.Library(os.path.join(LIB, "index.sqlite"))
vec, status = lib._vectors()
check("the vectors open on a matching library", vec is not None and status == "on", status)
q = near(123)
hits = vec.search(q, limit=50, candidates=N)
exact = np.sort(np.asarray(vec.int8, np.float32) @ np.round(q * 127) / 127 ** 2)[::-1][:50]
check("with every row a candidate, the scores are the exact int8 top 50 (ties in either order)",
      np.allclose([score for _, score in hits], exact, atol=1e-6), (hits[:3], exact[:3]))
check("the closest article comes first", hits[0][0] == pid_of[123], hits[:3])
few = vec.search(q, limit=5, candidates=100)
check("the 1-bit pass keeps the closest article among 100 candidates", few and few[0][0] == pid_of[123], few)
repair = vec.search(near(123), limit=20, sources={2})
check("the topic filter keeps only that source's passages",
      repair and all(p >= pid_of[N // 2] for p, _ in repair), repair[:3])

# ---------- search_both, hybrid and the fallbacks ----------

vectors.model_status = lambda max_age=60: "on"
stub = {"vec": near(321), "status": "on"}
vectors.embed_query = lambda text, timeout=30: (stub["vec"], "on") if stub["status"] == "on" else (None, stub["status"])

both = lib.search_both("splint bandage", limit=8)
check("search_both finds by words and by meaning", both["meaning_status"] == "on" and both["words"] and both["meaning"],
      both["meaning_status"])
check("by meaning, the article the query is about comes first", both["meaning"][0]["id"] == pid_of[321],
      [r["title"] for r in both["meaning"][:3]])
words_titles = {r["title"] for r in both["words"]}
check("the meaning section leaves out articles already under matching words",
      not words_titles & {r["title"] for r in both["meaning"]})
check("each section has at most the limit", len(both["words"]) <= 8 and len(both["meaning"]) <= 8)
check("meaning results have the same fields as keyword ones",
      set(both["meaning"][0]) == set(both["words"][0]) == {"id", "title", "source", "official", "snippet"},
      both["meaning"][0])

stub["vec"] = near(900)
topical = lib.search_both("splint", topic="medical", limit=8)
check("a topic limits the meaning section too",
      topical["meaning"] and all(r["source"] == "MedlinePlus" for r in topical["meaning"]),
      [r["source"] for r in topical["meaning"]])

stub["vec"] = near(321)
fused = lib.hybrid("splint bandage", limit=4)
check("hybrid gives one list of the limit's length", len(fused) == 4, len(fused))
check("hybrid puts the strong meaning hit in it", any(r["id"] == pid_of[321] for r in fused),
      [r["title"] for r in fused])

stub["status"] = "ollama-off"
off = lib.search_both("splint bandage")
check("with Ollama off, keywords still work and the status says why",
      off["words"] and not off["meaning"] and off["meaning_status"] == "ollama-off", off["meaning_status"])
check("hybrid falls back to keyword results", [r["id"] for r in lib.hybrid("splint bandage")] ==
      [r["id"] for r in lib.search("splint bandage", limit=4)])
stub["status"] = "on"


def status_after(change, undo):
    vectors.forget()
    change()
    try:
        fresh = search.Library(os.path.join(LIB, "index.sqlite"))
        return fresh.search_both("splint")["meaning_status"], fresh.search("splint") != []
    finally:
        undo()
        vectors.forget()


meta_path = os.path.join(folder, "meta.json")
saved_meta = open(meta_path).read()


def write_meta(**changes):
    with open(meta_path, "w") as f:
        json.dump({**json.loads(saved_meta), **changes}, f)


def restore_meta():
    with open(meta_path, "w") as f:
        f.write(saved_meta)


real_np, real_platform = vectors.np, vectors.platform_ok
for name, change, undo, want in [
    ("no vectors folder", lambda: os.rename(folder, folder + ".away"), lambda: os.rename(folder + ".away", folder),
     "no-vectors"),
    ("vectors for another build", lambda: write_meta(count=N + 1), restore_meta, "mismatch"),
    ("a vectors file missing", lambda: os.rename(os.path.join(folder, "int8.i8"), os.path.join(folder, "x")),
     lambda: os.rename(os.path.join(folder, "x"), os.path.join(folder, "int8.i8")), "mismatch"),
    ("no numpy", lambda: setattr(vectors, "np", None), lambda: setattr(vectors, "np", real_np), "no-numpy"),
    ("not a Mac", lambda: setattr(vectors, "platform_ok", lambda: False),
     lambda: setattr(vectors, "platform_ok", real_platform), "not-mac"),
]:
    got, words_ok = status_after(change, undo)
    check(f"{name}: meaning is off ({want}) and keywords still work", got == want and words_ok, (got, words_ok))

# vectors installed while the app runs: seen without a restart
vectors.forget()
os.rename(folder, folder + ".away")
check("before an install, meaning is off", search.Library(os.path.join(LIB, "index.sqlite")).search_both("splint")[
      "meaning_status"] == "no-vectors")
os.rename(folder + ".away", folder)
check("after an install, meaning is on without restarting",
      search.Library(os.path.join(LIB, "index.sqlite")).search_both("splint")["meaning_status"] == "on")

# a failure isn't kept: a closed database (a chat still running on a swapped-out library) doesn't turn it off for good
vectors.forget()
closed = search.Library(os.path.join(LIB, "index.sqlite"))
closed.db.close()
check("a closed database reads as an error", vectors.get(LIB, closed.db)[1] == "error")
check("and the next search tries again", lib.search_both("splint")["meaning_status"] == "on")

check("an empty query gets no meaning results", lib.search_both("  ")["meaning"] == [])

slow = vectors.embed_query
search.EMBED_WAIT = 0.2
vectors.embed_query = lambda text, timeout=8: (__import__("time").sleep(1), (stub["vec"], "on"))[1]
quick = lib.search_both("splint bandage")
check("a slow embedding gives keyword results without waiting for it",
      quick["words"] and not quick["meaning"] and quick["meaning_status"] == "slow", quick["meaning_status"])
t0 = __import__("time").monotonic()
again = lib.search_both("splint bandage")
check("and the next searches skip the vector for a while instead of waiting again",
      again["meaning_status"] == "slow" and __import__("time").monotonic() - t0 < 0.15, again["meaning_status"])
vectors.embed_query, search.EMBED_WAIT, search._slow_until = slow, 10, 0.0

vectors.model_status = lambda max_age=60: "no-model"
check("meaning_status reports a missing model", lib.meaning_status() == "no-model", lib.meaning_status())
vectors.model_status = lambda max_age=60: "on"

# ---------- what the model sees (core.py) ----------

import core  # noqa: E402
from library import myfiles  # noqa: E402

target = myfiles.Combined(lib, None)  # as the app calls it
text, event = core.run_tool(target, "search_library", {"query": "splint bandage"})
check("search_library shows two headed sections", text.startswith("Matching words:\n")
      and "\n\nRelated by meaning (may not use your words):\n" in text, text[:200])
check("the search event marks each result's section and the status",
      event["meaning_status"] == "on" and {r["how"] for r in event["results"]} == {"words", "meaning"}, event)
check("8 + 8 results", sum(r["how"] == "words" for r in event["results"]) <= core.SEARCH_EACH
      and sum(r["how"] == "meaning" for r in event["results"]) == core.SEARCH_EACH, len(event["results"]))
stub["status"] = "ollama-off"
text, event = core.run_tool(target, "search_library", {"query": "splint bandage"})
check("with meaning off, the tool's output is as before (no headings)",
      not text.startswith("Matching words") and text.startswith("[id ") and "Related by meaning" not in text, text[:80])
stub["status"] = "on"

# ---------- /api/search ----------

import server  # noqa: E402

httpd = server.make_server(0)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
port = server.PORT = httpd.server_address[1]


def get(path):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"X-Token": server.TOKEN})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


vectors.forget()
reply = get("/api/search?q=splint%20bandage")
check("/api/search returns results (words), related (meaning) and the status",
      set(reply) == {"results", "related", "meaning", "why", "topics"} and reply["results"] and reply["related"]
      and reply["meaning"] == "on", {k: (v if isinstance(v, str) else len(v)) for k, v in reply.items()})
check("/api/search gives up to 15 of each", len(reply["results"]) <= 15 and len(reply["related"]) <= 15)
stub["status"] = "ollama-off"
vectors.model_status = lambda max_age=60: "ollama-off"
reply = get("/api/search?q=article")
check("with meaning off, /api/search gives 25 keyword results as before",
      len(reply["results"]) == 25 and reply["related"] == [] and reply["meaning"] == "ollama-off" and reply["why"],
      {k: (v if isinstance(v, str) else len(v)) for k, v in reply.items()})
vectors.model_status = lambda max_age=60: "on"
stub["status"] = "on"
check("vectors are part of a library folder (updates and moves)", server.only_library(LIB))
status = get("/api/status")["meaning"]
check("/api/status reports meaning search", status.get("status") == "on" and status.get("model") == vectors.MODEL,
      status)
httpd.shutdown()

print(f"{'all passed' if not failures else f'{len(failures)} failed'}")
sys.exit(1 if failures else 0)
