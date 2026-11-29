"""Search by meaning: the passage vectors cloud_embed.py made, searched with numpy. Mac only for now (the
query vectors come from Ollama's MLX build of the model, which the tests matched to the cloud's; see
SEMANTIC_SEARCH.md).

The library's vectors/ folder holds, one row per passage, in passage-id order:
  ids.u32      passage ids, ascending
  bits.u8      32 bytes: the sign of each of the 256 numbers (the fast first pass)
  int8.i8      256 bytes: the unit vector x 127, rounded (orders the first pass's candidates)
  source.u16   the passage's source id (for the topic filter)
  meta.json    the model, prompts, Ollama digest, count and max id

Usage:
  .venv/bin/python library/vectors.py install embeddings.noindex/library-971aa14f1c60 [--library DIR]
  .venv/bin/python library/vectors.py search "how do I purify water without a filter"
  .venv/bin/python library/vectors.py bench [--candidates 2000,5000,20000]

Everything here fails soft: with no vectors, no numpy or no model, search falls back to keywords only.
"""
import argparse
import json
import os
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request

MODEL = "embeddinggemma-2:270m"
MODEL_MB = 378
DIGEST = "3963be2b16735897054a438b91f1bc64bf454df624967280be2a2d41874131aa"  # the build the eval matched
QUERY_PROMPT = "task: search result | query: {q}"
DIMS = 256
CANDIDATES = int(os.environ.get("SURVIVAL_LLM_CANDIDATES", 5000))  # from the 1-bit pass; Phase 0 tunes it
CHUNK = 1 << 20  # rows per piece of the 1-bit pass (about 40 MB of scratch memory per thread)
HOST = "http://" + os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").removeprefix("http://")
FOLDER = "vectors"

# Why meaning search is off, for the app. "on" when it works.
WHY = {
    "not-mac": "Search by meaning works on Macs for now.",
    "no-numpy": "This copy of Survival LLM is missing numpy, which search by meaning needs.",
    "no-vectors": "This library has no search-by-meaning files.",
    "mismatch": "The search-by-meaning files belong to another build of this library.",
    "no-model": f"Search by meaning needs its {MODEL_MB} MB model.",
    "model-changed": "The search-by-meaning model was replaced by a different version, so it's off.",
    "ollama-off": "Search by meaning needs Ollama, which isn't running.",
    "error": "Search by meaning didn't work this time.",
    "slow": "Ollama is slow to answer, so this search used keywords only. Search by meaning will try again in a minute.",
}

try:
    import numpy as np
except ImportError:  # the app's own Python has it on a Mac; without it, keywords only
    np = None

_lock = threading.Lock()
_open = {}  # library folder -> (meta.json's (mtime, size) or None, Vectors or None, status), shared by every thread
_model = {"until": 0.0, "status": None}
MODEL_OK_FOR = 60  # seconds a model check holds; a failure is checked again sooner
FAILED_FOR = {"ollama-off": 5, "error": 15}


def platform_ok():
    return sys.platform == "darwin" or os.environ.get("SURVIVAL_LLM_MEANING") == "1"


class Vectors:
    def __init__(self, folder, meta):
        self.folder, self.meta = folder, meta
        n = meta["count"]
        self.ids = np.memmap(os.path.join(folder, "ids.u32"), np.uint32, "r", shape=(n,))
        self.bits = np.memmap(os.path.join(folder, "bits.u8"), np.uint64, "r", shape=(n, DIMS // 64))
        self.int8 = np.memmap(os.path.join(folder, "int8.i8"), np.int8, "r", shape=(n, DIMS))
        self.source = np.memmap(os.path.join(folder, "source.u16"), np.uint16, "r", shape=(n,))

    def search(self, qvec, limit=200, sources=None, candidates=None):
        """[(passage id, score)], best first: the 1-bit pass keeps the closest `candidates` rows, int8 orders them.
        sources: only passages from these source ids (the topic filter)."""
        cand = self.candidates(qvec, candidates or CANDIDATES, sources)
        if not len(cand):
            return []
        cand.sort()  # read the int8 rows in file order
        q = np.round(qvec * 127).astype(np.float32)
        scores = self.int8[cand].astype(np.float32) @ q / (127 * 127)
        best = np.argsort(-scores)[:limit]
        return [(int(self.ids[cand[i]]), float(scores[i])) for i in best]

    def candidates(self, qvec, n, sources=None):
        """Row numbers of the n rows whose sign bits differ least from the query's."""
        qbits = np.packbits(qvec > 0).view(np.uint64)
        allowed = np.array(sorted(sources), np.uint16) if sources is not None else None
        rows = len(self.ids)
        pieces = []

        def scan(start):
            part = self.bits[start:start + CHUNK]
            dist = np.bitwise_count(part ^ qbits).sum(axis=1, dtype=np.uint16)
            if allowed is not None:
                dist[~np.isin(self.source[start:start + CHUNK], allowed)] = DIMS + 1
            keep = min(n, len(dist))
            idx = np.argpartition(dist, keep - 1)[:keep] if keep < len(dist) else np.arange(len(dist))
            idx = idx[dist[idx] <= DIMS]
            return start + idx, dist[idx]

        starts = list(range(0, rows, CHUNK))
        threads = min(4, os.cpu_count() or 1, len(starts))
        if threads > 1:  # numpy lets go of the GIL inside these, so pieces run side by side
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(threads) as pool:
                pieces = list(pool.map(scan, starts))
        else:
            pieces = [scan(s) for s in starts]
        idx = np.concatenate([p[0] for p in pieces]) if pieces else np.zeros(0, np.int64)
        dist = np.concatenate([p[1] for p in pieces]) if pieces else np.zeros(0, np.uint16)
        if len(idx) > n:
            pick = np.argpartition(dist, n - 1)[:n]
            idx = idx[pick]
        return idx.astype(np.int64)


def folder_of(lib_dir):
    return os.path.join(lib_dir, FOLDER)


def read_meta(lib_dir):
    try:
        with open(os.path.join(folder_of(lib_dir), "meta.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _stamp(lib_dir):
    try:
        st = os.stat(os.path.join(folder_of(lib_dir), "meta.json"))
        return st.st_mtime_ns, st.st_size, st.st_ino
    except OSError:
        return None


def get(lib_dir, db):
    """(Vectors or None, status) for the library in lib_dir, whose index is open as db. Opened once per folder and
    shared; the library check (passage count and max id) runs on the first call, and again when meta.json changes
    (vectors installed or replaced while the app runs). An "error" isn't kept: the next search tries again."""
    stamp = _stamp(lib_dir)
    with _lock:
        if lib_dir in _open and _open[lib_dir][0] == stamp:
            return _open[lib_dir][1:]
        vec, status = _load(lib_dir, db)
        if status != "error":
            _open[lib_dir] = (stamp, vec, status)
        return vec, status


def checked(lib_dir):
    """Whether get() has looked at this library yet (it takes a few seconds the first time)."""
    return lib_dir in _open


def _load(lib_dir, db):
    if not platform_ok():
        return None, "not-mac"
    meta = read_meta(lib_dir)
    if meta is None:
        return None, "no-vectors"
    if np is None or not hasattr(np, "bitwise_count"):
        return None, "no-numpy"
    try:
        count, max_id = db.execute("SELECT COUNT(*), MAX(id) FROM passages").fetchone()
    except sqlite3.Error:
        return None, "error"
    if (count, max_id) != (meta.get("count"), meta.get("max_id")) or \
            (meta.get("query_prompt") or QUERY_PROMPT) != QUERY_PROMPT:  # vectors made for another prompt
        return None, "mismatch"
    try:
        return Vectors(folder_of(lib_dir), meta), "on"
    except (OSError, ValueError):
        return None, "mismatch"  # a file missing or the wrong size


def forget(lib_dir=None):
    """Close the vectors of one library (or all): it was moved, replaced or deleted."""
    with _lock:
        for key in [k for k in _open if lib_dir is None or k == lib_dir]:
            _open.pop(key, None)


def model_status(max_age=60):
    """'on', 'no-model', 'model-changed', 'ollama-off' or 'error' (an embed just failed), from Ollama's model list
    (checked once a minute, sooner after a failure)."""
    if _model["status"] and time.time() < _model["until"]:
        return _model["status"]
    try:
        with urllib.request.urlopen(HOST + "/api/tags", timeout=3) as resp:
            models = json.load(resp).get("models", [])
        found = next((m for m in models if m.get("name") == MODEL or m.get("model") == MODEL), None)
        status = "no-model" if not found else "on" if found.get("digest") == DIGEST else "model-changed"
    except (OSError, ValueError):
        status = "ollama-off"
    _remember(status, min(max_age, FAILED_FOR.get(status, MODEL_OK_FOR)))
    return status


def _remember(status, seconds):
    _model.update(status=status, until=time.time() + seconds)


def model_changed():
    """Forget the model check (after a download), so the next search looks again."""
    _model.update(status=None, until=0.0)


def embed_query(text, timeout=8):
    """The unit query vector (256 numbers), or (None, status) on any failure. Keeps the model loaded beside the
    chat model for 15 minutes."""
    status = model_status()
    if status != "on":
        return None, status
    body = {"model": MODEL, "input": QUERY_PROMPT.format(q=text.strip()[:2000]), "keep_alive": "15m"}
    req = urllib.request.Request(HOST + "/api/embed", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            vec = np.asarray(json.load(resp)["embeddings"][0][:DIMS], np.float32)
    except urllib.error.HTTPError as exc:  # keywords only for a few seconds, rather than waiting on every search
        status = "no-model" if exc.code == 404 else "error"
        _remember(status, FAILED_FOR["error"])
        return None, status
    except (OSError, ValueError, KeyError, IndexError):
        _remember("error", FAILED_FOR["error"])
        return None, "error"
    norm = float(np.linalg.norm(vec))
    if len(vec) != DIMS or not np.isfinite(norm) or norm == 0:
        return None, "error"
    return vec / norm, "on"


# ---------- making the files (run once per library build) ----------

def install(src, lib_dir):
    """Turn cloud_embed.py verify's folder (ids.u32, vectors.f16, meta.json) into lib_dir/vectors/. Checks every
    passage id against the library's index, so vectors never land on the wrong passages."""
    with open(os.path.join(src, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    n, dims = meta["count"], meta["dims"]
    if dims < DIMS:
        sys.exit(f"The vectors have {dims} numbers each; search by meaning needs at least {DIMS}.")
    ids = np.memmap(os.path.join(src, "ids.u32"), np.uint32, "r", shape=(n,))
    vecs = np.memmap(os.path.join(src, "vectors.f16"), np.float16, "r", shape=(n, dims))
    db = sqlite3.connect(f"file:{os.path.join(lib_dir, 'index.sqlite')}?mode=ro", uri=True)
    count, max_id = db.execute("SELECT COUNT(*), MAX(id) FROM passages").fetchone()
    if (count, max_id) != (n, int(ids[-1])):
        sys.exit(f"The vectors are for {n:,} passages up to id {int(ids[-1]):,}; this library has {count:,} up to "
                 f"{max_id:,}. Embed this build of the library instead.")
    import shutil
    out = folder_of(lib_dir) + ".partial"
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    files = {name: open(os.path.join(out, name), "wb") for name in ("ids.u32", "bits.u8", "int8.i8", "source.u16")}
    rows = db.execute("SELECT p.id, d.source_id FROM passages p JOIN docs d ON d.id = p.doc_id ORDER BY p.id")
    started, done = time.time(), 0
    try:
        while done < n:
            got = rows.fetchmany(CHUNK)
            part = np.array(got, np.int64).reshape(-1, 2)
            end = done + len(part)
            if not len(part) or not np.array_equal(part[:, 0], ids[done:end]):
                sys.exit(f"Passage ids differ from the vectors' near row {done:,}. Embed this build of the library.")
            if part[:, 1].max() > 65535:
                sys.exit("A source id is too large for source.u16.")
            v = np.asarray(vecs[done:end, :DIMS], np.float32)
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            if not np.isfinite(v).all() or (norms == 0).any():
                sys.exit(f"Bad vectors near row {done:,}.")
            v /= norms
            files["ids.u32"].write(ids[done:end].tobytes())
            files["bits.u8"].write(np.packbits(v > 0, axis=1).tobytes())
            files["int8.i8"].write(np.round(v * 127).astype(np.int8).tobytes())
            files["source.u16"].write(part[:, 1].astype(np.uint16).tobytes())
            done = end
            rate = done / max(time.time() - started, 1e-6)
            print(f"\r{done:,} of {n:,} ({(n - done) / rate / 60:.0f} min left)", end="", flush=True)
    except BaseException:  # a refusal, Ctrl-C or a full disk: don't leave gigabytes of half-made files
        for f in files.values():
            f.close()
        shutil.rmtree(out, ignore_errors=True)
        raise
    for f in files.values():
        f.close()
    print()
    keep = {k: meta.get(k) for k in ("model", "runtime", "dims", "ids_hash", "doc_prompt", "query_prompt",
                                     "queries_from")}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({**keep, "dims": DIMS, "count": n, "max_id": int(max_id), "ollama_model": MODEL, "digest": DIGEST,
                   "files": {"bits.u8": "uint8 x 32, np.packbits(v > 0)", "int8.i8": "round(v * 127)",
                             "source.u16": "docs.source_id"}}, f, indent=1)
    final = folder_of(lib_dir)
    shutil.rmtree(final + ".old", ignore_errors=True)  # left by an earlier install that stopped partway
    if os.path.exists(final):
        os.rename(final, final + ".old")
    os.rename(out, final)
    shutil.rmtree(final + ".old", ignore_errors=True)
    size = sum(os.path.getsize(os.path.join(final, f)) for f in os.listdir(final))
    print(f"installed {n:,} vectors in {final} ({size / 1e9:.2f} GB, {(time.time() - started) / 60:.1f} min)")


def _cli_library(args):
    """The search module, the library folder and an open Library, imported the way the app imports them (so they
    share library.vectors' state with this command)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from library import search
    lib_dir = args.library or search.LIB
    return search, lib_dir, search.Library(os.path.join(lib_dir, "index.sqlite"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("install", help="make <library>/vectors/ from cloud_embed.py verify's folder")
    p.add_argument("src")
    p.add_argument("--library", help="the library folder (default: the app's)")
    p = sub.add_parser("search", help="search by meaning and by keyword, as the app does")
    p.add_argument("query")
    p.add_argument("--library")
    p.add_argument("--topic")
    p = sub.add_parser("bench", help="time each step, and how the candidate count changes the results")
    p.add_argument("--library")
    p.add_argument("--candidates", default="1000,2000,5000,10000,20000")
    a = ap.parse_args()
    if np is None:
        sys.exit("numpy is missing: .venv/bin/pip install numpy")
    if a.cmd == "install":
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from library import search
        return install(a.src, a.library or search.LIB)
    search, lib_dir, lib = _cli_library(a)
    from library import vectors as v  # this file, as the app loads it: one cache of open vectors
    if a.cmd == "search":
        t = time.time()
        both = lib.search_both(a.query, topic=a.topic, limit=8)
        print(f"meaning search: {both['meaning_status']} ({time.time() - t:.2f} s)")
        for name, key in (("Matching words", "words"), ("Related by meaning", "meaning")):
            print(f"\n{name}:")
            for r in both[key]:
                print(f"  [{r['id']}] {r['title']} ({r['source']})")
        return
    vec, status = v.get(lib_dir, lib.db)
    if not vec:
        sys.exit(f"meaning search is off: {status} ({WHY.get(status, '')})")
    questions = [q["q"] for q in json.load(open(os.path.join(os.path.dirname(__file__),
                                                                    "semantic_questions.json")))["questions"]][:20]
    ns = [int(x) for x in a.candidates.split(",")]
    ref_n = max(ns) * 4
    timings, overlap = {k: [] for k in ("embed", "keyword", "bits", "reorder")}, {n: [] for n in ns}
    for q in questions:
        t = time.time()
        qv, status = v.embed_query(q)
        if qv is None:
            sys.exit(f"couldn't embed the question: {status} ({WHY.get(status, '')})")
        timings["embed"].append(time.time() - t)
        t = time.time()
        lib.search(q)
        timings["keyword"].append(time.time() - t)
        t = time.time()
        vec.candidates(qv, CANDIDATES)
        timings["bits"].append(time.time() - t)
        t = time.time()
        vec.search(qv, 50)
        timings["reorder"].append(time.time() - t - timings["bits"][-1])
        ref = {pid for pid, _ in vec.search(qv, 50, candidates=ref_n)}
        for n in ns:
            overlap[n].append(len(ref & {pid for pid, _ in vec.search(qv, 50, candidates=n)}) / 50)
    for k, v in timings.items():
        print(f"{k:8s} median {sorted(v)[len(v) // 2] * 1000:6.0f} ms   max {max(v) * 1000:6.0f} ms")
    for n in ns:
        print(f"{n:>6,} candidates: {sum(overlap[n]) / len(overlap[n]):.1%} of the top 50 found with {ref_n:,}")


if __name__ == "__main__":
    main()
