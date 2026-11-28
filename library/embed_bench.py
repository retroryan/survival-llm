"""Time how fast a local Ollama embedding model embeds the library's passages, and what a full run would cost.

Usage: python3 library/embed_bench.py [--model embeddinggemma-2:270m] [--n 10000] [--batch 32] [--parallel 1]
Reads a random sample of passages from library.noindex/index.sqlite (read-only, safe during a build), sends them
to Ollama's /api/embed in batches, and prints passages per second, tokens per second, and how long and how much
disk embedding every passage would take. Nothing is written. Stdlib only.
"""
import argparse
import concurrent.futures
import json
import os
import random
import sqlite3
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HOST = "http://" + os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").removeprefix("http://")


def ollama(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(HOST + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def sample(db_path, n, seed):
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    (top,) = db.execute("SELECT MAX(id) FROM passages").fetchone()
    ids = random.Random(seed).sample(range(1, top + 1), min(n * 2, top))  # spare ids for gaps
    rows, files = [], dict(db.execute("SELECT id, path FROM files"))
    for pid in ids:
        r = db.execute("SELECT d.title, d.file_id, p.offset, p.length, s.key FROM passages p "
                       "JOIN docs d ON d.id = p.doc_id JOIN sources s ON s.id = d.source_id WHERE p.id = ?",
                       (pid,)).fetchone()
        if r:
            rows.append(r)
        if len(rows) == n:
            break
    texts = []
    for title, file_id, offset, length, _ in rows:
        with open(os.path.join(os.path.dirname(db_path), "text", files[file_id]), "rb") as f:
            f.seek(offset)
            body = f.read(length).decode("utf-8", "replace")
        # EmbeddingGemma's document prompt; queries would use "task: search result | query: ..."
        texts.append(f"title: {title or 'none'} | text: {body}")
    counts = dict(db.execute("SELECT s.key, COUNT(*) FROM passages p JOIN docs d ON d.id = p.doc_id "
                             "JOIN sources s ON s.id = d.source_id GROUP BY s.key"))
    return texts, counts


def hours(seconds):
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def main():
    ap = argparse.ArgumentParser(description="Time a local Ollama embedding model on the library.")
    ap.add_argument("--model", default="embeddinggemma-2:270m")
    ap.add_argument("--n", type=int, default=10000, help="passages to embed (default 10000)")
    ap.add_argument("--batch", type=int, default=32, help="passages per /api/embed request")
    ap.add_argument("--parallel", type=int, default=1, help="requests in flight at once")
    ap.add_argument("--db", default=os.path.join(HERE, "..", "library.noindex", "index.sqlite"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    try:
        version = ollama("/api/version", timeout=5)["version"]
    except OSError:
        sys.exit(f"Ollama is not answering at {HOST}. Start it (ollama serve, or open the Ollama app) and retry.")
    try:
        ollama("/api/show", {"model": a.model}, timeout=30)
    except OSError:
        sys.exit(f"{a.model} is not downloaded. Run:  ollama pull {a.model}")

    print(f"reading {a.n} random passages from {os.path.normpath(a.db)} ...", flush=True)
    texts, counts = sample(a.db, a.n, a.seed)
    chars = sum(len(t) for t in texts)
    print(f"Ollama {version}, {a.model}, batches of {a.batch}, {a.parallel} in flight; "
          f"{len(texts)} passages averaging {chars // len(texts)} characters", flush=True)

    first = ollama("/api/embed", {"model": a.model, "input": texts[:a.batch]})  # loads the model; not timed
    dims = len(first["embeddings"][0])
    batches = [texts[i:i + a.batch] for i in range(0, len(texts), a.batch)]
    done = tokens = 0
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(a.parallel) as pool:
        futures = [pool.submit(ollama, "/api/embed", {"model": a.model, "input": b}) for b in batches]
        for i, fut in enumerate(futures):
            r = fut.result()
            done += len(r["embeddings"])
            tokens += r.get("prompt_eval_count", 0)
            if (i + 1) % max(1, len(batches) // 10) == 0 or i == len(batches) - 1:
                t = time.monotonic() - start
                print(f"    {done:>7} passages  {done / t:7.1f}/s  {tokens / t:9.0f} tokens/s", flush=True)
    elapsed = time.monotonic() - start
    rate = done / elapsed

    total = sum(counts.values())
    wiki = counts.get("wikipedia", 0)
    print(f"\n{rate:.1f} passages/s, {tokens / elapsed:.0f} tokens/s, {tokens / done:.0f} tokens per passage, "
          f"model gives {dims} dimensions")
    print("\nembedding every passage at this rate:")
    for label, n in (("whole library", total), ("all but Wikipedia", total - wiki), ("Wikipedia only", wiki)):
        print(f"    {label:<18} {n:>11,} passages  {hours(n / rate):>9}")
    print("\nvector storage for the whole library (256 dimensions, as the pack would ship them):")
    for label, size in (("1 byte per number", 256), ("1 bit per number", 32)):
        print(f"    {label:<18} {total * size / 1e9:6.1f} GB")
    print("\nThe build and other apps share the machine; run this again when it is idle for the real figure.")
    if a.parallel == 1:
        print("Try --parallel 2 or --batch 64 too: a faster setting is worth finding before a run of many hours.")


main()
