"""Embed the whole library on a rented GPU. See CLOUD_EMBEDDING.md (why) and runpod-runbook.md (how).

On the Mac:
    .venv/bin/python library/cloud_embed.py export     # passages -> embeddings.noindex/cloud/shards/*.jsonl.gz
    .venv/bin/python library/cloud_embed.py verify --group test     # check the test vectors, merge for the eval
    .venv/bin/python library/cloud_embed.py verify --group shard    # check all vectors, merge for the app
On the GPU machine (needs only: torch, sentence-transformers>=6.1, transformers>=5.19, numpy):
    python cloud_embed.py run --dir /workspace/cloud --group test   # the Mac-parity test set (355k)
    python cloud_embed.py run --dir /workspace/cloud --group shard   # everything (18.1M); resumable

export reads library.noindex/index.sqlite read-only. Each shard line is {"id": passage id, "text": the document
prompt with the passage}. The "test" shards are the passages semantic_test.py has Mac vectors for (scored with
`semantic_test.py eval --doc-vectors`); the "shard" shards are every passage. manifest.json records which index
build they came from (a hash of the passage ids), the prompts and the Ollama model whose queries they must match.
run writes, per shard, out/NAME.ids.u32 and out/NAME.f16 (N x 256, unit length), then out/NAME.done; a shard with a
.done is skipped, so after a crash or a new pod, run it again. verify checks every id has one finite unit vector and
merges a group into ids.u32 + vectors.f16 + meta.json.
"""
import argparse
import datetime
import fnmatch
import gzip
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
HF_MODEL = "google/embeddinggemma-2"
OLLAMA_MODEL = "embeddinggemma-2:270m"
DIMS = 256           # the first 256 of the model's 768 numbers (Matryoshka), re-normalized
MAX_TOKENS = 4096    # the longest passage is ~8.8k bytes (~2.5k tokens): nothing is cut
SHARD_SIZE = 100_000


def _paths(d):
    return {"shards": os.path.join(d, "shards"), "out": os.path.join(d, "out"),
            "manifest": os.path.join(d, "manifest.json")}


# ---- Mac side ----

def export(a):
    import sqlite3
    from array import array
    sys.path.insert(0, HERE)
    from semantic_test import DB, DOC_PROMPT, QUERY_PROMPT, SOURCES  # the eval's own prompts and test sources

    p = _paths(a.dir)
    os.makedirs(p["shards"], exist_ok=True)
    db = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    text_dir = os.path.join(os.path.dirname(os.path.abspath(DB)), "text")
    test_path = os.path.join(ROOT, "embeddings.noindex", "test", "ids.u32")
    with open(test_path, "rb") as f:
        mac_ids = set(array("I", f.read()))  # passages the eval has Mac vectors for (some may be stale)
    test_sources = {sid for sid, key in db.execute("SELECT id, key FROM sources") if key in SOURCES}
    total = db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    print(f"{total:,} passages; {len(mac_ids):,} Mac test vectors", flush=True)

    class Writer:
        def __init__(self, group):
            self.group, self.n, self.f, self.shards = group, 0, None, []
            self.hash = hashlib.blake2b(digest_size=16)

        def add(self, pid, text):
            if self.f is None or self.shards[-1]["count"] == a.shard_size:
                self.close()
                name = f"{self.group}_{len(self.shards):03d}"
                self.tmp = os.path.join(p["shards"], name + ".jsonl.gz.tmp")
                self.f = gzip.open(self.tmp, "wt", encoding="utf-8", compresslevel=6)
                self.shards.append({"name": name, "count": 0, "first": pid})
            self.f.write(json.dumps({"id": pid, "text": text}, ensure_ascii=False) + "\n")
            s = self.shards[-1]
            s["count"] += 1
            s["last"] = pid
            self.hash.update(pid.to_bytes(4, "little"))
            self.n += 1

        def close(self):
            if self.f is not None:
                self.f.close()
                os.replace(self.tmp, self.tmp[:-4])
                self.f = None

    test, full = Writer("test"), Writer("shard")
    handles = {}  # path -> file; few files at a time, since passages come in file order
    start = time.monotonic()
    rows = db.execute("SELECT p.id, d.title, d.source_id, f.path, p.offset, p.length FROM passages p "
                      "JOIN docs d ON d.id = p.doc_id JOIN files f ON f.id = d.file_id ORDER BY p.id")
    for n, (pid, title, source, path, offset, length) in enumerate(rows, 1):
        if a.limit and n > a.limit:
            break
        f = handles.get(path)
        if f is None:
            if len(handles) >= 64:
                for old in list(handles)[:32]:
                    handles.pop(old).close()
            f = handles[path] = open(os.path.join(text_dir, path), "rb")
        f.seek(offset)
        text = DOC_PROMPT.format(title=title or "none", text=f.read(length).decode("utf-8", "replace"))
        full.add(pid, text)
        if pid in mac_ids and source in test_sources:
            test.add(pid, text)
        if n % 1_000_000 == 0:
            rate = n / (time.monotonic() - start)
            print(f"    {n:>11,} / {total:,}  about {(total - n) / rate / 60:.0f} min left", flush=True)
    test.close()
    full.close()

    model = {"name": OLLAMA_MODEL}
    try:
        import urllib.request
        host = "http://" + os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").removeprefix("http://")
        with urllib.request.urlopen(host + "/api/tags", timeout=10) as r:
            m = next(m for m in json.load(r)["models"] if m["name"] == OLLAMA_MODEL)
        model.update(digest=m["digest"], quantization=m["details"].get("quantization_level"),
                     runner=m["details"].get("runner"), format=m["details"].get("format"))
    except Exception as e:  # noqa: BLE001 - the manifest still works; it just can't name the build
        print(f"note: couldn't read {OLLAMA_MODEL}'s digest from Ollama ({e!r})")
    st = os.stat(DB)
    manifest = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "index": {"passages": total, "size": st.st_size, "mtime": int(st.st_mtime)},
        "hf_model": HF_MODEL, "ollama_model": model, "dims": DIMS, "max_tokens": MAX_TOKENS,
        "doc_prompt": DOC_PROMPT, "query_prompt": QUERY_PROMPT,
        "groups": {w.group: {"count": w.n, "ids_hash": w.hash.hexdigest(), "shards": w.shards}
                   for w in (test, full)},
    }
    with open(p["manifest"], "w") as f:
        json.dump(manifest, f, indent=1)
    import shutil
    shutil.copy(os.path.abspath(__file__), os.path.join(a.dir, "cloud_embed.py"))  # the pod runs this copy
    size = sum(os.path.getsize(os.path.join(p["shards"], n)) for n in os.listdir(p["shards"]))
    print(f"done: {full.n:,} passages in {len(full.shards)} shards, {test.n:,} test passages in "
          f"{len(test.shards)}; {size / 1e9:.1f} GB in {os.path.normpath(a.dir)}")
    if full.n != total and not a.limit:
        sys.exit(f"exported {full.n:,} passages but the index has {total:,}: was the library being rebuilt?")


def verify(a):
    import numpy as np
    p = _paths(a.dir)
    manifest = json.load(open(p["manifest"]))
    g = manifest["groups"][a.group]
    dims = manifest["dims"]
    problems, digest = [], hashlib.blake2b(digest_size=16)
    for s in g["shards"]:
        base = os.path.join(p["out"], s["name"])
        if not os.path.exists(base + ".done"):
            problems.append(f"{s['name']}: not done")
            continue
        ids = np.fromfile(base + ".ids.u32", dtype=np.uint32)
        vec = np.fromfile(base + ".f16", dtype=np.float16)
        if len(ids) != s["count"] or len(vec) != s["count"] * dims:
            problems.append(f"{s['name']}: {len(ids):,} ids, {len(vec) // dims:,} vectors, expected {s['count']:,}")
            continue
        vec = vec.reshape(-1, dims).astype(np.float32)
        norms = np.linalg.norm(vec, axis=1)
        bad = ~np.isfinite(vec).all(axis=1) | (np.abs(norms - 1) > 0.01)
        if bad.any():
            problems.append(f"{s['name']}: {int(bad.sum()):,} vectors not finite or not unit length")
        digest.update(ids.astype("<u4").tobytes())
    if not problems and digest.hexdigest() != g["ids_hash"]:
        problems.append("the passage ids differ from the export's")
    if problems:
        sys.exit("not verified:\n  " + "\n  ".join(problems))
    into = a.into or (os.path.join(a.dir, "test-vectors") if a.group == "test" else
                      os.path.join(ROOT, "embeddings.noindex", "library-" + g["ids_hash"][:12]))
    os.makedirs(into, exist_ok=True)
    with open(os.path.join(into, "ids.u32"), "wb") as fi, open(os.path.join(into, "vectors.f16"), "wb") as fv:
        for s in g["shards"]:
            for src, dst in ((".ids.u32", fi), (".f16", fv)):
                with open(os.path.join(p["out"], s["name"] + src), "rb") as f:
                    while chunk := f.read(1 << 24):
                        dst.write(chunk)
    run_info = json.load(open(os.path.join(p["out"], g["shards"][0]["name"] + ".done")))
    meta = {"model": manifest["hf_model"], "runtime": run_info.get("runtime"), "versions": run_info.get("versions"),
            "dims": dims, "dtype": "float16", "count": g["count"], "ids_hash": g["ids_hash"],
            "doc_prompt": manifest["doc_prompt"], "query_prompt": manifest["query_prompt"],
            "queries_from": manifest["ollama_model"], "index": manifest["index"]}
    with open(os.path.join(into, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"verified {g['count']:,} vectors ({len(g['shards'])} shards): {os.path.normpath(into)}")


# ---- GPU side ----

def run(a):
    # Batch shapes vary from passage to passage; this keeps freed GPU memory reusable.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import numpy as np
    import torch
    import sentence_transformers
    import transformers
    from sentence_transformers import SentenceTransformer

    p = _paths(a.dir)
    manifest = json.load(open(p["manifest"]))
    shards = [s for s in manifest["groups"][a.group]["shards"] if fnmatch.fnmatch(s["name"], a.only or "*")]
    todo = [s for s in shards if not os.path.exists(os.path.join(p["out"], s["name"] + ".done"))]
    os.makedirs(p["out"], exist_ok=True)
    print(f"{len(shards)} {a.group} shards, {len(shards) - len(todo)} already done", flush=True)
    if not todo:
        return
    if a.device == "cuda" and not torch.cuda.is_available():
        sys.exit("no CUDA GPU (pass --device mps or cpu for a local trial)")
    # bf16, never fp16: the model's activations overflow fp16 (NaNs or quietly wrong vectors).
    kwargs = {"model_kwargs": {"dtype": torch.bfloat16}}
    try:  # the checkpoint also holds vision and audio parts; text needs neither
        model = SentenceTransformer(manifest["hf_model"], device=a.device,
                                    config_kwargs={"vision_config": None, "audio_config": None}, **kwargs)
    except Exception as e:  # noqa: BLE001
        print(f"text-only load failed ({e!r}); loading the whole model", flush=True)
        model = SentenceTransformer(manifest["hf_model"], device=a.device, **kwargs)
    model.max_seq_length = manifest["max_tokens"]
    dtypes = {str(t.dtype) for t in model.parameters()}
    if "torch.float16" in dtypes:
        sys.exit(f"weights loaded as {dtypes}: fp16 breaks this model; check the dtype argument")
    params = sum(t.numel() for t in model.parameters())
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "sentence_transformers": sentence_transformers.__version__, "device": torch.cuda.get_device_name() if a.device == "cuda" else a.device}
    print(f"{manifest['hf_model']}: {params / 1e6:.0f}M parameters, {dtypes}, {versions}", flush=True)
    try:  # BOS/EOS: Ollama's MLX runner was checked against these in the parity test, not assumed
        tok = model.tokenizer
        sample = tok(manifest["doc_prompt"].format(title="Water", text="Boil it."))["input_ids"]
        print(f"tokens of a sample: first {sample[:3]}, last {sample[-3:]} (bos {tok.bos_token_id}, "
              f"eos {tok.eos_token_id})", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"couldn't show tokens ({e!r})", flush=True)

    tok = model.tokenizer
    full_dims = model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension") \
        else model.get_sentence_embedding_dimension()
    split_notes = [0]

    def _encode(idx, texts, out):
        """Embed texts[idx] into out[idx]; on CUDA out of memory, halve the batch and try again."""
        try:
            e = model.encode([texts[j] for j in idx], batch_size=len(idx), convert_to_numpy=True,
                             show_progress_bar=False)
            out[idx] = np.asarray(e, dtype=np.float32)
        except getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError):  # torch.OutOfMemoryError: 2.1+
            if len(idx) == 1:
                raise
            torch.cuda.empty_cache()
            if split_notes[0] < 5:
                print(f"  out of memory on {len(idx)} passages; splitting (lower --tokens if this repeats)",
                      flush=True)
            split_notes[0] += 1
            h = len(idx) // 2
            _encode(idx[:h], texts, out)
            _encode(idx[h:], texts, out)

    dims, start, done_n = manifest["dims"], time.monotonic(), 0
    left = sum(s["count"] for s in todo)
    for s in todo:
        t0 = time.monotonic()
        ids, texts = [], []
        with gzip.open(os.path.join(p["shards"], s["name"] + ".jsonl.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                ids.append(r["id"])
                texts.append(r["text"])
        if len(ids) != s["count"]:
            sys.exit(f"{s['name']}: {len(ids):,} passages, the manifest says {s['count']:,} (re-upload it)")
        # Batches by token budget, not a fixed count: memory grows with passages x the longest one in the batch
        # (256 passages of ~2,600 tokens wanted a 15 GB tensor). Longest first, so an OOM shows up at once.
        lens = np.fromiter((min(len(t), manifest["max_tokens"]) for t in
                            tok(texts, add_special_tokens=True, truncation=True,
                                max_length=manifest["max_tokens"])["input_ids"]), dtype=np.int64, count=len(texts))
        order = np.argsort(-lens, kind="stable")
        v = np.empty((len(texts), full_dims), dtype=np.float32)
        i, last_note = 0, time.monotonic()
        while i < len(order):
            n = max(1, min(a.batch, a.tokens // int(lens[order[i]])))
            _encode(order[i:i + n], texts, v)
            i += n
            if time.monotonic() - last_note > 60:
                print(f"  {s['name']}: {i:,} of {len(texts):,}", flush=True)
                last_note = time.monotonic()
        if not np.isfinite(v).all():
            sys.exit(f"{s['name']}: the model returned NaN or infinite numbers; stopping (check the dtype)")
        v = v[:, :dims]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        base = os.path.join(p["out"], s["name"])
        np.asarray(ids, dtype="<u4").tofile(base + ".ids.u32.tmp")
        v.astype("<f2").tofile(base + ".f16.tmp")
        os.replace(base + ".ids.u32.tmp", base + ".ids.u32")
        os.replace(base + ".f16.tmp", base + ".f16")
        secs = time.monotonic() - t0
        with open(base + ".done", "w") as f:
            json.dump({"count": len(ids), "seconds": round(secs, 1), "tokens_per_batch": a.tokens,
                       "max_batch": a.batch, "oom_splits": split_notes[0],
                       "runtime": f"sentence-transformers, bfloat16, {a.device}", "versions": versions}, f)
        done_n += len(ids)
        left -= len(ids)
        rate = done_n / (time.monotonic() - start)
        print(f"{s['name']}: {len(ids):,} in {secs:.0f} s ({len(ids) / secs:,.0f}/s); {left:,} left, about "
              f"{left / rate / 3600:.1f} h" + (f"; GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
                                             if a.device == "cuda" else ""),
              flush=True)
    print("done")


def main():
    ap = argparse.ArgumentParser(description="Embed the library on a rented GPU.")
    ap.add_argument("command", choices=["export", "run", "verify"])
    # The copy of this script inside an export dir (the one uploaded to the pod) defaults to that dir.
    here_is_export = os.path.exists(os.path.join(HERE, "manifest.json"))
    ap.add_argument("--dir", default=HERE if here_is_export else os.path.join(ROOT, "embeddings.noindex", "cloud"),
                    help="holds manifest.json, shards/ and out/ (default: this script's own dir when it sits in "
                         "an export, as on the pod; else embeddings.noindex/cloud)")
    ap.add_argument("--group", choices=["test", "shard"], default="shard",
                    help="run / verify: the 355k test passages or every passage")
    ap.add_argument("--only", metavar="PATTERN", help="run: only shards whose name matches, e.g. 'shard_00*'")
    ap.add_argument("--tokens", type=int, default=65536,
                    help="run: tokens per GPU batch (passages x the longest one); lower it if memory runs out")
    ap.add_argument("--batch", type=int, default=512, help="run: at most this many passages per GPU batch")
    ap.add_argument("--device", default="cuda", help="run: cuda on the pod; mps or cpu for a trial on a Mac")
    ap.add_argument("--limit", type=int, default=0, help="export: only the first N passages (a trial)")
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE, help="export: passages per shard")
    ap.add_argument("--into", help="verify: where to merge the vectors")
    a = ap.parse_args()
    {"export": export, "run": run, "verify": verify}[a.command](a)


if __name__ == "__main__":
    main()
