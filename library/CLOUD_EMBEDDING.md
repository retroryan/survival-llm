# Plan: embed the library on Runpod, for Mac first

Goal: one vector per passage for all 18.1M passages in `library.noindex/index.sqlite`, made on a rented GPU, that
work with the query vectors the **Mac** app makes on the person's machine. Windows and Linux are decided later (see
the last section); nothing here rules them out.

Estimated cost: **about $3–5**, ceiling $10. Wall time: one evening for the test, one night for the run.

## What we're matching

| | Model build | Precision | Who |
|---|---|---|---|
| Queries, Mac app | Ollama `embeddinggemma-2:270m`, MLX runner | **nvfp4** (4-bit, per `ollama show`) | Apple silicon users |
| Queries, Windows/Linux app | same tag, llama.cpp runner | Q8_0 GGUF | later |
| Documents, cloud | `google/embeddinggemma-2`, sentence-transformers | **bf16** | this plan |

The Mac queries come from a 4-bit build and the documents from bf16, so their vectors won't be identical. The question is
whether **search quality** holds, so the test is the eval we already have (`semantic_test.py`), not a cosine threshold:
the same Mac-made queries, against Mac-made document vectors vs. cloud-made ones, over the 355k test passages.
bf16 documents may even score slightly *better*; what would fail is a clear drop.

Prompts, exactly as `semantic_test.py` uses them (don't use sentence-transformers' `prompt_name="Document"`: it sets the
title to "none"):
- documents: `title: {title} | text: {text}`
- queries: `task: search result | query: {q}`

Vectors are cut to the first 256 numbers and re-normalized to unit length, on both sides. Never fp16 *compute*: the
model card warns its activations overflow fp16 (silent NaNs or bad vectors); compute in bf16, store as float16.

## Phase 0: checks on the Mac (done 2026-11-26)

1. **The bundled Ollama runs the model, with the same vectors.** The app ships v0.40.11 (`packaging/build.sh`). Run
   from its checksum-verified Mac release on port 11499, it starts the **MLX runner** (MLX 0.32.3, GPU) with the
   **nvfp4** weights, the same as this machine's 0.40.18. On 40 test passages and 4 queries, 256-number cosine was
   ≥ 0.99997 against 0.40.18, and 1.000000 against the stored vectors in `embeddings.noindex/test/`. **So those stored
   vectors are the Mac reference**: nothing needs re-embedding locally.
2. **Pinned model:** `embeddinggemma-2:270m`, digest `3963be2b16735897054a438b91f1bc64bf454df624967280be2a2d41874131aa`,
   safetensors, nvfp4, MLX runner, 378 MB. The manifest records it. If Ollama republishes the tag, the Mac query
   vectors shift and the test has to be redone.
3. **Hugging Face: `google/embeddinggemma-2` is not gated** (no license click, no token). Updated 2026-10-28.
   - The checkpoint is bf16, 1.49 GB.
   - It includes vision and audio parts. Load it text-only with `config_kwargs={"vision_config": None, "audio_config": None}`.
   - The text model has 24 layers and hidden size 512.
   - Pipeline: Transformer → mean pooling (768, `include_prompt: true`) → Normalize, with no Dense layers. That
     matches Ollama: `show` reports embedding length 512, and the output is 768 numbers.
   - Its built-in "document" prompt is `title: none | text: `. Pass our own strings instead.

## Phase 1: export (Mac, ~30 min, no GPU)

`library/cloud_embed.py export` (written; commands in [runpod-runbook.md](runpod-runbook.md)):
- Reads `index.sqlite` read-only. Writes `embeddings.noindex/cloud/shards/shard_NNN.jsonl.gz`, 100,000 passages each
  (~181 shards), one line per passage: `{"id": 12345, "text": "title: … | text: …"}`. About 5.4 GB (gzip: no extra package on either side; ~20 min).
- Writes the test set first, as its own shards: the 354,894 passages `semantic_test.py` uses (`test_NNN`), so the
  pod can do the test before the full run without a second upload.
- Writes `manifest.json`: passage count, max id, a hash of the id list (the index build the vectors belong to:
  passage ids change when a source is rebuilt, as post-disaster just showed), the prompts, the pinned Ollama model.

## Phase 2: rent the pod (~15 min)

- Runpod account, prepaid: add **$15** credit (covers the test, the run, a retry, and leaves room).
- Add your SSH public key in Runpod settings.
- **Community Cloud → RTX 4090 (24 GB)**, about $0.34/hr, billed per second. Template: Runpod PyTorch (CUDA 12.x).
  Volume disk **60 GB** (5 GB shards + ~9 GB vectors + model + room). Not spot/interruptible for the first try: the
  saving is cents and an interruption mid-test wastes the evening.
- Upload: `rsync -avP embeddings.noindex/cloud/ root@<pod>:/workspace/cloud/` (~5 GB; a few minutes).
- On the pod: a Python 3.12 venv with torch + torchvision from PyTorch's CUDA index, then `sentence-transformers>=6.1`,
  `transformers>=5.19`, Pillow (see the runbook). The model needs torchvision and Pillow even for text. No Hugging Face
  login is needed.

## Phase 3: the Mac-parity test (~30 min on the pod, ~$0.20)

1. Pod: `python cloud_embed.py run --shards 'test_*'` → 354,894 vectors (256 numbers, float16) in ~7–15 min. This
   also measures the real speed (passages/s) and sets the batch size for the full run.
2. Mac: `rsync` the test vectors back (~180 MB).
3. Mac: `semantic_test.py eval --doc-vectors embeddings.noindex/cloud/out` scores the cloud document vectors with the
   Mac-made query vectors, next to the Mac-made document vectors from `embeddings.noindex/test/`. It also prints the
   per-passage cosine between the two (median, 1st percentile, any NaN) as a diagnostic.

**Go** if the cloud vectors' vector-only and hybrid 1:1 scores (top 5, MRR, judge's "in 8") are within noise of the
Mac vectors': the paired MRR difference's ± margin includes 0, or the cloud is better.
**No-go** if they're clearly worse. Look first for a mismatch: BOS/EOS tokens, pooling, the prompt string,
missing re-normalization, fp16 compute. Then:
- fix and re-run the test (~$0.20 each), or
- fall back to embedding on the Mac with the same build users run (~80 h; it's resumable, so it can run nights only).
  There is no cloud fallback for Mac parity: Runpod's Ollama would run the llama.cpp/Q8_0 build, not MLX/nvfp4.

Optional while the pod is up (5 min, decides nothing now): install Ollama on the pod, embed the same 1,000-passage
sample and the eval queries with its Q8_0 build, and keep the file. That's the Windows/Linux reference for later.

## Phase 4: the full run (overnight, ~6–12 h, ~$2–4)

- Pod, inside `tmux` so a dropped SSH session doesn't stop it: `python cloud_embed.py run --shards 'shard_*'`.
- Resumable by shard: a shard is skipped when `out/shard_NNN.done` exists; `.done` is written only after the
  vectors are flushed. A crash costs at most one shard (~2 min).
- Per shard: `shard_NNN.ids.u32` and `shard_NNN.f16` (N × 256, unit length), sorted by length inside the
  shard for speed, then written back in id order.
- Pull results to the Mac as they finish: `rsync -avP root@<pod>:/workspace/cloud/out/ embeddings.noindex/cloud/out/`
  (run it a few times; pod disks disappear when the pod is deleted). About 9 GB in all.

## Phase 5: verify and tear down (~20 min)

1. Mac: `cloud_embed.py verify` checks that every passage id in the manifest has exactly one vector, there are no
   NaNs, and every norm is ≈ 1. It merges the shards into `embeddings.noindex/<build hash>/`
   (`ids.u32`, `vectors.f16`, `meta.json` with model, runtime, precision, dims, prompts, the build hash and the
   pinned Ollama model).
2. **Terminate the pod** (delete, not stop: a stopped pod's disk keeps billing). Check the Runpod balance.

## Cost

| Step | GPU time | Cost |
|---|---|---|
| Test (Phase 3) and setup | ~1 h | ~$0.35 |
| Full run at the estimated ~850 passages/s | ~6 h | ~$2 |
| Full run at half that speed | ~12 h | ~$4 |
| Disk (60 GB, a day) | | ~$0.20 |
| Transfer in and out | | $0 |
| **Total** | | **~$3–5** |

## Later: Windows and Linux

Windows and Linux users' queries come from the Q8_0 build. Two outcomes, and the test is cheap either way:
- **Q8_0 queries work with the same bf16 document vectors.** Likely, since 8-bit is closer to bf16 than the Mac's
  4-bit is. Then one set of vectors ships to every platform. Test it with the Q8_0 reference from Phase 3 (or any
  Linux/Windows machine with Ollama), using the same eval.
- **They don't.** Then a second run with Ollama itself on the GPU (~17–28 h on a 4090, ~$6–10) makes Q8_0
  document vectors, and the packs ship one vector set per platform.

## Scripts (written)

- `library/cloud_embed.py`: `export` and `verify` on the Mac, `run` on the pod (`--device mps` for a Mac trial).
- `semantic_test.py eval --doc-vectors DIR`: scores other document vectors with the same queries, and prints a paired
  cloud − Mac table.
- **Mac trial (2026-11-26)**, 7,382 test passages on MPS, bf16 (text-only load, 271M parameters):
  - BOS and EOS are added.
  - Cosine against the Mac's nvfp4 vectors: median 0.987, 1st percentile 0.975, lowest 0.948, no NaN.
  - That is close but not identical, as expected. The 355k eval on the pod decides.
