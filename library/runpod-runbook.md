# Runpod runbook: embed the library with `cloud_embed.py`

Step-by-step commands for the plan in [CLOUD_EMBEDDING.md](CLOUD_EMBEDDING.md). Mac commands run from the repo
root; pod commands run in the pod's SSH shell. Budget: about $3–5, ceiling $10. Two sittings: the **test** (about
1 hour, needs you there) and the **full run** (overnight, unattended).

`<IP>` and `<PORT>` are the pod's public SSH address (step 3). Set them once per Mac terminal:

```sh
export POD_IP=<IP> POD_PORT=<PORT>
alias pod='ssh -p $POD_PORT root@$POD_IP'
```

### Getting into the pod

`pod` isn't a program. It's a shortcut (a shell alias) for `ssh -p $POD_PORT root@$POD_IP`, set by the lines above.
It exists only in the terminal window where you ran them, so run them again in a new window. Or skip it and type the
ssh command itself, from any Mac terminal:

```sh
ssh root@<IP> -p <PORT>
```

No password: it uses your SSH key (step 2). The first time, ssh asks whether to trust the pod's host key; answer
`yes`. When the prompt changes to something like `root@d608641958f7:~#`, you're on the pod, and everything you type
runs there, not on the Mac. The Python environment turns on by itself at login (step 4 adds it to `~/.bashrc`).

`pod '<command>'` runs one command on the pod and comes back, e.g. `pod nvidia-smi`.

Long jobs run inside **tmux**, so they keep going when the connection drops or the laptop sleeps:

| To | Type |
|---|---|
| Start a session (on the pod) | `tmux new -s embed` |
| Leave it running | `Ctrl-b`, let go, then `d` |
| Go back in (after ssh-ing in again) | `tmux attach -t embed` |
| Leave the pod, back to the Mac | `exit`, or `Ctrl-d` |

Leave tmux with `Ctrl-b d` first. `exit` or `Ctrl-d` typed *inside* tmux closes that session and stops the job in it.

---

## 1. Export on the Mac (~20 min, free)

Don't rebuild any library source between now and step 9. The vectors belong to this exact build (the passage ids),
and `verify` refuses a mismatch.

```sh
caffeinate -i .venv/bin/python library/cloud_embed.py export
```

This writes `embeddings.noindex/cloud/` (~5.4 GB):
- `shards/test_000…003.jsonl.gz`: the 355k passages the eval has Mac vectors for
- `shards/shard_000…180.jsonl.gz`: all 18.1M passages
- `manifest.json`: counts, a hash of the ids, the prompts, and the pinned Ollama model digest
- `cloud_embed.py`: a copy of the script, for the pod

Check that its last line says `done: 18,079,966 passages …`, and that the manifest has the Ollama digest
(`grep digest embeddings.noindex/cloud/manifest.json`). If the digest is missing, Ollama wasn't running: start it and
export again.

## 2. Runpod account (once, ~10 min)

1. Sign up at runpod.io. **Billing → add $15** (prepaid; covers the test, the run and a retry).
2. Add your SSH public key, so pods let you in with `ssh` and `rsync`. If `~/.ssh/id_ed25519.pub` doesn't exist,
   make a key first: `ssh-keygen -t ed25519`.

   Copy the public key to the clipboard, without the comment at the end of the line (it often holds your email or
   computer name, and Runpod doesn't need it):

   ```sh
   cut -d' ' -f1,2 ~/.ssh/id_ed25519.pub | pbcopy
   ```

   In the console: **Settings → SSH Public Keys**, paste on a new line, **Update Public Key**. It's the `.pub`
   file only: never paste `~/.ssh/id_ed25519` (no `.pub`), which is the private key.

   Pods get the keys that were saved when the pod was created. If you add a key later, rent a new pod.

## 3. Rent the pod (~5 min)

**Pods → Deploy:**
- **Community Cloud**, GPU **RTX 4090** (24 GB), about $0.34/hr. If Community has none, **Secure Cloud** 4090 is
  about $0.89/hr (used on 2026-11-27, when Community had none). **On-Demand**, not Spot: an interruption during the
  test costs more evening than spot saves in cents.
- Template: **Runpod PyTorch** (any recent CUDA 12 one).
- **Edit Template**: Container Disk **30 GB**, Volume Disk **60 GB** (mounted at `/workspace`). Keep TCP port 22
  exposed (the template does by default).
- Deploy. When it's running, open **Connect** and copy the line under **SSH over exposed TCP**, e.g.
  `ssh root@203.0.113.7 -p 40123 -i ~/.ssh/id_ed25519`. That line gives `<IP>` and `<PORT>`.
  (The other one, `ssh …@ssh.runpod.io`, can't copy files. Use the exposed TCP one.)

Billing runs from now until you **terminate** the pod (step 10).

## 4. Set up the pod (~5 min)

```sh
pod   # from the Mac; the rest of this step runs on the pod
apt-get update -qq && apt-get install -y -qq rsync tmux
command -v uv || pip install -q --break-system-packages uv   # the Runpod PyTorch image already has uv
uv venv /workspace/venv -p 3.12
source /workspace/venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install "sentence-transformers>=6.1" "transformers>=5.19" pillow numpy
echo 'source /workspace/venv/bin/activate; export HF_HOME=/workspace/hf' >> ~/.bashrc
source ~/.bashrc
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
```

The last line should print an RTX 4090. If torch says CUDA isn't available, `nvidia-smi` shows which CUDA the driver
supports. Use the matching index instead of `cu128` (e.g. `cu126`).

The model needs torchvision and Pillow even for text, because it loads its image processor. It is not gated, so no
Hugging Face login is needed.

## 5. Upload (~5–15 min)

From the Mac:

```sh
rsync -avP -e "ssh -p $POD_PORT" embeddings.noindex/cloud/ root@$POD_IP:/workspace/cloud/
```

If it stops, run it again; it continues where it was.

## 6. The test: Mac parity (~30 min, ~$0.20)

On the pod, inside tmux, so a dropped connection doesn't stop it:

```sh
tmux new -s embed
cd /workspace/cloud && python cloud_embed.py run --group test 2>&1 | tee -a test.log
```

Check the first lines:
- `… {'torch.bfloat16'} …`: weights in bf16. It stops by itself on fp16.
- `tokens of a sample: first [2, …] last […, 1]`: shows whether a BOS (2) and an EOS (1) are added.
  The Mac trial showed both (`first [2, …]`, `last […, 1]`). The eval below decides whether that matches the Mac.
- per shard: `test_000: 100,000 in … s (…/s); … left, about … h; GPU memory peak … GB`

**Speed and batch size.** Batches are sized by tokens (`--tokens`, default 65,536 = passages × the longest one in
the batch), so long passages get small batches. A batch that still runs out of memory is split in half and retried.
Measured on the Secure 4090 (2026-11-27): about 360 passages/s on typical passages, peak 8.7 GB, and a bigger budget
isn't faster (the model's fp32 norm steps are the limit, not memory). A shard that didn't finish just runs again.

Detach with `Ctrl-b d`; reattach with `tmux attach -t embed`.

When it prints `done`, on the Mac:

```sh
rsync -avP -e "ssh -p $POD_PORT" 'root@'$POD_IP':/workspace/cloud/out/test_*' embeddings.noindex/cloud/out/
.venv/bin/python library/cloud_embed.py verify --group test
.venv/bin/python -u library/semantic_test.py eval --doc-vectors embeddings.noindex/cloud/test-vectors
```

`verify` checks every passage has one finite unit-length vector and merges them into `cloud/test-vectors/`.
The eval needs Ollama running with the chat model; it judges any new passages the cloud vectors bring up. It
prints:
1. **The cosine line**: cloud vs Mac, the same passages, 256 numbers. The Mac trial gave a median of 0.987 and a 1st
   percentile of 0.975 (bf16 against the Mac's 4-bit build). Expect about the same. NaN must be 0.
2. The usual tables, now for the cloud vectors.
3. **The last table: cloud − Mac, paired**, per method.

**Go** when `vector 256d int8` and `hybrid 1:1` show no drop whose ± margin excludes 0 (e.g. `-0.01 ±0.03` is fine;
`-0.06 ±0.03` is not). Cloud being better is fine too.

**No-go** usually means a mismatch, not the GPU:
- Tokens: Ollama may add a BOS and no EOS, or the other way round.
- Prompt text: compare the shard lines with `DOC_PROMPT` in `semantic_test.py`.

Note what failed, terminate the pod (step 10) and fix it at leisure. A pod is cheap to rent again.

## 7. The full run (~14 h at 360/s, ~$12.50 on a Secure 4090)

On the pod, in tmux:

```sh
tmux attach -t embed   # or: tmux new -s embed
cd /workspace/cloud && python cloud_embed.py run --group shard 2>&1 | tee -a run.log
```

Detach (`Ctrl-b d`) and close the laptop if you like; the pod runs on. To check it later:
`pod tail -n 2 /workspace/cloud/run.log` (progress and time left), or
`pod 'ls /workspace/cloud/out/shard_*.done | wc -l'` (181 when done).

If the pod restarts or the process dies, run the same command again. Finished shards are skipped, and at most one
shard's work (~2 min) is lost.

## 8. Download (~10 min, any time; again at the end)

From the Mac, as often as you like during the run (only new files are copied):

```sh
rsync -avP -e "ssh -p $POD_PORT" 'root@'$POD_IP':/workspace/cloud/out/' embeddings.noindex/cloud/out/
```

About 9.3 GB in all. Run it once more after `done`, and check that it copies nothing new.

## 9. Verify on the Mac (~5 min)

```sh
.venv/bin/python library/cloud_embed.py verify --group shard
```

It says `verified 18,079,966 vectors (181 shards): embeddings.noindex/library-<hash>`. That folder (`ids.u32`,
`vectors.f16`, `meta.json`) is the result. If it lists shards `not done`, run step 7 again for them, then steps 8–9.

## 10. Terminate the pod

Do this only after step 9 says verified:

**Pods → ⋮ → Terminate** (not Stop: a stopped pod's 60 GB disk keeps billing, about $0.20/day). Then check that
**Billing** shows the balance no longer going down.

You can delete `embeddings.noindex/cloud/shards/` (5.4 GB) and `cloud/out/` (9.3 GB) once the merged folder is
verified and backed up as you'd like.

---

## Trial run on a Mac (optional, no pod)

`run --device mps` runs the GPU side on Apple silicon. It's slow, but it checks the model loads and the outputs
are sane:

```sh
uv venv /tmp/st-venv -p 3.12
VIRTUAL_ENV=/tmp/st-venv uv pip install torch torchvision "sentence-transformers>=6.1" "transformers>=5.19" pillow numpy
.venv/bin/python library/cloud_embed.py export --dir /tmp/cloud-trial --limit 200000 --shard-size 50000
/tmp/st-venv/bin/python library/cloud_embed.py run --dir /tmp/cloud-trial --group test --device mps --tokens 16384
```

## When something goes wrong

| Symptom | Do |
|---|---|
| `ssh: connection refused` | Pod still starting, or you used the `ssh.runpod.io` line. Use **SSH over exposed TCP**. |
| `rsync: command not found` on the pod | `apt-get install -y rsync` (step 4) |
| `torch.cuda.is_available()` is False | The CUDA index in step 4 is newer than the driver: use the one `nvidia-smi` supports |
| `CUDA out of memory` (not just a split note) | `--tokens 32768`, run again |
| `the model returned NaN` | Check the `dtype` line at the start: it must be bfloat16. A smaller batch won't fix it |
| `verify`: `ids differ from the export's` | The library was rebuilt after export: export, upload and run again |
| Pod disappeared (Community host went away) | Rent a new one, steps 3–5, then 7: finished shards you downloaded can be uploaded too (`rsync` `out/` up) |
