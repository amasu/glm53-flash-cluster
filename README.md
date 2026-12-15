# GLM-5.3-Flash on 2× DGX Spark

Two-node DGX Spark cluster (head = rank 0, worker = rank 1) serving
`glm-5.3-flash` over the QSFP/RoCE fabric. **Production stack (since
2026-12-15): the 0rand TensorFold recipe** — `neko-legends/GLM-5.3-Flash-
Uncensored-EXL3` on the TensorFold runtime (TP=2, 1M-token context, latent
FP8 KV, 4 request slots), driven by 0rand's `serve.sh` rather than this
repo's compose. See the **TensorFold recipe** section below,
`recipes/tensorfold-0rand.env`, and benchmarks.md §17. This repo's vLLM TP=2
compose stacks (`nvfp4-dflash2` and the others in the table) are retained as
the rollback path; their weights were removed in the 2026-12-15 disk cleanup
and the stack files kept per policy.

## One source of code, many stacks

The whole system is **one entrypoint + one compose file + one orchestrator**,
shared by every serving stack. A stack is **pure configuration**: a
`stacks/<name>.env` file that sets the image, weights path, and every
serving flag. No code is copied, patched, or duplicated per stack.

```
docker-compose.yml      one compose file, all stacks
exec-vllm.sh            one container entrypoint, all stacks (no stack policy)
cluster.sh              one orchestrator: pick a stack, launch both ranks
watchdog.sh             auto-restart whichever stack is configured in .env
stacks/*.env            the ONLY thing that differs between stacks
```

The **nvfp4-dflash2 stack** (`STACK=nvfp4-dflash2`) was the standing config
from 2026-09-16 until the TensorFold recipe took over production on
2026-12-15: `nvidia/GLM-5.3-Flash-NVFP4` + `incoai/GLM-5.3-Flash-DFlash2`
draft on `pilcothink/vllm_spark_glm53:0.28` — 900K context, `fp8` KV 9 GiB
pin, DFlash2 k=5, **95/100** hardmode dev71/seed-42 (benchmarks.md §14). Its
weights were removed in the 2026-12-15 disk cleanup; the stack file is
retained for rollback. Port 8000 is now owned by the TensorFold stack, so
`cluster.sh preflight` refuses to start it while that runs.

The **lab-vision** stack (`glm53:lab`, lab-quant, 512K, MTP k=3, vision ON,
`fp8_ds_mla` KV 9 GiB pin, `2048/16`, `--enforce-eager`) remains a
one-command alternative: `./cluster.sh lab-vision takeover`. 2026-08-31
same-harness A/B: 92.5/100 — benchmarks.md §9.

## The stacks

| `STACK` | image | weights | profile |
|---|---|---|---|
| `lab` | `glm53:lab` | lab-quant (`WEIGHTS_DIR_LAB`) | 512K, `fp8_ds_mla` KV 10 GiB pin, MTP k=3, `1024/16`, LMO, eager — text-only standing config, 90/100 |
| `lab-vision` | `glm53:lab` | lab-quant | same as `lab` + multimodal ON (`--skip-mm-profiling` + modern `--limit-mm-per-prompt`), 9 GiB KV pin, `2048/16` batched/seqs (2026-09-03 A/B, benchmarks.md §10) — 92.5/100, one-command alternative (`./cluster.sh lab-vision takeover`) |
| `v9-512k` | `glm53:v9` | LibertAIDAI | 512K, `fp8` KV 9 GiB pin, MTP k=4, LMO — primary rollback path, 89/100 |
| `v9-262k-fp8` | `glm53:v9` | LibertAIDAI | 262K, `fp8` KV unpinned, MTP k=4, mm ON — historical A/B point |
| `v8-262k` | `glm53:v9` | LibertAIDAI | 262K, bf16 KV, MTP k=4, mm ON — day-0 bring-up, 89/100 |
| **`nvfp4-dflash2`** | `pilcothink/vllm_spark_glm53:0.28` | NVIDIA NVFP4 (`WEIGHTS_DIR_NVFP4`) + DFlash2 draft | **900K**, `fp8` KV 9 GiB pin, DFlash2 k=5 (no MTP in the checkpoint), `1024/4`, b12x backends, graphs ≤16 + async, `ESTIMATE_CUDAGRAPHS=0` — the 0rand long-context recipe; **default (`STACK=nvfp4-dflash2`), deployed 2026-09-16, 95/100 hardmode (dev71/seed-42), KV pool 1,080,115 tok = 1.20x (`benchmarks.md` §14)** |
| `nvfp4-dflash2-029` | `pilcothink/vllm_spark_glm53:0.29` | same NVFP4 + DFlash2 draft | same 900K recipe + the four new 0.29 flags (`GLM53_FUSED_DFLASH_TAPS`, `GLM53_CONTEXT_CUDA_GRAPH`, `GLM53_GROUPED_CONTEXT_STORE`, `GLM53_CONTEXT_GRAPH_CACHE_V2`) — **A/B test 2026-09-17: REJECTED, rolled back to 0.28 (`benchmarks.md` §15)** |

> The **production stack (2026-12-15)** is the 0rand TensorFold recipe, which
> is **not** a `cluster.sh` stack in this table — see the **TensorFold
> recipe** section below.

Switching stacks is a config change, not a code change:

```bash
cluster.sh <stack> takeover   # stop any running stack, then bring up <stack>
```

**Single-stack policy:** only one profile runs at a time. `down`/`takeover`
remove the vLLM-stack rank containers by explicit name (`glm53-head/worker`,
`glm53-lab-*`, `glm53-vision-*`, `vllm_glm53_*`) — they do **not** touch the
TensorFold recipe's `glm53-tf-r0`/`glm53-tf-r1` (that stack is stopped with
0rand's `serve.sh stop`). The TensorFold stack owns port 8000 on the head, so
`cluster.sh preflight` for any compose stack refuses (`port 8000 BUSY`) while
it runs.

## TensorFold recipe (production stack, 2026-12-15)

The production stack is the **0rand TensorFold recipe**. It runs under 0rand's
`scripts/serve.sh` — not this repo's `docker-compose.yml` / `exec-vllm.sh` /
`cluster.sh`. Its canonical serving config is mirrored in the repo at
`recipes/tensorfold-0rand.env` (a faithful, host-agnostic mirror of the 0rand
checkout's `config/prod.env`; re-sync when 0rand updates upstream).

| aspect | value |
|---|---|
| weights | `neko-legends/GLM-5.3-Flash-Uncensored-EXL3` @ `07135ec0…` — 92 shards (`model-00001…00092.safetensors`), 175,716,320,296 B dereferenced, HF hub-cache layout |
| drafter | `incoai/GLM-5.3-Flash-DFlash2` @ `7d74cdd8…` — 2,342,175,855 B (~2.2 GiB), **CC BY-NC-ND 4.0 (non-commercial)** |
| image | `glm53-tensorfold:dev-0rand`, id `37157ababe3c…` (24.5 GB, both nodes); built by the 0rand repo (`scripts/serve.sh build`), not `build-image.sh` |
| runtime | TensorFold, TP=2 (rank 0 head + rank 1 worker), RoCE all-gather |
| context | 1,048,576 tokens/request; latent FP8 KV; shared 1,048,576-token pool (pages of 256) |
| batching | `GLM53_TF_BATCH=4` request slots; `GLM53_TF_BATCH_RESERVE_GB=11` |
| endpoint | `127.0.0.1:8000` (loopback only; `/health`, `/v1/chat/completions`) |
| served name | `glm-5.3-flash` |
| baseline cell | **93/100 ★★★★★** hardmode, TEB `3.3.1.dev1+g6d2790b67`, 109 scenarios, seed 42, 878.5 s, 97 pass / 8 partial / 4 fail, 202/218 pts, 0 request errors — benchmarks.md §17 |

**Lifecycle** (on the head node, after `cluster.sh mirror` ships this repo):

```bash
set -a; . $REMOTE_DIR/.env; set +a
export WORKER_NCCL_IB_HCA=…        # worker's RoCE HCA names (differ from head's here)
cd ~/glm53-tensorfold-spark        # 0rand checkout, main-0rand @ 372350a
CONFIG=$REMOTE_DIR/recipes/tensorfold-0rand.env scripts/serve.sh start
```

First start ~511 s (prepares 82.2 GB/rank from the checkpoint into
`~/.cache/glm53-tf/prepared` + compiles kernels); later starts 26–32 s.
`serve.sh` also exposes `preflight | stop | status | logs | canary`.

**Weights/drafter staging**: `./fetch-weights.sh tensorfold-0rand` (hub-cache
layout, both nodes, verified). The runtime image is built by the 0rand repo,
not shipped by this script.

**1-request-slot trap** (hit 2026-12-15): if `serve.sh start` reports
`rank 0 started with 1 request slot(s), GLM53_TF_BATCH=4`, the page cache
starved the engine's load-time fit-check (only 1 sequence fit with
`GLM53_TF_BATCH_RESERVE_GB=11` kept free). Fix: `serve.sh stop`, then on
**both** nodes `sync; echo 3 | sudo -n /usr/bin/tee /proc/sys/vm/drop_caches`
(serve.sh's own `sudo -n sh -c …` form is not in sudoers; the tee form is),
then `serve.sh start` with MemFree ≥ 115 GiB → 4 slots.

## Host-agnostic

Every site-specific value (hostnames, IPs, ports, paths, interface names)
comes from `.env` — copy `example.env` → `.env`, fill it in, and deploy it in
three places:

1. next to `cluster.sh` on the orchestrator (your workstation, e.g. a Mac)
2. at `REMOTE_DIR` on the **head** node
3. at `REMOTE_DIR` on the **worker** node

The stack file (`stacks/<STACK>.env`) and the entrypoint are part of the repo
and get mirrored to both nodes by `cluster.sh mirror`. Scripts and compose
fail fast with a message naming the missing variable.

## Configuration variables

**Site values (`.env`, shared by all stacks):**

| Variable | Purpose |
|---|---|
| `STACK` | default stack (used when `cluster.sh` gets no stack argument) |
| `HEAD_HOST` | ssh address of the head node (orchestrator → head) |
| `HEAD_IP` | head IP on the fabric (rank 0 rendezvous / NCCL / VLLM_HOST_IP) |
| `WORKER_IP` | worker address as reached *from the head* (rank 1) |
| `REMOTE_DIR` | where this repo lives on both cluster nodes |
| `WEIGHTS_DIR` | LibertAIDAI weights on both nodes (v9-*/v8-* stacks) |
| `WEIGHTS_DIR_LAB` | lab-quant weights on both nodes (lab / lab-vision stacks) |
| `WEIGHTS_DIR_NVFP4` | NVIDIA NVFP4 weights on both nodes (nvfp4-dflash2 stack; `fetch-weights.sh nvidia-nvfp4`) |
| `DRAFT_DIR` | DFlash2 draft staging root on both nodes (nvfp4-dflash2 stack; contains `glm53-dflash2-orig`) |
| `VLLM_CACHE_DIR` | vLLM/HF cache dir on both nodes |
| `SERVING_PORT` | OpenAI endpoint port (default 8000) |
| `MASTER_PORT` | rendezvous port for the LibertAIDAI stacks (default 29521) |
| `MASTER_PORT_LAB` | rendezvous port for the lab stacks (default 29500) |
| `MASTER_PORT_NVFP4` | rendezvous port for the nvfp4-dflash2 stack (default 29503) |
| `IMAGE` / `LAB_IMAGE` | image tags (default `glm53:v9` / `glm53:lab`) |
| `NVFP4_IMAGE` | pilcothink 0.28 runtime tag (default `pilcothink/vllm_spark_glm53:0.28`; nvfp4-dflash2 stack) |
| `FABRIC_RANGE` | interconnect subnet, e.g. `10.0.0.0/24` |
| `IF_NAME` | fabric interface name on both nodes (`ip link`) |
| `NCCL_IB_HCA` | RoCE/IB HCA list (`ibdev2netdev`) |
| `NCCL_IB_GID_INDEX` | RoCE GID index (default 3) |

**Per-stack knobs (`stacks/<STACK>.env`)** — the only thing that differs
between stacks: `IMAGE`, `WEIGHTS_DIR`, `MASTER_PORT`, and the serving knobs
consumed by `exec-vllm.sh` (`GPU_MEMORY_UTILIZATION`, `KV_CACHE_DTYPE`,
`KV_CACHE_MEMORY_BYTES`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `BLOCK_SIZE`,
`MAX_NUM_BATCHED_TOKENS`, `MOE_BACKEND`, `SPECULATIVE_CONFIG`, `SWITCHES`,
`KERNEL_CONFIG`, `LIMIT_MM_PER_PROMPT`, …). See the header block of
`exec-vllm.sh` for the full knob list.

### Stack flags at a glance

Every knob from every `stacks/*.env`, side by side (generated from the stack
files — they remain the single source of truth). `—` = flag omitted / var
unset (the entrypoint or engine default applies; see `exec-vllm.sh`).

| knob | lab | lab-vision | v9-512k | v9-262k-fp8 | v8-262k | nvfp4-dflash2 | nvfp4-dflash2-029 |
|---|---|---|---|---|---|---|---|
| image | `glm53:lab` | `glm53:lab` | `glm53:v9` | `glm53:v9` | `glm53:v9` | `pilcothink/vllm_spark_glm53:0.28` | `pilcothink/vllm_spark_glm53:0.29` |
| gpu-mem-util | `0.90` | `0.90` | `0.90` | `0.85` | `0.85` | `0.85` | `0.88` |
| kv-cache-dtype | `fp8_ds_mla` | `fp8_ds_mla` | `fp8` | `fp8` | — (bf16) | `fp8` | `fp8` |
| kv-cache-memory-bytes | `10737418240` | `9448928000` | `9663676416` | — | — | `9663676416` | `9663676416` |
| max-model-len | `524288` | `524288` | `524288` | `262144` | `262144` | `900096` | `900096` |
| max-num-seqs | `16` | `16` | `6` | `6` | `6` | `4` | `4` |
| block-size | `256` | `256` | `2304` | `2304` | `2304` | `256` | `256` |
| max-num-batched-tokens | `1024` | `2048` | `4096` | — | — | `1024` | `1024` |
| moe-backend | — | — | `marlin` | `marlin` | `marlin` | `b12x` | `b12x` |
| linear-backend | — | — | — | — | — | `b12x` | `b12x` |
| mamba-cache-mode | — | — | — | — | — | `align` | `align` |
| dtype | — | — | — | — | — | `bfloat16` | `bfloat16` |
| max-cudagraph-capture-size | — | — | — | — | — | `16` | `16` |
| speculative | MTP k=3 | MTP k=3 | MTP k=4 | MTP k=4 | MTP k=4 | DFlash2 k=5 (`/workspace/models/glm53-dflash2-orig`, TRITON_ATTN, probabilistic/standard) | DFlash2 k=5 (`/workspace/models/glm53-dflash2-orig`, TRITON_ATTN, probabilistic/standard) |
| kernel-config | autotune/cutedsl-warmup off | same as lab | same as lab | — | — | — (recipe omits it) | — (recipe omits it) |
| limit-mm-per-prompt | — | `{"image": 4, "video": {1, 32 frames, 512×512}}` | — | — | — | — | — |
| extra flags (SWITCHES) | chunked-prefill, prefix-caching, disable-custom-all-reduce, enforce-eager, language-model-only | chunked-prefill, prefix-caching, disable-custom-all-reduce, enforce-eager, skip-mm-profiling | chunked-prefill, prefix-caching, disable-custom-all-reduce, enforce-eager, language-model-only | enforce-eager | enforce-eager | chunked-prefill, prefix-caching, async-scheduling, skip-mm-profiling, no-flashinfer-autotune | chunked-prefill, prefix-caching, async-scheduling, skip-mm-profiling, no-flashinfer-autotune |
| `VLLM_MLA_NOPE_PAD_ROPE` | `1` | `1` | — | — | — | — | — |
| `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` | — | — | — | — | — | `0` | `0` |
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | — | — | — | — | — | `1` | `1` |
| `VLLM_GLM53_SPLIT_TARGET_BLOCK_SIZE` | — | — | — | — | — | `auto` | `auto` |
| `GLM53_CONTEXT_CUDA_GRAPH` | — | — | — | — | — | — | `1` (new in 0.29) |
| `GLM53_GROUPED_CONTEXT_STORE` | — | — | — | — | — | — | `1` (new in 0.29) |
| `GLM53_FUSED_DFLASH_TAPS` | — | — | — | — | — | — | `1` (new in 0.29) |
| `GLM53_CONTEXT_GRAPH_CACHE_V2` | — | — | — | — | — | — | `0` (new in 0.29) |
| `TORCH_USE_RTLD_GLOBAL` | `1` | `1` | — | — | — | `1` | `1` |
| `TORCHINDUCTOR_COMPILE_THREADS` | — | — | — | — | — | `1` | `1` |
| `VLLM_USE_AOT_COMPILE` | `0` | `0` | — | — | — | — | — |
| `OMP_NUM_THREADS` | `4` | `4` | — | — | — | `4` | `4` |
| `FLASHINFER_DISABLE_VERSION_CHECK` | — | — | `1` | `1` | `1` | — | — |
| MASTER_PORT (rendezvous) | `29500` | `29500` | `29521` | `29521` | `29521` | `29503` | `29503` |
Common to every stack regardless of table (set in `docker-compose.yml`, not
the stack files): `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=3600`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
`TORCH_CUDA_ARCH_LIST=12.1a`, and the NCCL/RoCE fabric set
(`NCCL_CUMEM_ENABLE=0`, `NCCL_NVLS_ENABLE=0`, `NCCL_IB_*`…).

## Layout

- `docker-compose.yml` — one compose file for both ranks, all stacks
- `exec-vllm.sh` — one container entrypoint; builds the `vllm serve` argv
  entirely from environment; **contains no stack policy**
- `stacks/{lab,lab-vision,v9-512k,v9-262k-fp8,v8-262k,nvfp4-dflash2,nvfp4-dflash2-029}.env` — the stacks (029 = rejected 0.29-image A/B test, §15)
- `cluster.sh` — orchestrator: `cluster.sh [STACK] <preflight|mirror|up|down|status|logs|takeover>`
- `watchdog.sh` — probe `:SERVING_PORT`; restart via `cluster.sh takeover` (cron on the orchestrator)
- `build-image.sh` — head: build the `glm53:v9` patch chain, ship to worker
- `docker/lab-build.sh` — build `glm53:lab` from the vendored `docker/labbuild/` context, ship to worker
- `fetch-weights.sh` — head: download weights + rsync to worker + verify. Modes: `libertai` (default), `nvidia-nvfp4` (NVIDIA NVFP4 + DFlash2 draft + pilcothink image), `tensorfold-0rand` (0rand TensorFold recipe weights + drafter into the HF hub cache, both nodes; production stack)
- `recipes/tensorfold-0rand.env` — canonical config for the 0rand TensorFold recipe (production stack, 2026-12-15); a host-agnostic mirror of the 0rand checkout's `config/prod.env`, consumed as `CONFIG=` by 0rand's `serve.sh` (NOT a `cluster.sh` stack)
- `docker/labbuild/` — vendored build context for `glm53:lab` (digest-pinned base + patches + provenance)
- `diagnostics/` — host-level forensics not tied to any one stack (driver/kernel OTA
  discrepancies, freeze reports, forum-post drafts awaiting field data)
- `benchmarks.md` — investigation + benchmark log (quality, speed, pools, forensics)
- `NOTES-512k.md` — 512K upgrade notes + crash forensics + rollback
- `example.env` / `.env` — configuration templates

## Why a patched image (research, 2026-08-27)

- Model card: on GB10/sm_121 **vLLM ❌** (echoes prompt — sm_121 MLA kernel
  asserts `pe_dim==64`, model is NoPE `qk_rope_head_dim=0`); **SGLang ✅** is
  the card-blessed engine. Upstream vLLM lacks `glm5_next` (PR #53906 open).
- **tonyd2wild/GLM-5.3-Flash-NVFP4-DFlash2-2x-DGX-Spark** — world-first vLLM
  TP2 on 2× Spark, same checkpoint, day-0. Root-caused 7 day-0 bugs → patch
  chain v1→v8; validated 262K ctx, ~14.3 tok/s (bf16 KV) / ~21.8 tok/s
  (fp8 KV + MTP-4).
- `build-image.sh` assembles that chain into `glm53:v9` (adds the 512K-context
  sparse-MLA indexer CC-12.x guard from `docker/patch_v9_512k.py`).
- `glm53:lab` adds the lab-checkpoint patches (FujitsuPolycom) for the
  mixed-precision quant.

## Quick Start (from the orchestrator)

```bash
# 1. Clone and configure
git clone https://github.com/amasu/glm53-flash-cluster && cd glm53-flash-cluster
cp example.env .env
$EDITOR .env            # HEAD_HOST, HEAD_IP, WORKER_IP, REMOTE_DIR,
                        # FABRIC_RANGE, IF_NAME, NCCL_IB_HCA,
                        # STACK=nvfp4-dflash2 (default)
set -a; source .env; set +a

# 2. Mirror the repo (incl. .env + stacks/) to both nodes
./cluster.sh mirror

# 3. Get the image(s) on the head, ship to the worker
./docker/lab-build.sh            # glm53:lab (lab stacks)
./build-image.sh                 # glm53:v9  (LibertAIDAI stacks)
# pilcothink 0.28 (nvfp4-dflash2 stack) is pulled + shipped by step 4

# 4. Download weights + draft to both nodes
./fetch-weights.sh               # LibertAIDAI -> WEIGHTS_DIR
#    lab-quant -> WEIGHTS_DIR_LAB (huggingface-cli download
#    local-inference-lab/GLM-5.3-Flash-NVFP4 --revision 378ca545…)
./fetch-weights.sh nvidia-nvfp4  # NVIDIA NVFP4 -> WEIGHTS_DIR_NVFP4 +
                                 # DFlash2 draft -> DRAFT_DIR + image

# 5. Preflight, then launch the configured stack (default: nvfp4-dflash2)
./cluster.sh preflight
./cluster.sh nvfp4-dflash2 up    # or: ./cluster.sh lab-vision up, …

# 6. Watch warmup (14-21 min), then smoke-test
./cluster.sh nvfp4-dflash2 logs
curl "http://$HEAD_HOST:${SERVING_PORT:-8000}/v1/models"
```

Switching stacks (single-stack policy — stops the old one first):

```bash
./cluster.sh lab-vision takeover # switch to the vision-enabled lab profile
./cluster.sh v9-512k takeover    # rollback to the LibertAIDAI profile
```

Optionally run `watchdog.sh` from cron (`*/5 * * * *`) to auto-restart the
configured stack if the endpoint dies (it skips a live boot via container age).

> **Production stack?** The 0rand TensorFold recipe (2026-12-15) does not use
> this compose Quick Start, `cluster.sh`, or `watchdog.sh` — it runs under
> 0rand's `serve.sh` (its own systemd watchdog: `glm53-tf-watchdog.timer`).
> See the **TensorFold recipe** section and `recipes/tensorfold-0rand.env`.
> The steps below launch the repo's vLLM compose stacks (rollback /
> experimental). While the TensorFold stack runs, `cluster.sh preflight`
> refuses (`port 8000 BUSY`) and `cluster.sh down` leaves `glm53-tf-r0/r1`
> untouched.

## Changelog

Newest first. Full history: `git log --oneline` (the repo is the source of
truth; this list tracks meaningful milestones).

### 2026-12-15
- **0rand TensorFold recipe deployed as the production stack** (benchmarks.md
  §17): `neko-legends/GLM-5.3-Flash-Uncensored-EXL3` @ `07135ec0…` (92
  shards, 175.7 GB) + `incoai/GLM-5.3-Flash-DFlash2` drafter @ `7d74cdd8…`
  (CC BY-NC-ND 4.0, non-commercial) on `glm53-tensorfold:dev-0rand` (id
  `37157ababe3c…`), TensorFold runtime TP=2, 1M-token context, latent FP8 KV,
  4 request slots, RoCE all-gather, `127.0.0.1:8000`. Runs under 0rand's
  `serve.sh`, not this repo's compose. Canonical config mirrored at
  `recipes/tensorfold-0rand.env`; `fetch-weights.sh tensorfold-0rand` stages
  the weights. Baseline cell: **93/100 ★★★★★** hardmode, TEB
  `3.3.1.dev1+g6d2790b67`, 109 scenarios, seed 42, 878.5 s, 97/8/4
  (pass/partial/fail), 202/218 pts, 0 request errors. Replaces the
  `nvfp4-dflash2` stack as production; that stack's weights were removed in
  the 2026-12-15 disk cleanup, its stack file retained for rollback (port
  8000 now owned by TensorFold). Also back-filled: `GPU_MEMORY_UTILIZATION`
  0.88 → 0.85 on `nvfp4-dflash2` (2026-11-24 earlyoom mitigation, from the
  node) and the uncommitted pilcothink 0.29 A/B record (2026-09-17, REJECTED).

### 2026-09-17
- **pilcothink 0.29 A/B test — REJECTED, rolled back to 0.28** (`benchmarks.md` §15):
  upstream pushed `pilcothink/vllm_spark_glm53:0.29` (vLLM 0.29.1rc1) with four
  new GLM-5.3 runtime flags (fused DFlash2 taps + context-cudagraph path).
  New test stack `stacks/nvfp4-dflash2-029.env` (= 0.28 stack + image + the
  four flags, diff-verified; compose passthrough + `cluster.sh` allow-list
  extended; 0.29 image shipped head→worker over the fabric, 0.28 kept as
  rollback). Same-day serial A/B: boot clean (KV pool 1,080,115 tok, identical),
  throughput **flat/down** (28.2/31.5/31.3 vs 30.3/31.9/34.4 t/s c1), quality
  **90.0±0.0 vs 95/100** hardmode dev71 seed-42 (2 trials vs baseline 1;
  per-scenario 13 down / 2 up, one-sided — TC-39/TC-52/TC-88 consistent).
  `cluster.sh nvfp4-dflash2 takeover` restored 0.28; 0.29 image retained on
  both nodes for a future re-test.

### 2026-09-16
- **`nvfp4-dflash2` stack — the 0rand long-context recipe in-repo, deployed as a
  standing stack**: added `stacks/nvfp4-dflash2.env` (byte-identical recipe to
  0rand/glm-5.3-flash-nvidia-nvfp4-dflash-2x-dgx-sparks: NVIDIA official
  NVFP4 @ `09b04e5e…` + pilcothink 0.28 runtime + DFlash2 k=5 draft, 900K
  ctx, GMU 0.88, 9 GiB fp8-KV pin, `1024/4`, b12x backends, cudagraphs ≤16 +
  async, `ESTIMATE_CUDAGRAPHS=0`, `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`). To run
  it the shared code gained four optional entrypoint knobs
  (`DTYPE`, `LINEAR_BACKEND`, `MAMBA_CACHE_MODE`, `MAX_CUDAGRAPH_CAPTURE_SIZE`
  in `exec-vllm.sh`) and an optional `${DRAFT_DIR}:/workspace/models` draft
  mount in `docker-compose.yml` (dangling no-op for draft-less stacks —
  verified by dry-run; `lab-vision` / `v9-512k` still resolve unchanged).
  `fetch-weights.sh nvidia-nvfp4` stages weights + draft on both nodes and
  ships the runtime image over the fabric. `cluster.sh` allow-list +
  draft preflight extended. **Deployed 2026-09-16 via `cluster.sh
  nvfp4-dflash2 up`** (the standalone 0rand launcher on :8100 was stopped and
  retired): KV pool 1,080,115 tok = 1.20x at full context (matches the
  recipe's launch-verified profile exactly), DFlash2 engaged
  (acceptance 3.2–6.0), 95/100 hardmode / 167 pts dev71/seed-42, ~30.3 t/s
  c1 decode — full record in `benchmarks.md` §14. Also flipped the
  **default stack** to `nvfp4-dflash2` (`.env` / `example.env` /
  `cluster.sh` / docs): `./cluster.sh up` now boots the 0rand recipe;
  lab-vision stays a one-command alternative.

### 2026-09-07
- **eugr B12X post-fix image + lab checkpoint retest — PARITY, kept experimental**
  (`benchmarks.md` §13): re-ran the §11 eugr recipe after pulling
  `spark-vllm-docker` to `841fdcc` (V2 model-runner fix + **b12x O_DIRECT
  loader** + MTP-drafter MoE-backend fix, image digest `b8cffdfb`), but this
  time on **our lab checkpoint** (non-Spark = profile 5's quant, local path)
  at our 512K shape — isolating the §11 confound (they were running the
  `NVFP4-Spark` repack + a pre-fix image at 1M). Same-protocol 0rand-p4/
  dev39/seed-42: **89.0±2.8 vs profile 5's 88.5±2.1 — CIs overlap = parity**
  (and +5.0 vs §11's 84.0), so the 09-06 rejection is attributed to the
  checkpoint variant + pre-fix image, **not** the B12X pipeline. Decodes:
  23.9 prose / 24.7 code c1 (below profile 5's 25.5/28.6 at this batch),
  c16 aggregate **25.1** (best of the three), 24k-TTFT 15.4 s; the b12x
  loader cuts weight load **803 s → 60 s**. Two boot gotchas hit and fixed:
  `--language-model-only` (mm-processor OOM-killed the worker ~8 s after
  "Application startup complete" on our 512K/8G shape) and
  `--served-model-name glm-5.3-flash` (else clients 404 on the canonical
  ID). **Verdict: parity, not a win → lab-vision (profile 5) stays the
  standing production config.** The post-fix eugr stack is retained as a
  documented, one-command alternative (recipe `recipes/glm-5.3-flash-lab.yaml`
  on the head `~/eugr-spark-vllm-docker`, image cached on both nodes) — the
  right pick if/when we want the 60 s weight load, the c16 win, or a
  no-patch-chain image. Evidence in `runs/` (`bench-matrix-b12x-lab-
  20260907.txt`, `b12x-tool-eval-20260907.log` + summary).

### 2026-09-06
- **eugr/spark-vllm-docker TP2 B12X recipe test — REJECTED** (`f5378f0`,
  `benchmarks.md` §11): ran Eugr's `glm-5.3-flash` recipe (B12X attention/moe/
  linear kernels, MTP-5, 1M ctx, 10 GiB pin) end-to-end against the standing
  lab-vision. Quality **84.0±1.4 vs 88.5±2.1** (0rand-p4 dev39, CIs do not
  overlap; per-scenario 9 down / 5 up, loss concentrated in multi-turn/agentic
  scenarios), decode **−9–15%** on all probes, no prefill win after warmup.
  Confounded by their `NVFP4-Spark` repack (187.7 GB, not our lab quant). Two
  boot gotchas fixed and documented: the cached B12X image predated
  `glm5_next` (pulled fresh `:latest` = vLLM dev d20260904) and — load-bearing —
  **the worker node has no DNS/internet**, so vLLM's HF-Hub file-list
  lookup fails and rank-1 never joins NCCL world-init (head times out at 601 s):
  any HF-Hub-based serving on this fabric must set `HF_HUB_OFFLINE=1` +
  `TRANSFORMERS_OFFLINE=1` (our compose already sets both; external recipes
  need it added). Kept lab-vision as the standing config; NVFP4-Spark weights
  left in the HF cache on both nodes.
- **MTP-3 → MTP-4 A/B on lab-vision — headline-neutral + reliability, k3 kept**
  (`73e19d8`, `benchmarks.md` §12): k4 boots clean at the 9 GiB pin (pool
  1,004,358 tok vs 1,022,844). Same-protocol 0rand-p4/dev39/seed-42 2-trial:
  **88.0±0.0 vs 88.5±2.1** (−0.5, inside noise; run-to-run σ 0.0 vs 2.1),
  total points +0.5, Pass@2/Pass^2 +1.4pp, per-scenario 5 up / 3 down (net
  +0.5) — recovers TC-21/TC-40 (the §6 k3 regressions), drops TC-33/TC-68
  (known flaky). A stability gain without a headline quality win → k3 remains
  the standing value; k4 retained as a documented, validated alternative
  (one-line flip in `stacks/lab-vision.env` + mirror + takeover).

### 2026-09-03
- **`MAX_NUM_BATCHED_TOKENS` 1024 → 2048 on `lab-vision` (adopted, `63f4e02`)**
  — paired same-day A/B (serial, single-stack, harness dev39 both sides):
  **−21% 24k-prefill TTFT** (17.7 s → 13.9 s warm), decode within noise on all
  probes, tool-eval seed-42 0rand-p4 89.5±0.7 → 90.5±0.7 (flip analysis =
  noise, no category concentration), KV pool unchanged at 1,022,844 tokens
  (the fixed 9 GiB pin absorbs the extra activation scratch; 2048 does not
  OOM — 4096 remains the cliff). Full evidence: `benchmarks.md` §10 + `runs/`
  (bench-matrix logs, `ttft-probe.py`, TTFT logs, 4 tool-eval reports).
- 2026-09-03 forum sweep of the GLM-5.3-Flash ecosystem (DFlash2 drafter
  license-blocked for commercial serving, W4A16-AutoRound checkpoint queued,
  mixed-workload TTFT-alternation watch) — tracked in the `dgx-spark-llm-serving`
  skill sweep notes, not the repo.

### 2026-08-31
- **Common source code for all stacks** (`ac425d3`): one
  `docker-compose.yml` + one `exec-vllm.sh` + `stacks/<name>.env` per stack;
  per-profile entrypoint copies and the parallel `lab/` tree retired.
  `cluster.sh [STACK] <up|down|takeover|…>` selects the stack; `takeover`
  = down + port-free + drop_caches + up.
- **Default stack → `lab-vision`** (`0fb5a9c`): the actually-running
  production profile is now the repo default.
- **lab-vision profile** (`90fa73e`): vision ON per 0rand #127/#130
  (`--skip-mm-profiling` + modern `--limit-mm-per-prompt`), 9 GiB KV pin;
  `benchmarks.md` §9 + README quality-finding correction (`fdd22d3`).
- `cluster.sh up()` fail-fast node-side launch (`f360fdf`); earlyoom incident
  forensics in `NOTES-512k.md` (`784b226`); review fixes, 8 findings
  (`3cb2788`); Apache-2.0 LICENSE (`50e3444`).

### 2026-08-30
- **Lab-quant standing config** (`e01657a`): swapped
  `LibertAIDAI/GLM-5.3-Flash-NVFP4` → `local-inference-lab/GLM-5.3-Flash-NVFP4`
  mixed-precision (NVFP4 experts + MXFP8 MTP) on image `glm53:lab` —
  seed-42 hardmode 90/100, TC-81 tool-output injection fail→pass. Rollback
  path to the LibertAIDAI k=4 profile kept config-only.
- Methodology section + TL;DR rewrite in `benchmarks.md` (`31eca11`);
  0rand exact-param replica (90 vs his 91) + batched-tokens 1024 fix
  (`f019de9`).

### 2026-08-29
- Sampler A/B (greedy 89 vs t1.0 88 vs t0.6 86 → greedy stays, `f36dd62`);
  `reasoning_effort=max` addendum — 88/100, no gain over default (`30a742a`).

### 2026-08-27 → 08-28
- 512K-context upgrade + `k=4` + 9 GiB pin standing config (`951a0ce`);
  LibertAIDAI NVFP4 weights bring-up; upstream repo URL fix (`77ae486`).
- Day-0 deploy: sm_121 patch chain v1→v8 (`glm53:v9`), TP=2 on RoCE,
  262K/512K context, ~24.6 tok/s, no prompt-echo.

## Key serve flags (load-bearing — do not “clean up”)

The standing lab stack's flags live in `stacks/lab.env`; the LibertAIDAI
stacks' in `stacks/v9-*.env` / `stacks/v8-262k.env`. Why each one matters:

| flag | why |
|---|---|
| `--block-size 2304` (v9 stacks) / `256` (lab) | v9: aligner default 2176 → kpool pages tile by 32 not 64; DeepGEMM arch-12 fp8 paged-MQA needs 64-entry pages. lab: 256 is the recipe value. |
| `--gpu-memory-utilization 0.90` | with a pinned KV pool the engine skips memory profiling; 0.90 leaves activation headroom for the warmup forward (lower values just waste UMA) |
| `--kv-cache-dtype fp8` / `fp8_ds_mla` + `--kv-cache-memory-bytes …` | SM90 NoPE path dequantizes in-kernel; the pin makes the pool deterministic instead of GMU-dependent |
| `--max-model-len 524288` | 512K context; requires the image's sparse-MLA indexer CC-12.x guard |
| `--max-num-batched-tokens 4096` (v9) / `2048` (lab-vision) / `1024` (lab) | 8192 OOMs the GB10 driver at 512K shapes; 2048 is the A/B-validated value on lab-vision (−21% 24k-prefill TTFT, no OOM at the 9 GiB pin — benchmarks.md §10); 1024 is the lab-quant proven value (the gist's 4096 OOM-kills the head worker on this quant) |
| `--kernel-config '{…autotune…:false}'` | autotune/cutedsl-warmup scratch at 512K shapes OOMs (`NV_ERR_NO_MEMORY`) |
| `--speculative-config mtp/k` | MTP is lossless vs k; k is a speed knob. k=4 on the LibertAIDAI stacks, k=3 on the lab stack (benchmarks.md §6) |
| `--language-model-only` | drops the ~15.7 GiB multimodal front-end; without it the pinned-KV + gm-0.90 profile OOMs at warmup on the 121.69 GiB UMA line. lab-vision turns this back on (see `stacks/lab-vision.env`) |
| `--moe-backend marlin` | card's known-good sm_121 fallback (LibertAIDAI stacks) |
| `--enforce-eager` | CUDA graphs unvalidated on this arch; also a quality finding for the lab quant. MTP still engages |
| `--tool-call-parser glm47` | `glm` fails SILENTLY (empty content, tool_calls null) |
| `--reasoning-parser glm45` | without it trace lands in `content` with bare `</think>` |
| `--skip-mm-profiling` + modern `--limit-mm-per-prompt` (lab-vision) | vision tower ~60K KV tokens instead of ~300K; legacy `{"video": 1}` format is rejected by this build |
| `NCCL_CUMEM_ENABLE=0 NCCL_NVLS_ENABLE=0` | unvalidated on consumer Blackwell / unified memory |
| `VLLM_ENGINE_READY_TIMEOUT_S=3600` | 320B MoE warmup; else killed mid-init |

Thinking ON by default (effort max). Per-request off:
`"chat_template_kwargs": {"enable_thinking": false}` (max_tokens includes
reasoning tokens). Reasoning effort: `chat_template_kwargs.reasoning_effort`
= low|high|max.

## Ops rules (hard-won, from reference deploy + NVIDIA forums)

- Launch order: worker rank 1 → wait ~20 s → head rank 0 (mp executor rendezvous)
- Tear down BOTH ranks before any relaunch; capture `docker logs` before removing
- Two consecutive unexplained rank deaths = stop and diagnose, never crash-loop
- Forum-documented failure classes: TP2 node-drop after first prompt (#358755);
  total host freeze during heavy multi-node prefill (#376882) → keep MTU 9000,
  cap context at 262K on day 1, drop_caches before launches (done by `takeover`)
- KV headroom: local weights both nodes = +33% vs NFS; fp8 KV + pinned pool
  is the standing default (see `benchmarks.md` for the pin-size vs draft-depth
  trade)

## Credits

This repo is an orchestration layer on top of the day-0 work of others — the
sm_121 patch chain, the debugging knowledge, and the failure folklore all come
from these sources:

**Patches & reference deploy**

- [tonyd2wild/GLM-5.3-Flash-NVFP4-DFlash2-2x-DGX-Spark](https://github.com/tonyd2wild/GLM-5.3-Flash-NVFP4-DFlash2-2x-DGX-Spark)
  — world-first vLLM TP=2 on 2× DGX Spark. Built the v1→v8 sm_121 patch chain
  that `build-image.sh` assembles. Their repo is also the source of the ops
  rules in this README.
- Day-0 base image [`vllm/vllm-openai:glm53-flash-arm64-cu130`](https://hub.docker.com/r/vllm/vllm-openai)
  and upstream [vLLM PR #53906](https://github.com/vllm-project/vllm/pull/53906)
  (`glm5_next` architecture support).
- [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) — the b12x
  Spark serving stack; its GLM-5.3-Flash TP2 recipe was tested end-to-end on
  this 2-node rig on 2026-09-06 and rejected (quality and speed below the
  standing lab-vision — `benchmarks.md` §11).

**Checkpoints & quantizations**

- Upstream model: [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
  (320B MoE, released 2026-08-26).
- [nvidia/GLM-5.3-Flash-NVFP4](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4)
  — NVIDIA's official NVFP4 quant, the checkpoint behind the standing
  `nvfp4-dflash2` stack (rev `09b04e5e…`, staged by `fetch-weights.sh
  nvidia-nvfp4`). Ships no MTP/nextn tensors — hence the draft below.
- [LibertAIDAI/GLM-5.3-Flash-NVFP4](https://huggingface.co/LibertAIDAI/GLM-5.3-Flash-NVFP4)
  — uniform NVFP4 quant staged by `fetch-weights.sh` (the v9-*/v8-* stacks).
- [local-inference-lab/GLM-5.3-Flash-NVFP4](https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4)
  — mixed-precision quant behind the lab stacks.
- [0rand/glm-5.3-flash-nvfp4-2x-dgx-sparks](https://github.com/0rand/glm-5.3-flash-nvfp4-2x-dgx-sparks)
  — packaging of the lab quant for 2× Spark.

**DFlash2 draft & the nvfp4-dflash2 runtime (the standing default)**

- [0rand/glm-5.3-flash-nvidia-nvfp4-dflash-2x-dgx-sparks](https://github.com/0rand/glm-5.3-flash-nvidia-nvfp4-dflash-2x-dgx-sparks)
  — the long-context recipe (`stacks/nvfp4-dflash2.env` is byte-identical to
  it): NVIDIA official NVFP4 + DFlash2 k=5, 900K ctx, cudagraphs + async
  scheduling on the 0.28 runtime. The stack header documents the provenance
  and the launch-verified profile (95/100 hardmode on this rig).
- [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
  — the mandatory speculative draft for the official NVFP4 checkpoint (it
  ships zero MTP tensors). **License note: CC BY-NC-ND 4.0 — non-commercial
  serving only**; commercial licensing via Inco AI (inco.ai).
- [pilcothink/vllm_spark_glm53:0.28](https://hub.docker.com/r/pilcothink/vllm_spark_glm53)
  — the 0.28 runtime image that ships the b12x MoE/linear backends and the
  DFlash2 method the standing stack runs on.

**512K-context & lab-quant recipes**

- NVIDIA forum thread
  [GLM-5.3-Flash: 320B total parameters / 18B active](https://forums.developer.nvidia.com/t/glm-5-3-flash-320b-total-parameters-18b-active/381350):
  post 55 (0rand) — 512K-context recipe; post #124 — the `1024/16` sizing;
  posts #127/#130 — the lab-vision mm config.
- [FujitsuPolycom/glm53-flash-tp2-spark](https://github.com/FujitsuPolycom/glm53-flash-tp2-spark)
  (Apache-2.0) — the `sparse_attn_indexer*.patch` pair (CC-12.x guard) and the
  `model.patch` + `modelopt.patch` lab-checkpoint patches, vendored in
  `docker/labbuild/` and mirrored by `docker/patch_v9_512k.py`.
- **kilork** — the `local-inference-lab` mixed-precision recipe
  ([gist](https://gist.github.com/kilork/a887667f4f423b7cc324859cd5e32ebd),
  92/100 hardmode, incl. the `--enforce-eager` quality finding) and the
  [sm121-launcher](https://git.kilork.org/kilork/sm121-launcher) whose
  `recipe.toml` the vendored lab build context mirrors
  (`docker/labbuild/README.md`).
- [kingjones30/GLM-5.3-Flash-2x-DGX-Spark](https://github.com/kingjones30/GLM-5.3-Flash-2x-DGX-Spark)
  — the NoPE-MLA rope-pad + sm120 topk mod (`patch_mla.py`, vendored in
  `docker/labbuild/`; engaged via `VLLM_MLA_NOPE_PAD_ROPE=1`).

**Benchmark harness**

- [SeraphimSerapis/tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench)
  — the harness behind every quality score in this repo (seed-42 hardmode,
  88 scenarios).

**NVIDIA DGX Spark / GB10 forum threads** (failure classes that shaped the ops
rules — launch order, both-rank teardown, no crash-looping):

- [TP=2 node-drop after the first prompt](https://forums.developer.nvidia.com/t/two-spark-cluster-with-vllm-using-tensor-parallel-size-2-causes-one-node-to-drop-while-the-others-gpu-goes-100-forever/358755)
- [Total host freeze during multi-node TP=2 prefill](https://forums.developer.nvidia.com/t/total-host-freeze-not-process-hang-during-multi-node-tp-2-vllm-prefill-on-2x-dgx-spark-gb10-zero-forensic-trace-across-kdump-watchdogs-netconsole/376882)

More GB10 collective wisdom: the
[DGX Spark / GB10 forum category](https://forums.developer.nvidia.com/c/accelerated-computing/dgx-spark-gb10/719).
