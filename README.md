# libosmos

**Run big models on your own machine, fast, at low power, and get the same answer every time.**

libosmos is a local LLM engine written from scratch in C, HIP, and CUDA for **AMD Strix Halo (128 GB)** and **NVIDIA Blackwell / CUDA GPUs**. It's built for people with one good machine who want to see how far it can actually go: from a 1.7B helper that fits almost anywhere to a 768B model streamed off your SSD, with up to 1M tokens of context.

It speaks both the OpenAI and Anthropic Messages APIs (including tool calling, vision, thinking budgets, and strict JSON Schema / `tool_choice` constrained decoding), so the chat UIs and coding agents you already use — including Claude Code — can point straight at it, several at a time. There is no Python, rocBLAS, or cuBLAS in the serving path.

**Speed never changes the answer.** On the same machine with the same settings, you get the exact same tokens whether you run one chat or sixteen concurrent agents, speculative drafting on or off, single- or multi-GPU, or `140W` performance vs `70W` low power. We call that **0-ULP bit-exact**: not "close enough", identical down to the last bit.

New here? Follow the [quick start](#quick-start). Want numbers first? Jump to [performance](#performance) (split into [Performance (140W)](#performance-140w) and [Low Power (70W)](#low-power-70w)). Curious what's under the hood? Read [how it works](#how-it-works).

---

## Quick start

### 1. Setup

**AMD Strix Halo (128 GB, Linux, ROCm / HIP 7.15+):**

Linux only lets the GPU allocate part of system memory by default. Raise the TTM cap to ~113 GiB so the bigger models fit, then reboot once:

```sh
echo 'options ttm pages_limit=29637704' | sudo tee /etc/modprobe.d/ttm.conf
```

> Use AMD's ROCm with clang 22 or newer: Fedora 44's own packages (clang 20) build kernels that give wrong results, so the build refuses them ([#193](https://github.com/mrsirg97-rgb/libosmos/issues/193)). Install AMD's and build with `ROCM=<its root>`. Avoid ROCm 7.2 / HIP 7.2 (triggers false `f16` range overflows). On Linux 7.4, upstream `amdxdna` fails NPU dma-buf launches with `-EFAULT` before kernel commit `e32e83a6c5ec` ([#188](https://github.com/mrsirg97-rgb/libosmos/issues/188)); upgrade your kernel or leave `"npu"` out of `osmos.json`. Also give the box room to breathe — a flat desk during long runs can thermally throttle the GPU down to ~925 MHz instead of ~2.6 GHz.

Clone the repo and run `--doctor`. It checks ROCm and its compiler, the memory limit, `O_DIRECT`, power profile, and disk before you download anything huge:

```sh
git clone --recursive https://github.com/mrsirg97-rgb/libosmos.git
cd libosmos
python3 tools/install/osmos_install.py --doctor
```

**NVIDIA Blackwell / CUDA (`sm_120`, CUDA 13.0 + Clang 20+):**

Pick a `<pack>` below, then build the CUDA worker and point `osmos-api` at it:

```sh
git clone --recursive https://github.com/mrsirg97-rgb/libosmos.git
cd libosmos
make -j12 cuda cuda-serve api
python3 tools/install/osmos_install.py <pack> --no-build
./bin/osmos-api --engine bin/cuda/osmos-serve --config ~/Models/osmos/<pack>
```

On Strix Halo or Gorgon Halo you can skip the compiler and ROCm: [docker/](docker/README.md) has a prebuilt container with a Compose file, NPU included.

### 2. Install a model and start serving

A *pack* is a model paired with the drafter, memory layout, and sampling defaults we actually tested on it. If you're not sure where to start:

- **Just kicking the tires:** `osmos1.7b-q4` is a 1.3 GB download and runs at about 160 tok/s even on low power.
- **Strix Halo, 128 GB:** `nemochonk-nano --q8-dense` — a 95B model that sits completely in memory with 1M context.
- **One 32 GB GPU (e.g. RTX 5090):** `muse-glimmer-1.5` (dense 30B with vision) or `nemochonk-nano-liberated-q1` (95B with Q4 KV).

The installer builds the engine, pulls the pack, checks SHA-256 hashes, writes `osmos.json`, and starts serving on `http://127.0.0.1:8091`:

```sh
# List every pack, size, and optional flag
python3 tools/install/osmos_install.py --list

# Start small
python3 tools/install/osmos_install.py osmos1.7b-q4 --serve

# Then go bigger
python3 tools/install/osmos_install.py nemochonk-nano --q8-dense --serve
```

Here are the main starting points, roughly smallest to largest (all packs accept `--serve`, `--have <dir>` to reuse existing GGUFs, and `--rig`):

| Pack | Model | Size | Context | Good for |
| --- | --- | ---: | ---: | --- |
| `osmos1.7b-q4` | osmos1.7b (`Q4_0-QAT` + DFlash2) | 1.3 GB | 512K | Fast local helper / smoke testing |
| `minicpm5` | MiniCPM5-15B-A2.5B (`Q8_0` + DSpark) | 16.8 GB | 512K | Snappy all-resident small MoE |
| `muse-glimmer-1.5` | Muse-Glimmer-1.5 30B (dense + DFlash2) | 17.6 GB | 1M | Dense 30B quality + vision |
| `inkling-2-mini` | Inkling-2-Mini 26B (`NVFP4`/`MXFP8` + DSpark) | 20.0 GB | 1M | All-resident 1M coding |
| `nemochonk-nano-liberated-q1` | NemoChonk-Nano 95B (`IQ1_M` + Q4 KV) | 31.0 GB | 1M | 95B on a single 32 GB GPU |
| `qwen4-35b-a3b-q4` | Qwen4-35B-A3B (`Q4_K_M` + SSD Engram) | 64.6 GB | 1M | Fast multi-agent coding (`-gsq-iq3xxs`, `-fp8`, `osmos35b` too) |
| `nemochonk-nano --q8-dense` | NemoChonk-Nano 95B (Mistral 5) | 61.6 GB | 1M | Daily-driver 95B on Strix Halo / 2×5090 |
| `hy4.1-flash` | Hy4.1-Flash 180B-A12B (lossless INT4 + DFly2.1 + Engram) | 217.0 GB | 1M | Lossless 180B latent MoE on Strix Halo / 1–2×5090 |
| `osmos-evo-1214-s --q5k-dense` | DeepSeek-V4.1-1214 768B (128 GB Halo edition) | 336.4 GB | 1M | Flagship 768B streamed from NVMe |

<details>
<summary>All 21 installable packs (sorted by download size, with VRAM &amp; add-on flags)</summary>

Sizes are total base downloads (`weights + Engram` noted where a large Engram table streams from NVMe rather than living in RAM). **Min GPU** is the VRAM floor to start the pack, not its disk size. On top of the pack-specific flags below, dynamic `--q8-dense`, `--q5k-dense`, `--int4` / `--int4-dense`, `--adapter`, `--serve`, `--have <dir>`, and `--rig` work across packs.

| Pack | Model &amp; Format | Download | Min GPU | Context | Pack Add-Ons |
| --- | --- | ---: | ---: | ---: | --- |
| `osmos1.7b-q4` | LFM3 1.7B (`Q4_0-QAT` + DFlash2 + LSA) | 1.3 GB | 8 GiB | 512K | — |
| `osmos1.7b-q8` | LFM3 1.7B (`Q8_0` + DFlash2 + LSA) | 2.0 GB | 9 GiB | 512K | `--npu` |
| `inkling-2-mini-liberated-s` | Inkling-2-Mini 26B (`Q2_0`-hybrid, liberated) | 12.5 GB | 7 GiB | 1M | — |
| `minicpm5` | MiniCPM5-15B-A2.5B (`Q8_0` + DSpark) | 16.8 GB | 14 GiB | 512K | — |
| `muse-glimmer-1.5` | Muse-Glimmer-1.5 30B (dense W4A8 + DFlash2) | 17.6 GB | 25 GiB | 1M | `--vision`, `--liberated`, `--npu` |
| `inkling-2-mini` | Inkling-2-Mini 26B (`NVFP4`/`MXFP8` + DSpark) | 20.0 GB | 10 GiB | 1M | — |
| `inkling-2-mini-liberated` | Inkling-2-Mini 26B (liberated `s3bo2a10`) | 20.0 GB | 10 GiB | 1M | — |
| `nemochonk-nano-liberated-q1` | NemoChonk-Nano 95B (`IQ1_M` QAT + Q4 KV, liberated) | 31.0 GB | 22 GiB | 1M | `--q5k-dense`, `--q8-dense`, `--vision`, `--npu` |
| `qwen4-35b-a3b-gsq-iq3xxs` | Qwen4-35B-A3B (`GSQ-RCO IQ3_XXS` + BF16 Engram) | 56.5 GB *(15.5 + 41E)* | 22 GiB | 1M | `--dflash2`, `--vision`, `--recur` |
| `osmos35b` | osmos35b 35B (`Q2_0-QAT` post-trained Qwen4 + Engram) | 57.5 GB *(16.6 + 41E)* | 25 GiB | 1M | `--dflash2`, `--vision`, `--recur` |
| `nemochonk-nano` | NemoChonk-Nano 95B (lossless `MXFP4` + `MXFP8` + `BF16`) | 58.5 GB | 22 GiB | 1M | `--q8-dense`, `--vision`, `--npu` |
| `nemochonk-nano-liberated` | NemoChonk-Nano 95B (liberated lossless `MXFP4`) | 58.5 GB | 22 GiB | 1M | `--q5k-dense`, `--q8-dense`, `--vision`, `--npu` |
| `qwen4-35b-a3b-q4` | Qwen4-35B-A3B (`UD-Q4_K_M` + BF16 Engram) | 64.6 GB *(23.7 + 41E)* | 22 GiB | 1M | `--dflash2`, `--vision`, `--recur` |
| `qwen4-35b-a3b-fp8` | Qwen4-35B-A3B (lossless `FP8` + BF16 Engram) | 80.8 GB *(39.8 + 41E)* | 30 GiB | 1M | `--dflash2`, `--vision`, `--recur`, `--liberated` |
| `osmos-evo-inkling` | Inkling-2-Small (`UD-IQ1_S`/`IQ2_S` + DSpark, streamed) | 159.5 GB | 21 GiB | 512K | — |
| `hy4.1-flash` | Hy4.1-Flash 180B-A12B (lossless `INT4` + DFly2.1 + Engram) | 217.0 GB | 26 GiB | 1M | — |
| `nemochonk-flash` | NemoChonk-Flash 422B-A24B (lossless `MXFP4`, streamed) | 254.9 GB | 59 GiB | 1M | `--q5k-dense`, `--q8-dense`, `--vision` |
| `osmos-evo-1214-s` | DeepSeek-V4.1-1214 768B (128 GB Halo edition + Engram) | 332.1 GB *(129.4 + 203E)* | 26 GiB | 1M | `--q5k-dense`, `--liberated`, `--npu` |
| `ud-iq1_m-1214` | DeepSeek-V4.1-1214 768B (Unsloth `UD-IQ1_M` + Engram) | 347.2 GB *(144.5 + 203E)* | 28 GiB | 1M | `--q5k-dense`, `--liberated`, `--npu` |
| `osmos-evo-1214` | DeepSeek-V4.1-1214 768B (zero 1-bit `IQ2`/`Q2` + Engram) | 362.3 GB *(159.5 + 203E)* | 28 GiB | 1M | `--q5k-dense`, `--liberated`, `--npu` |
| `ud-q2_k_xl-1214` | DeepSeek-V4.1-1214 768B (Unsloth `UD-Q2_K_XL` + Engram) | 407.1 GB *(204.3 + 203E)* | 31 GiB | 1M | `--q5k-dense`, `--liberated`, `--npu` |

Aliases: `osmos1.7b` / `vibes1.7b` → `osmos1.7b-q8`, `qwen4-35b-a3b` → `qwen4-35b-a3b-q4`. For a 100% lossless 502 GB DeepSeek-V4.1-1214 pack converted directly from upstream safetensors, see `tools/convert/ds4_lossless_gguf.py`.

</details>

Nemotron-Labs-Cascade-3-30B-A3B (Mamba-2, attention and MoE; 18.9 GB) runs on Strix Halo from its own engine process, experimental and not an installer pack: [tools/cascade3](tools/cascade3/README.md). It decodes at 62 tok/s without a drafter (140W and 70W) and reads a cold prompt of 4K / 32K / 131K tokens at 2,855 / 2,619 / 1,882 tok/s at 140W and 2,294 / 2,029 / 1,334 at 70W (v0.40.0, ROCm 10.1), one conversation at a time. For coding and several agents, `qwen4-35b-a3b-q4` is the better pick.

#### NPU

`--npu` shares the work between the GPU and the NPU. **On Strix Halo, both busy at once can hang or reset the machine, and may corrupt the NPU's results** ([ROCm/TheRock#8709](https://github.com/ROCm/TheRock/issues/8709)). Save your work first, and leave `--npu` off where a crash or a wrong answer matters.

- **Firmware:** osmos refuses power firmware (PMFW) older than 10.100.8.0, AMD's fix, which comes in a BIOS update from the maker of your PC. `python3 tools/install/osmos_install.py --doctor` shows your version. `OSMOS_NPU_OLD_FIRMWARE=1` overrides the check.
- **Newer firmware lowers the risk, it does not remove it:** our own Strix Halo, on 10.100.14.0, logged the issue's error once under GPU and NPU load. It did not hang. There is a report of hangs on 100.16.0.
- **Check yours:** `sudo journalctl -k | grep -E "MC28_STATUS|data fabric sync flood"` prints nothing on a machine that has not hit it.

### 3. Connect your client

Once the server is up, point any OpenAI-compatible client at it (OpenCode, Cline, Roo Code, Aider, Continue, Open WebUI, [rig](https://github.com/mrsirg97-rgb/rig), or any OpenAI SDK):

- **Base URL:** `http://127.0.0.1:8091/v1`
- **API Key:** `local` *(not required on localhost)*
- **Model ID:** `osmos-<pack>` *(check `GET /v1/models` — also exposes per-family `osmos.capabilities`)*

```sh
curl http://127.0.0.1:8091/v1/models

curl http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"osmos-nemochonk-nano","messages":[{"role":"user","content":"Write a Python fibonacci function."}]}'
```

Restart or sanity-check an installed pack anytime with `./bin/osmos-api --config ~/Models/osmos/<pack> [--check]`. For browser UIs, reverse proxies, or LAN access, pass `--allow-origin <origin>`, `--allow-host <host[:port]>`, and `--host 0.0.0.0 --api-key <secret>` (or `OSMOS_API_KEY`).

`osmos-api` also serves Anthropic-compatible **`POST /v1/messages`** (streaming SSE + non-streaming JSON, tool use, strict schemas via `output_config.format`, extended thinking, base64 vision) and **`POST /v1/messages/count_tokens`** (accepting `x-api-key` or `Authorization: Bearer`), so Claude Code and Anthropic SDKs can point `ANTHROPIC_BASE_URL=http://127.0.0.1:8091` straight at it. Per-request hard thinking caps work via `reasoning_budget_tokens` (OpenAI) or `thinking.budget_tokens` (OpenAI & Anthropic).

<details>
<summary><code>osmos-api</code> CLI flags &amp; <code>osmos.json</code> reference</summary>

| Flag | Description |
| --- | --- |
| `--config <dir\|osmos.json>` | Pack directory (auto-resolves `osmos.json`) or config path |
| `--host <addr\|localhost>` | Bind address (`127.0.0.1` default, `localhost`, IPv4, `::1`, `::`) |
| `--port <0..65535>` / `--port-file <path>` | TCP port (`8091` default; `0` picks a free port and writes it to `--port-file`) |
| `--ctx <N\|Nk\|Nm>` | Override `max_context` (`4096`..`1048576`, e.g. `64k`, `512k`, `1m`) |
| `--kv-tokens <N\|Nk\|Nm\|auto>` / `--kv-gb <GiB>` | Override shared GPU KV cache pool size |
| `--max-body-mb <1..128>` | Max HTTP body size in MiB (default `32`) |
| `--api-key <key>` | Require `Authorization: Bearer <key>` or `x-api-key: <key>` (also reads `OSMOS_API_KEY`) |
| `--allow-origin <origin>` | Allow CORS origin (repeatable up to 16) |
| `--allow-host <host[:port]>` | Allow additional `Host` header values while preserving DNS-rebinding protection (repeatable up to 16, e.g. behind a reverse proxy) |
| `--keepalive-ms <100..600000>` | SSE keep-alive interval in ms (default `15000`) |
| `--no-cache-prompt` | Disable in-lane and slot prompt prefix reuse (also `"cache_prompt": false` in `osmos.json` or per request) |
| `--check` | Validate config, GGUF, tokenizer, vision, and engine binary without loading weights |
| `--engine <path>` | Override path to `osmos-serve` binary |
| `--tokenize --model <gguf>` | Tokenize stdin to comma-separated token IDs |

Key `osmos.json` fields (relative paths resolve beside `osmos.json`):
- **Required:** `pack`, `model`, `max_context`
- **Serving:** `served_name`, `parallel` (`1..64`), `prefill_step` (`max_tokens` alias; tokens per prefill step, not an output length cap), `max_body_mb` (`1..128`), `ignore_fields`, `fill_orphans`, `preserve_thinking`, `reasoning_effort`, `temperature`, `top_p`, `top_k`, `min_p`
- **Memory & KV:** `budget_gib`, `drafted_budget_gib`, `fill_gib`, `kv_tokens`, `kv_gb`, `kv_q8`, `kv_q4`, `devices` (`"0,1"` / `"auto"`), `cpu_threads`, `cache_prompt`, `slots` (`keep`, `shared`, `dir`, `cap`, `gb`, `ram_gb`, `min`, `days`)
- **Draft limits:** With a `drafter`, set `draft_max` (integer 0–16) to cap proposals per lane per round or
  `draft_cum` (0–1) to stop at a cumulative confidence floor. Both can be set together. Zero or omission
  keeps the engine default for that setting. Positive values are incompatible with `draft_widths: true`, and replace it where it is the default (Muse on Strix Halo; `draft_widths: false` turns it off). Any of the
  three also keeps `osmos1.7b` drafting above its stream cap (2 on `q4`, 4 on `q8`, Strix Halo only).
- **Add-ons:** `drafter` (`"inline"` or path), `drafter_feature` (`"mean"` \| `"hc_mixed"`), `draft_depth`, `draft_widths`, `engram`, `overlay`, `adapter` (`adapter_strength`, `adapter_rank`, `adapter_layers`), `picks`, `keep`, `lsa`, `rope_stages`, `int8`, `int4` (`true` or `"dense"`), `dense_quant` (`"q8"` \| `"q5k"`), `calib`, `no_guess`, `stream_ngram`, `npu`, `npu_share`, `recur` (`path`, `passes`, `cd`, `cd_ref`, `prompt_split`), `vision` (`mmproj` or `rows`, `tokens`, `max_images`, `max_bytes`, `max_pixels`, `fetch_urls`)

</details>

---

## How it works

Most of the speed — and most of the low-power efficiency — comes from simply doing less wasted work: reading fewer bytes from DRAM, sharing every weight pass across concurrent streams, keeping registers out of scratch memory, and avoiding re-reading prompts we already processed.

- **Pure C11, HIP, and CUDA:** Hand-written kernels replace rocBLAS/hipBLASLt/cuBLAS on the hot path, and a strict GPU memory ledger accounts for every byte so the engine fails closed cleanly instead of crashing into OOM.
- **0-ULP bit-exactness:** Fixed reduction orders and overflow guards keep outputs bit-identical across batch sizes (`1–16` streams), plain vs speculative drafting, single- vs multi-GPU splits, and `140W` vs `70W` power caps.
- **Tiered NVMe / RAM / VRAM streaming:** Models larger than RAM (125–502 GB) keep their hottest MoE experts resident by activation frequency while cold experts and big Engram tables stream over `O_DIRECT` NVMe with priority preemption, prefetch, and GPU lookahead — without cache state ever depending on SSD timing.
- **Batched speculative drafting & 1M paged KV:** Active lanes draft together (DSpark, DFlash2, inline MTP, DFly2 / DFly2.1) and share one dynamically paged KV pool running each model family's native long-context attention (sparse MLA, hybrid SWA + global NoPE, Gated DeltaProduct + Lightning Indexer, DeltaNet/SSM, D-LSA).
- **Two-process serving & prefix slots:** `osmos-api` (OpenAI & Anthropic HTTP/SSE + byte-level CFG grammar compiler) drives `osmos-serve` (GPU worker) with shortest-remaining-first chunked prefill and RAM/NVMe prefix slots so concurrent coding agents skip re-reading shared system prompts and tool schemas.

For the full architecture, see [DESIGN.md](DESIGN.md).

---

## Going further

Once you have a model serving, three features worth trying:

- **Multi-agent slot sharing:** set `"parallel": 8` and `"slots": {"shared": true}` in `osmos.json` (or `--slot-shared` on `osmos-serve`). All lanes share one paged KV pool; when several coding agents share a system prompt and tool definitions, the engine checkpoints that prefix so later turns jump straight past it.
- **On-the-fly dense overlays & W4A4 (`--q8-dense`, `--q5k-dense`, `--int4`):** quantize eligible dense projections on GPU at load across any pack with zero extra downloads (sensitive state-boundary projections stay lossless). Pair `--q5k-dense` with an on-device imatrix (`--calib`), or pass `--int4` / `--int4-dense` for faster W4A4 decode and up to 1.8× lower VRAM:
  ```sh
  # On-the-fly Q8_0 or Q5_KR dense quantization (works on any pack)
  python3 tools/install/osmos_install.py qwen4-35b-a3b-fp8 --q5k-dense --serve

  # Optional: calibrate a llama.cpp-compatible imatrix in seconds on GPU
  make -j16 calibrate-dense
  python3 tools/convert/calibrate_dense.py --model <first-shard.gguf> --out imatrix.gguf
  python3 tools/install/osmos_install.py qwen4-35b-a3b-fp8 --q5k-dense --calib imatrix.gguf --serve
  ```
- **Runtime liberation (`--liberated` / `--adapter`):** apply compact rank-`1..8` residual-direction adapters at load across all 8 model families without touching base shards (composes cleanly with `--q8-dense`, `--q5k-dense`, and `--int4`):
  ```sh
  # Use a pack's built-in liberated adapter (20.8 KB on DeepSeek-1214, 27 KB on Muse-Glimmer)
  python3 tools/install/osmos_install.py osmos-evo-1214-s --q5k-dense --liberated --serve

  # Or extract a fresh adapter on-device, or convert a LoRA GGUF
  python3 tools/convert/extract_adapter.py <first-shard.gguf> my-adapter.gguf --rank 4
  python3 tools/install/adapter_lora.py <lora.gguf> my-adapter.gguf --model <first-shard.gguf>
  ```
  Tune strength, rank, or layer range live in `osmos.json` (`adapter`, `adapter_strength`, `adapter_rank`, `adapter_layers`).

---

## Performance

A few quick numbers to set realistic expectations:

- **Strix Halo (`140W`), one coding session:** 95B `nemochonk-nano --q8-dense` writes ~75 tok/s, lossless 180B `hy4.1-flash` ~44 tok/s, and 768B `osmos-evo-1214-s --q5k-dense` ~39 tok/s while streaming off NVMe.
- **Strix Halo (`70W` low power):** actual package draw drops to **44.5–59.5 W** (cutting energy per token by **33–39%**), while the 8 model families keep **91–99% of their 1-stream speed** and **82–99% at 8 streams** — including `71.3 tok/s` (`0.71 J/tok`) on the 768B DeepSeek pack at `50.7 W`.
- **RTX 5090 (`1× & 2×`):** on 1× 5090, `osmos35b` reaches **1,096 tok/s** across 8 streams (shipped code) and dense 30B `muse-glimmer-1.5` hits **522 tok/s** single-stream (**433 tok/s** coding session, **938 tok/s** at 4 streams); on 2× 5090, lossless 180B `hy4.1-flash` writes **101 tok/s** and 768B `osmos-evo-1214-s --q5k-dense` writes **61 tok/s** in a coding session.

Drafted speed always depends on what you're generating — code and structured JSON draft much better than open-ended prose. All runs below are hash-verified with **0 token diffs** across stream counts (`S=1..16`), plain vs drafted, `140W` vs `70W`, and multi-GPU splits. Per-release logs live in [CHANGELOG.md](CHANGELOG.md).

### AMD Strix Halo (128 GB)

Measured on one **Ryzen AI MAX+ 395 / Radeon 8060S** (`gfx1151`, 128 GB LPDDR5X, PCIe 4.0 NVMe). Because low-power efficiency and full-wattage throughput tell different parts of the story, the charts are split into two sections below — flip between them anytime on Linux with `powerprofilesctl set performance` (`140W`) and `powerprofilesctl set power-saver` (`70W`).

#### Performance (140W)

Full-power (`performance` profile, `74–113 W` real package draw under decode) multi-stream throughput across the pack catalog, plus coding-session replay, 1M context depth, and quality checks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/multi_stream_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/multi_stream_scaling-light.png">
  <img alt="Performance (140W) Multi-Stream Decode Scaling: 1 vs 4 vs 8 Concurrent Streams" src="docs/charts/multi_stream_scaling-light.png">
</picture>

<details>
<summary>Performance (140W) multi-stream decode table (<code>decode_bench.py</code>, 2K prompt / 128 decode)</summary>

Tok/s of all streams together at `1 / 2 / 4 / 8` streams: every token, from the last prompt read to the last stream's end. `v0.39.2`, ROCm 10.1 (clang 24). The text ships in `tools/serve/workload/`, so `python3 tools/serve/decode_bench.py --config <pack dir>` reproduces a row.

| Pack | Plain | Drafted, code | Drafted, prose |
| --- | ---: | ---: | ---: |
| `osmos1.7b-q4` | 165.9 / 317.5 / 595.4 / **775.2** | 226.4 / 336.7 / — / — | 200.4 / 298.0 / — / — |
| `osmos1.7b-q8` | 107.8 / 209.6 / 390.8 / **679.0** | 140.8 / 243.2 / 384.3 / — | 139.2 / 216.7 / 347.6 / — |
| `minicpm5 --int4` | 94.0 / 146.1 / 218.8 / **319.2** | 165.3 / 254.1 / 364.9 / **492.1** | 120.5 / 144.2 / 223.7 / **335.0** |
| `minicpm5` | 70.4 / 105.9 / 151.6 / **213.5** | 137.6 / 176.4 / 253.7 / **345.7** | 75.7 / 113.5 / 168.0 / **235.3** |
| `qwen4-35b-a3b-gsq-iq3xxs` | 59.3 / 100.8 / 164.4 / **239.7** | 173.5 / 183.6 / 268.7 / **351.8** | 89.2 / 125.9 / 190.4 / **259.5** |
| `osmos35b` | 57.3 / 97.9 / 150.1 / **223.0** | 161.5 / 174.2 / 225.4 / **321.7** | 82.2 / 107.4 / 191.3 / **254.6** |
| `qwen4-35b-a3b-fp8 --int4` | 51.4 / 86.5 / 125.8 / **190.5** | 150.0 / 150.5 / 209.2 / **298.6** | 68.8 / 104.7 / 163.1 / **232.0** |
| `qwen4-35b-a3b-q4` | 52.5 / 86.1 / 136.2 / **190.8** | 142.0 / 170.5 / 222.0 / **291.8** | 79.0 / 106.2 / 156.1 / **219.7** |
| `qwen4-35b-a3b-fp8` | 35.8 / 61.7 / 96.6 / **142.8** | 111.0 / 131.0 / 178.6 / **238.6** | 49.8 / 77.6 / 122.1 / **181.4** |
| `muse-glimmer-1.5` *(30B dense, INT4)* | 15.1 / 30.1 / 58.3 / **110.6** | 90.2 / 168.0 / 224.2 / **203.5** | 26.5 / 40.6 / 72.3 / **109.6** |
| `nemochonk-nano-liberated-q1 --q8-dense` | 40.3 / 69.5 / 120.1 / **161.1** | 79.2 / 117.0 / 140.9 / **174.8** | 50.6 / 82.4 / 126.1 / **161.2** |
| `nemochonk-nano --q8-dense` | 39.9 / 69.7 / 118.6 / **161.2** | 72.8 / 114.6 / 152.7 / **179.3** | 56.0 / 86.9 / 126.5 / **163.9** |
| `nemochonk-nano --int4` | 44.3 / 70.0 / 106.2 / **150.0** | 90.1 / 118.5 / 143.1 / **178.9** | 55.7 / 76.9 / 117.3 / **162.1** |
| `nemochonk-nano` *(lossless BF16)* | 31.3 / 55.8 / 98.1 / **138.2** | 63.8 / 98.7 / 136.9 / **169.1** | 46.5 / 66.4 / 106.0 / **147.8** |
| `nemochonk-nano-liberated-q1 --q5k-dense` | 42.9 / 74.1 / 123.2 / **154.8** | 78.7 / 114.5 / 144.1 / **166.2** | 56.2 / 87.8 / 128.1 / **158.3** |
| `inkling-2-mini` | 31.0 / 41.8 / 64.8 / **93.9** | 78.9 / 122.9 / 131.8 / **131.2** | 30.5 / 50.7 / 76.8 / **106.6** |
| `osmos-evo-1214-s --q5k-dense` *(768B)* | 20.1 / 31.1 / 46.1 / **71.6** | 39.5 / 58.8 / 75.3 / **88.9** | 27.7 / 37.9 / 50.3 / **67.9** |
| `hy4.1-flash` *(180B lossless INT4)* | 18.1 / 29.0 / 43.1 / **59.2** | 29.0 / 46.2 / 55.9 / **69.7** | 28.3 / 42.6 / 60.1 / **60.6** |
| `ud-iq1_m-1214` *(768B)* | 17.6 / 28.8 / 43.8 / **62.7** | 35.4 / 52.6 / 67.8 / **77.7** | 26.6 / 30.9 / 45.8 / **60.0** |
| `ud-q2_k_xl-1214` *(768B)* | 9.3 / 15.6 / 22.8 / **30.1** | 18.0 / 28.3 / 32.8 / **31.7** | 13.8 / 20.6 / 29.9 / **37.5** |

*— : the drafter is off at that many streams, the speed is the plain column's. `inkling-2-mini` ends some answers early, so its rows count fewer tokens. Earlier releases measured other prompts and stopped at the first stream's end: their numbers do not compare with these.*

Not measured again (earlier prompts, up to the first stream's end):

| Pack | Plain | Drafted |
| --- | ---: | ---: |
| `nemochonk-flash --q5k-dense` *(422B)* | 8.6 / 11.3 / **12.7 tok/s** *(S=1/2/4)* | 9.6 / 11.0 / **11.6 tok/s** *(S=1/2/4)* |

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/session_speed-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/session_speed-light.png">
  <img alt="Single-Stream Coding Session Decode Speed" src="docs/charts/session_speed-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/depth_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/depth_scaling-light.png">
  <img alt="Context-Depth Scaling: Prompt Processing and Plain Decode Speed from 4K to 1M" src="docs/charts/depth_scaling-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/quality_eval-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/quality_eval-light.png">
  <img alt="Coding, Math, and Tool-Calling Quality at Shipped Defaults" src="docs/charts/quality_eval-light.png">
</picture>

<details>
<summary>Coding session, prefill depth (4K → 1M), and quality eval tables</summary>

| Pack | Session decode (drafted / plain) | Prefill (`4K / 128K / max`) | HumanEval-164 · GSM8K-100 | 1M / max needle recall |
| --- | ---: | ---: | ---: | ---: |
| `osmos1.7b-q4` | **301.8** / 152.7 tok/s | 8,624 / 6,080 / 5,239 @ 508K | 67.1% · 94.0% | 10/10 @ 503K |
| `qwen4-35b-a3b-q4` | **124.6** / 48.9 tok/s | 2,302 / 2,121 / 1,334 @ 1M | 93.9% · 99.0% | 10/10 · 1/1 @ 1M |
| `qwen4-35b-a3b-fp8 --int4` | **102.4** / 43.5 tok/s | 2,901 / 2,576 tok/s | 92.1% · 99.0% | — |
| `muse-glimmer-1.5` | **95.3** / 14.6 tok/s *(114.3 greedy)* | 662 / 480 / 351 @ 340K | 92.1% · 98.0% | 10/10 · 1/1 @ 258K |
| `inkling-2-mini` | **90.9** / 29.6 tok/s | 1,516 / 1,095 / 523 @ 512K | 92.1% · 96.0% | 10/10 · 1/1 @ 1M |
| `qwen4-35b-a3b-fp8` *(v0.38.0)* | **89.7** / 31.2 tok/s *(94.3 greedy)* | 2,410 / 2,239 / 1,379 @ 1M | 93.3% · 99.0% | — |
| `nemochonk-nano-liberated-q1 --q8-dense` *(v0.38.0)* | **82.5** / 40.4 tok/s | — | — | — |
| `minicpm5` | **76.3** / 65.6 tok/s | 4,440 / 974 / 533 @ 256K | 86.6% · 96.0% | 10/10 · 1/1 @ 128K |
| `nemochonk-nano --q8-dense` *(v0.38.0)* | **74.7** / 38.5 tok/s | 2,007 / 1,722 / 721 @ 1M | 95.1% · 98.0% | 10/10 @ 512K |
| `nemochonk-nano --int4` | **63.8** / 36.8 tok/s | 2,067 / 1,794 / 800 @ 1M | 95.1% · 99.0% | 10/10 · 1/1 @ 1M |
| `nemochonk-nano` *(lossless, v0.38.0)* | **62.3** / 30.6 tok/s | 1,921 / 1,664 / 710 @ 1M | 96.3% · 97.0% | 10/10 · 1/1 @ 1M |
| `hy4.1-flash` *(180B lossless INT4, v0.38.0)* | **43.6** / 17.4 tok/s | 512\* / 719 / 511 @ 1M | 84.1%† · 96.0%† | 10/10 · 1/1 @ 1M |
| `osmos-evo-1214-s --q5k-dense` | **39.2** / 19.7 tok/s | 183\* / 637 / 571 @ 256K | 95.1% · 98.0% | — |
| `ud-iq1_m-1214` | **39.1** / 17.5 tok/s | 172\* / 636 / 557 @ 256K | 97.0% · 97.0% | — |
| `ud-q2_k_xl-1214` | **26.9** / 13.6 tok/s *(32.1 Q5)* | 164\* / 454 / 425 @ 256K | — | — |
| `nemochonk-flash --q5k-dense` | **11.7** / 10.0 tok/s | — | — | — |

*\*4K includes cold SSD expert/Engram warmup (`hy4.1-flash` warm 4K is 858 tok/s and 128K is 786 tok/s in v0.38.1).*
*†`hy4.1-flash` (`P=8`, `effort=high`, `max_tokens=4096`): 138/140 (98.6%) HumanEval and 96/97 (99.0%) GSM8K on finished answers (24 and 3 items hit the 4,096-token thinking cap).*

</details>

#### Low Power (70W)

You can't brute-force a low-power cap — performance comes down to doing less work per token. On unified memory, LLM decode hits LPDDR5X bandwidth well before CU compute ceilings, so cutting register spills, fusing small projections, and overlapping independent streams keeps throughput almost flat when you drop from `140W` (`performance`) to `70W` (`power-saver`).

In practice, actual `amdgpu` package draw across all 8 model families sits at just **44.5–59.5 W** (whisper-quiet, **33–39% less energy per token**), while holding **91–99% of `140W` speed at 1 stream** and **82–99% at 8 concurrent streams**. The compute-bound ones give up the most at 8: dense 30B `muse-glimmer-1.5` drafted, and `osmos1.7b-q4`. Every single token hash matches `140W` bit for bit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/low_power_70w-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/low_power_70w-light.png">
  <img alt="Low Power (70W power-saver) 8-Family Decode Scaling, Speed Retention & Energy" src="docs/charts/low_power_70w-light.png">
</picture>

<details>
<summary>Low Power (70W) vs Performance (140W) table — all 8 model families (<code>v0.39.2</code>, same prompts, 0 token diffs)</summary>

| Pack (Family) | `70W` Plain: `1 / 2 / 4 / 8` | `70W` Drafted: `1 / 2 / 4 / 8` | `140W` Drafted: `1 / 4 / 8` | Retained (`S=1 / S=8`) | Avg W (`70W` vs `140W`) | `J/tok` @ `S=8` (`70W` vs `140W`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `osmos1.7b-q4` (`lfm3`) | 162.7 / 305.9 / 566.8 / **711.3** | 169.8 / 308.9 / 550.1 / **712.5** | 176.4 / 581.8 / 758.5 | **96.2% / 93.9%** | `59.5 W` vs `104.2 W` | **0.08** vs 0.14 *(−39%)* |
| `minicpm5` (`mc5`) | 67.9 / 99.4 / 148.1 / **197.7** | 94.2 / 128.5 / 202.7 / **272.8** | 98.1 / 204.9 / 277.8 | **96.1% / 98.2%** | `50.9 W` vs `82.3 W` | **0.19** vs 0.30 *(−37%)* |
| `nemochonk-nano --q8-dense` (`m5`) | 38.9 / 66.8 / 113.0 / **148.6** | 55.0 / 95.5 / 130.4 / **165.3** | 57.4 / 136.9 / 185.1 | **95.9% / 89.3%** | `44.5 W` vs `74.0 W` | **0.27** vs 0.40 *(−33%)* |
| `qwen4-35b-a3b-fp8`\* (`q4x`) | 35.4 / 60.5 / 75.4 / **120.1** | 55.5 / 90.9 / 105.9 / **158.4** | 55.8 / 105.9 / 161.4 | **99.4% / 98.2%** | `46.1 W` vs `77.3 W` | **0.29** vs 0.48 *(−39%)* |
| `inkling-2-mini` (`ink2`) | 29.4 / 47.6 / 67.3 / **89.2** | 35.2 / 64.2 / 101.5 / **127.8** | 35.9 / 106.5 / 138.0 | **98.1% / 92.6%** | `56.0 W` vs `95.4 W` | **0.44** vs 0.69 *(−37%)* |
| `muse-glimmer-1.5` (`mg`) | 14.9 / 29.4 / 57.3 / **109.6** | 63.9 / 85.3 / 119.1 / **115.9** | 67.0 / 141.5 / 151.6 | **95.4% / 76.5%**† | `54.9 W` vs `113.3 W` | **0.47** vs 0.75 *(−37%)* |
| `osmos-evo-1214-s --q5k-dense` (`ds4`) | 18.5 / 31.5 / 49.0 / **66.5** | 31.8 / 43.8 / 55.7 / **71.3** | 32.0 / 60.0 / 78.8 | **99.4% / 90.5%** | `50.7 W` vs `91.0 W` | **0.71** vs 1.16 *(−38%)* |
| `hy4.1-flash` (`hy4`) | 18.0 / 28.4 / 42.4 / **56.5** | 24.2 / 39.9 / 59.2 / **57.5**‡ | 24.9 / 62.2 / 62.3‡ | **97.2% / 92.2%** | `48.8 W` vs `84.6 W` | **0.85** vs 1.36 *(−37%)* |

*This table used earlier prompts and mostly stops at the first stream's end: compare its columns with each other, not with the `140W` table above. The ranges in the text come from a second run of the same prompts, timed to the last stream's end.*
*\*`qwen4-35b-a3b-fp8` `S=4/8` report clean post-prefill decode (one prompt in `prompts150/qwen` finishes at ~15 tokens); `140W` plain is `35.5 / 60.2 / 75.9 / 120.8 tok/s` (`99.4%` retained at `70W`).*
*†`muse-glimmer-1.5` plain `S=8` holds `97.4%` (`109.6` vs `112.5 tok/s`); drafted `S=4` holds `84.2%` (`119.1` vs `141.5`).*
*‡`hy4.1-flash` `S=8` clean decode is `59.7` (`70W`) vs `64.3` (`140W`, `92.9%` retained); `S=4` drafted hits `0.82 J/tok` at `70W` (`95.2%` retained).*

</details>

### NVIDIA Blackwell (1× & 2× RTX 5090)

Measured on **1× & 2× RTX 5090** (`sm_120`, 32 GB GDDR7 each, CUDA 13.0 + Clang 20, Threadripper 7960X, 96 GB DDR5-6400, Samsung 990 PRO). Multi-GPU pipeline splits and CPU expert offload (`--devices 0,1`, `--cpu-threads <N>`) produce bit-identical outputs to single-GPU runs.

#### Multi-stream decode (`1` vs `4` vs `8` streams)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/blackwell_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/blackwell_scaling-light.png">
  <img alt="NVIDIA Blackwell (1x & 2x RTX 5090) Multi-Stream Decode Scaling" src="docs/charts/blackwell_scaling-light.png">
</picture>

<details>
<summary>Blackwell multi-stream decode table (<code>decode_bench.py</code>, 2K prompt / 128 decode)</summary>

Tok/s of all streams together at `1 / 2 / 4 / 8` streams: every token, from the last prompt read to the last stream's end. `v0.39.2`, CUDA 13.0 (Clang 20). The text ships in `tools/serve/workload/`, so `python3 tools/serve/decode_bench.py --exe bin/cuda/osmos-serve --config <pack dir>` reproduces a row.

| Pack · Config | GPUs | Plain | Drafted, code | Drafted, prose |
| --- | --- | ---: | ---: | ---: |
| `osmos35b` | 1×5090 | 133.2 / 247.6 / 404.9 / **762.9** | 319.5 / 423.3 / 658.8 / **1,095.9** | 221.4 / 341.6 / 561.0 / **860.8** |
| `qwen4-35b-a3b-fp8` *(lossless)* | 2×5090 | 134.4 / 243.3 / 420.0 / **670.6** | 375.8 / 421.7 / 660.5 / **990.2** | 209.2 / 301.0 / 481.4 / **739.1** |
| `muse-glimmer-1.5` *(30B dense, INT4)* | 1×5090 | 87.0 / 166.5 / 326.4 / **634.3** | 521.8 / 720.9 / **938.2** / 880.8 | 136.1 / 225.5 / 402.4 / **541.0** |
| `qwen4-35b-a3b-fp8 --int4`\* | 1×5090 | 158.4 / 283.1 / 428.9 / **591.1** | 383.6 / 500.8 / 678.6 / **825.5** | 223.2 / 325.3 / 497.5 / **655.1** |
| `nemochonk-nano-liberated --q8-dense` | 2×5090 | 180.8 / 309.0 / 470.6 / **661.8** | 215.9 / 326.4 / 511.4 / **563.8** | 249.3 / 344.9 / 470.9 / **495.7** |
| `nemochonk-nano-liberated` *(lossless BF16)* | 2×5090 | 156.4 / 253.1 / 426.6 / **604.1** | 185.4 / 284.1 / 434.5 / **482.4** | 187.6 / 261.8 / 370.8 / **423.9** |
| `nemochonk-nano-liberated-q1 --kv-q4 --q8-dense` | 1×5090 | 163.1 / 284.3 / **498.9** / 491.8 | 220.9 / 305.4 / **410.8** / 405.0 | 315.5 / 320.8 / **407.6** / 370.8 |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 1×5090 | 91.2 / 123.0 / 154.7 / **176.5** | 102.0 / 133.0 / 166.7 / **180.3** | 103.4 / 123.4 / 149.4 / **164.6** |
| `hy4.1-flash` *(180B lossless INT4)* | 2×5090 | 66.0 / 104.7 / 143.5 / **178.0** | 77.3 / 120.6 / 163.2 / **172.2** | 76.6 / 112.2 / **134.0** / 128.1 |
| `osmos-evo-1214-s --q5k-dense` *(768B)*\* | 2×5090 | 44.3 / 68.3 / 84.3 / **108.1** | 73.0 / 103.4 / 103.7 / **124.3** | 56.1 / 72.7 / 98.5 / **119.4** |
| `hy4.1-flash` *(180B lossless INT4, S=1/2/4)* | 1×5090 | 46.7 / 61.9 / **80.5** | 47.0 / 71.0 / **90.1** | 50.3 / 71.4 / **84.2** |
| `osmos-evo-1214-s --q5k-dense` *(768B, S=1/2/4)*\* | 1×5090 | 35.1 / 47.7 / **56.9** | 50.5 / 69.5 / **72.5** | 34.7 / 45.6 / **58.8** |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B, S=1/2/4)*\* | 2×5090 | 23.9 / 35.2 / **42.9** | 33.0 / 48.7 / **50.1** | 20.0 / 27.1 / **36.6** |

*\*Flags used to fit 32 GiB VRAM / 96 GiB RAM at `S=4–8`: `qwen4-35b-a3b-fp8 --int4` with `--kv-tokens=20480`; `osmos-evo-1214-s` with `--kv-tokens=24576` (`2×5090`) / `--kv-tokens=16384` (`1×5090`); `ud-q2_k_xl-1214` with `--budget 132 --kv-tokens=16384`. All 13 packs passed with 0 hash diffs across stream counts, plain vs drafted, and `1×` vs `2×` GPU. Earlier `v0.38.6` rows measured other prompts and stopped at the first stream's end: their numbers do not compare with these.*

</details>

#### Context-depth scaling (`4K → 1M`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/blackwell_depth-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/blackwell_depth-light.png">
  <img alt="NVIDIA Blackwell (1x & 2x RTX 5090) Context-Depth Scaling (4K to 1M)" src="docs/charts/blackwell_depth-light.png">
</picture>

<details>
<summary>Blackwell long-context table (<code>v0.38.6</code> pre-spill pass, fresh <code>0 → D</code> <code>--no-slots --no-cache-prompt</code>, <code>reused == 0</code>)</summary>

| Pack · Config | GPUs | Prefill `4K / 32K / 128K / 256K / 512K / 1M` (tok/s) | Plain decode `4K / 128K / 256K / 512K / 1M` (tok/s) |
| --- | --- | ---: | ---: |
| `qwen4-35b-a3b-fp8` *(lossless)* | 2×5090 | 9,968 / 9,451 / 9,014 / 8,528 / 7,449 / **6,053** | 126.3 / 123.7 / 118.7 / 115.2 / **109.0** |
| `qwen4-35b-a3b-fp8 --int4` | 1×5090 | 8,748 / 8,766 / 8,302 / 7,721 / **6,508** / — | 157.3 / 154.9 / 149.6 / **143.6** / — |
| `nemochonk-nano-liberated --q8-dense` | 2×5090 | 8,526 / 8,191 / 7,830 / 7,295 / 6,299 / **4,852** | 195.1 / 168.4 / 152.8 / 131.3 / **106.5** |
| `osmos35b` *(1M on 1×5090)* | 1×5090 | 6,419 / 7,133 / 6,776 / 6,387 / 5,528 / **4,417** | 140.7 / 139.4 / 134.6 / 130.3 / **122.9** |
| `nemochonk-nano-liberated-q1 --kv-q4` *(1M on 1×5090)* | 1×5090 | 4,972 / 4,931 / 4,740 / 4,484 / 3,985 / **3,217** | 162.5 / 145.5 / 134.5 / 117.6 / **98.6** |
| `muse-glimmer-1.5` *(30B dense)* | 1×5090 | 6,487 / 5,139 / 3,441 / **2,383** / — / — | 86.8 / 60.5 / **45.7** / — / — |
| `hy4.1-flash` *(180B INT4)* | 2×5090 | 1,900 / 1,895 / 1,857 / 1,803 / 1,713 / **1,528** | 63.2 / 51.8 / 51.8 / 53.3 / **48.9** |
| `osmos-evo-1214-s --q5k-dense` *(768B)* | 2×5090 | 987 / 1,685 / 1,799 / **1,788** / — / — | 40.3 / 35.4 / **33.7** / — / — |

</details>

#### Coding session replay & 4×8 concurrent agents

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/blackwell_session-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/blackwell_session-light.png">
  <img alt="NVIDIA Blackwell (1x & 2x RTX 5090) Coding Session Replay Speed" src="docs/charts/blackwell_session-light.png">
</picture>

<details>
<summary>Blackwell coding session (<code>v0.39.2</code>, shipped 9-step <code>session_bench.py</code>) &amp; 4×8 concurrent agents (<code>v0.37.1</code>, <code>agent_bench.py</code>)</summary>

| Pack · Config | GPUs | Session median (drafted / plain) | Session wall · TTFT `p50` | 4×8 Agents wall *(v0.37.1)* | 4×8 TTFT `p50 / p95` |
| --- | --- | ---: | ---: | ---: | ---: |
| `muse-glimmer-1.5` *(30B dense)* | 1×5090 | **432.7** / 81.5 tok/s | 6.4 s · 0.07 s | **50.2 s** | 0.27 / 4.20 s |
| `qwen4-35b-a3b-fp8 --int4` | 1×5090 | **361.9** / 171.6 tok/s | 4.8 s · 0.22 s | **39.8 s** | 0.19 / 2.82 s |
| `osmos35b` | 1×5090 | **352.2** / 157.7 tok/s | 5.2 s · 0.06 s | **41.1 s** | 0.28 / 3.84 s |
| `qwen4-35b-a3b-fp8` *(lossless)* | 2×5090 | **308.3** / 140.7 tok/s | 5.7 s · 0.18 s | **41.5 s** | 0.24 / 2.92 s |
| `nemochonk-nano-liberated --q8-dense` | 2×5090 | **293.2** / 194.3 tok/s | 6.4 s · 0.07 s | **46.4 s** | 0.23 / 3.08 s |
| `nemochonk-nano-liberated-q1 --kv-q4 --q8-dense` | 1×5090 | **291.5** / 202.9 tok/s | 6.6 s · 0.09 s | **46.6 s** | 0.32 / 3.69 s |
| `nemochonk-nano-liberated` *(lossless BF16)* | 2×5090 | **225.7 tok/s** | 8.3 s · 0.10 s | **52.1 s** | 0.35 / 3.89 s |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 1×5090 | **112.2 tok/s** | 21.8 s · 0.59 s | **129.4 s** | 1.36 / 12.99 s |
| `hy4.1-flash` *(180B lossless INT4)* | 2×5090 | **101.0** / 69.4 tok/s | 18.8 s · 0.78 s | — | — |
| `osmos-evo-1214-s --q5k-dense` *(768B)* | 2×5090 | **60.9** / 38.5 tok/s | 48.4 s · 1.08 s | **276.4 s** | 3.31 / 25.55 s |
| `osmos-evo-1214-s --q5k-dense` *(768B)* | 1×5090 | **44.7 tok/s** | 57.4 s · 1.15 s | — | — |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B)*\* | 2×5090 | **35.2 tok/s** | 85.4 s · 2.63 s | **504.8 s** | 7.99 / 50.52 s |

*\*`v0.39.2` session columns replay the shipped 9-step `tools/serve/workload/session-code` fixture via `session_bench.py` (`9/9` parsed, `9/9` continued in place, `9/9` drafted == plain and `1×` == `2×` GPU bit-exact; `ud-q2_k_xl-1214` with `"budget_gib": 132`). Earlier `v0.37.1` session rows used an 8-step external recording; the `4×8` agent columns are from `v0.37.1`.*

</details>

---

## Build & test

**AMD Strix Halo (`gfx1151`, ROCm / HIP 7.15+):**

```sh
make -j16 && make -j16 serve api       # libosmos.a, libosmos_hip.a, bin/osmos-serve, bin/osmos-api
make tests && make asan && make tsan   # host unit tests & sanitizers
make api-test && python3 tools/install/test_install.py
make gpu-tests                         # GPU & whole-model bit-exactness suites
```

**NVIDIA Blackwell / CUDA (`sm_120`, CUDA 13.0 + Clang 20+):**

```sh
make -j12 cuda cuda-serve api          # libosmos.a, libosmos_cuda.a, bin/cuda/osmos-serve, bin/osmos-api
CUDA_VISIBLE_DEVICES=0 make -j12 cuda-tests
# Multi-GPU / CPU expert offload: pass --devices 0,1 (or auto) and --cpu-threads <N>
```

<details>
<summary>Reproducing benchmarks &amp; repository layout</summary>

```sh
powerprofilesctl set performance       # or: powerprofilesctl set power-saver (70W)

P=~/Models/osmos/<pack>
python3 tools/serve/decode_bench.py --config $P --json out.json          # plain, drafted on code, drafted on prose
python3 tools/serve/throughput_bench.py --config $P                      # multi-turn streams with SSD slots
python3 tools/serve/agent_bench.py --config $P                           # 4 agents x 8 turns
python3 tools/serve/session_bench.py --config $P --pack <pack> --plain --swapped   # a 9-step coding session over the API
python3 tools/docs/make_charts.py      # regenerate docs/charts/*.png
```

The text ships in `tools/serve/workload/` (code from this repo at a pinned tag, original prose, a coding session) and is tokenized by the pack's own model, so a clone reads what we read. Each `decode_bench.py --json` records the osmos version, compilers, HIP runtime, settings and text hash. `--prompts <dir>` and `--fixture <file>` take your own.

| Path | Role |
| --- | --- |
| `include/osmos/` | Public C headers |
| `src/model/`, `src/mem/`, `src/run/` | GGUF, weights, paged KV pool, expert streaming cache, unified engine |
| `src/{ds4,q4x,ink2,hy4,lfm3,mc5,m5,mg,lsa}/` | Model family implementations |
| `src/{dflash,recur,vision,serve,text,cpu,npu}/` | Drafters, looped adapters, vision, slots, tokenizers, CPU/NPU lanes |
| `kernels/` | HIP/CUDA kernels |
| `tests/`, `tests/gpu/`, `tests/api/` | Host, GPU, and HTTP API test suites |
| `tools/`, `oracle/`, `docs/` | `osmos-api`, `osmos-serve`, installer, benchmarks, docs |

</details>

---

## Docs, credits & license

libosmos stands on a lot of other people's work — from the labs releasing open weights to the projects below. Thank you. Bug reports, numbers from your own hardware, and pull requests are always welcome; start with [CONTRIBUTING.md](CONTRIBUTING.md).

- **Docs:** [DESIGN.md](DESIGN.md) · [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
- **Upstream libraries & models:** [libevt](https://github.com/mrsirg97-rgb/libevt), [Project Maya](https://github.com/mw00/project-maya), [llama.cpp](https://github.com/ggml-org/llama.cpp), [vLLM](https://github.com/vllm-project/vllm), [Talus](https://github.com/nsbradley88/talus-public), [STBLarge](https://github.com/joyzhang14-14/STBLarge), [stb_image](https://github.com/nothings/stb), [Meta](https://huggingface.co/meta-models), [DeepSeek](https://huggingface.co/deepseek-ai), [Mistral AI](https://huggingface.co/mistralai), [Qwen](https://huggingface.co/Qwen), [OpenBMB](https://huggingface.co/openbmb), [Thinking Machines](https://huggingface.co/thinkingmachines), [Liquid AI](https://huggingface.co/LiquidAI), [Tencent](https://huggingface.co/tencent) / [AngelSlim](https://huggingface.co/AngelSlim), [RadixArk](https://huggingface.co/RadixArk), [unsloth](https://huggingface.co/unsloth), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [PG-19](https://huggingface.co/datasets/deepmind/pg19).
- **License:** MIT ([LICENSE](LICENSE)); third-party material keeps its own license.
