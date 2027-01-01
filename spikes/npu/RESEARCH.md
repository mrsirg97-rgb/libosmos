# 0.7.0: the NPU - what is known before a line of it is written (2026-11-12)

## this box
- NPU Strix Halo (1022:17F0, 0000:c3:00.1): 8 columns; amdxdna in kernel 7.2.7; XRT 2.21.75 (libxrt2, libxrt-npu2,
  python3-xrt: pyxrt opens it); firmware 1.1.2.65; memlock unlimited (/etc/security/limits.d/99-npu.conf).
- xrt-smi reports an estimated power (0.001 W idle): a counter for A/B.
- missing: libxrt-dev (apt, sudo), the AIE compiler (mlir-aie/IRON + Peano: pip wheels from GitHub releases), and
  xrt-smi validate's archive (Xilinx/VTD 2.21.75 archive/strx/xrt_smi_strx.a -> ~/.local/share/xrt/2.21.75/amdxdna/bins).

## measured here (2026-11-12, xrt-smi validate, Power Mode Default - setting another needs root)
- gemm (int8): 51.0 TOPS, 222 cycles average - Krackan's number to the digit (destevez.net: 51.0), so Halo's NPU is
  the same array at the same clock: no Halo-only headroom.
- latency: 56.0 us a launch end to end, average (the literature's 72).
- throughput: 71,765 ops/s - ~14 us a launch when they queue: dispatch pipelines; a dependent chain pays ~56.
- no bandwidth test in this xrt-smi (2.21.75); mlir-aie 1.4.5's getting_started/00_memcpy (every shim DMA in-out
  pair, 8 columns x 2 channels, a passthrough kernel; ~/npu-venv, llvm-aie 22.0.0.2026111001): 64 MiB in and 64 out
  in 1,628 us on the NPU (1,734 dispatched, 2,022 end to end, 5 runs, MAD 11 us) - **82.4 GB/s read + write together**,
  ~41 each way: above the literature's ~50 (Krackan, DDR5-5600). a read-only rate, and the GPU's loss beside it, next.
- zero copy (spikes/npu/share.hip; libxrt-dev, a uuid.h shim for its headers):
  - host pages registered with HIP (host_slots' kind: the expert cache) as a userptr BO, flags host_only: accepted;
    its map the same pages, the GPU's bytes seen, its device address the process's own (SVA: the NPU's PASID in the
    IOMMU). normal: refused ("unsupported buffer type"); cacheable: refused ("must be AMDXDNA_BO_SHARE").
  - hipMalloc's memory exported as a dma-buf (hsa_amd_portable_export_dmabuf) and imported (xrt::bo(device, fd)):
    accepted, 64 MiB, the CPU's map of it the GPU's bytes.
  so either kind of osmos's memory reaches the NPU with no copy - its kernel reading them still to be shown (the AIE
  compiler).

## Q2_K decoded on one AIE2P core (spikes/npu/q2k, 2026-11-12)
real evo-A bytes (blk.20.ffn_down_exps, Q2_K), 4,096 blocks (1M values) to bf16, checked against gguf-py's dequantize:
| version | one core | max err / max |
| --- | --- | --- |
| scalar (ggml's loop) | 0.010 Gvalues/s | 4.1e-3 (bf16's rounding) |
| vector, f32 multiply-add, scales in scalar float | 0.078 | 4.1e-3 |
| vector, 4 values a sub-block chosen by selects | 0.041 | 4.1e-3 |
| vector, bf16 multiply-add, scales in scalar float | 0.085 | 1.07e-2 |
| **vector, bf16, the 16 scales and mins as two vector products, no scalar float** | **0.99** | 1.07e-2 |
| (timing alone: the scales' math removed) | 1.45 | - |
the AIE's scalar unit has no FPU - each scalar float op is software: Q2_K's per-row scale math was 92% of the time.
the 1.07e-2: the scales rounded to bf16 before the product (keep them f32). linear in REPS: the core's, not the DMA's.
so 32 cores ~32 Gvalues/s from ~10 GB/s of Q2_K; beside a bf16 GEMM on the same cores at ~128 rows an expert the
decode takes ~2/3 of a core - the NPU ~5 TFLOP/s of experts, against the GPU's ~15 (Qwen, 0.6.3). next: the scales
f32, the GEMM fed (mm_bfp's block float), the codebook formats (IQ2_XXS, IQ1).

## IQ2_XXS decoded on one AIE2P core (spikes/npu/iq2xxs, 2026-11-12)
UD-IQ1_M's own bytes (blk.5.ffn_down_exps, IQ2_XXS: its expert downs; gate and up are IQ1_S), 1M values to bf16:
| version | one core | max err / max |
| --- | --- | --- |
| grid bytes (2 KB) unpacked to int16, converted, f32 product; lanes built by 8 inserts a group | 0.33 Gvalues/s | 4.06e-3 |
| **the grid stored as bf16 (4 KB: 8, 25, 43 exact), a group 4 row loads concatenated, signs by integer XOR, one native bf16 product** | **1.11** | 8.73e-3 (the scale rounded to bf16) |
codebook lookups are no obstacle: the grid lives in the core's 64 KB, a row one 16-byte load. as fast as Q2_K's
arithmetic decode. (Peano lowers no bf16 vector negate: sign flips go through int16. an fp16 scale guard that zeroed
d below 2^-11 hid the whole output once: these tensors' d run ~3e-4.) next: IQ1_S (gate, up): a 2,048-row grid -
16 KB as bytes, 32 KB as bf16, beside the core's buffers.

## IQ1_S decoded on one AIE2P core (spikes/npu/iq1s, 2026-11-12)
UD-IQ1_M's own bytes (blk.0.ffn_gate_exps, IQ1_S: its gate and up experts - most of its expert bytes): the 2,048-row
grid of {-1, 0, 1} as bf16 (32 KB of the core's 64; 8 blocks a buffer beside it), a group four row loads, one bf16
multiply-add (dl * grid + dl * delta; the 8 scales and shifts a block two vector products): **0.94 Gvalues/s**, error
7.2e-3 (the scales rounded to bf16), every sign right - the first build.

so every format of UD-IQ1_M's and evo-A's experts decodes on one core at ~1 Gvalues/s (Q2_K 0.99, IQ2_XXS 1.11,
IQ1_S 0.94): 32 cores ~30 Gvalues/s. what is left: the decode feeding a GEMM on the core (the effective rate at a
prompt's ~128 rows an expert), the scales kept f32 (error to bf16's 4e-3), and the numerics against the KLD protocol.

## one core's matmul (spikes/npu/mm, 2026-11-12)
64x64x64 bf16 tiles in the core's memory, back to back (mlir-aie's matmul_vectorized; the run at REPS 257 against 1):
native bf16 4x8x8 5.61 us a tile, **0.09 TFLOP/s** a core (~3 for the array); bfp16-emulated 8x8x8
(-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16: both operands converted to bfp16ebs8 a call) 1.01 us, **0.52** (~16.6:
the literature's ~15). so the float path is block float: an 8-bit mantissa, an exponent shared by 8 values - the
activations too (finer than the int8-a-32 0.6.x simulated on Qwen's experts, +1.3% perplexity: still the KLD's to
judge). at ~128 rows an expert a weight's GEMM is 256 flops, ~0.49 ns of a core, against ~1 ns of decode: ~1.5 ns a
weight, the array ~5.5 TFLOP/s of experts. native bfp16 (mm_bfp.cc's matmul_vectorized_bfp16, the operands
already bfp16ebs8): 64x64x64 0.80 TFLOP/s a core, 64x128x64 1.06, **64x256x64 1.39 (~44 for the array: the GPU's
f16 ceiling is 47-49, its Qwen experts 14.7)**. K = 256 is a quant block's 256 values. the balance turns: a weight's
GEMM 0.18 ns at ~128 rows against ~1 ns of decode - the decode 85%, the array ~7 TFLOP/s. the lever now: the decode
faster (1.45 Gvalues/s with Q2_K's scales removed - the rest overhead), written straight as bfp16 (8 int8 mantissas,
a shared exponent: an IQ grid row is 8 small integers under one scale).

## the decoders written as bfp16 (2026-11-12)
each decoder's rows two to a 64-lane accumulator, converted by the core (acc.to_vector<bfp16ebs8>(), floor) and
pushed as 72-byte block vectors - the native bfp16 matmul's operand. checked with mlir-aie's host codec against the
reference as the core would round it (aie.utils.bfp.quantize):
| decoder -> bfp16 | one core | exact | worst |
| --- | --- | --- | --- |
| Q2_K | 0.95 Gvalues/s | 71.4% | 2 LSB (its scale and min each bf16) |
| IQ2_XXS | 1.13 | 86.9% | 1 LSB |
| IQ1_S | 0.91 (0.59 until its group loop carried no accumulator across a branch) | 88.7% | 1 LSB |
the conversion costs ~nothing (bf16 out: 0.99 / 1.11 / 0.93). the 1-2 LSB: the scales rounded to bf16 before their
product - f32 scales next. so the pipeline's operand is ready: decode to bfp16 beside the 1.39 TFLOP/s matmul.

## an expert matmul fused on one core (spikes/npu/fused, 2026-11-12)
fused_iq2xxs.cc: a 64-row x 256 IQ2_XXS weight tile (UD-IQ1_M's bytes, a block a row) decoded straight into the native
bfp16 matmul's operand order - 8 rows' grid rows at one 8-value K octet make a 64-lane vector, each 8-lane slice its
row's group scale, converted and pushed: the sub-tiles in raster order, no shuffle pass - then C = A x W^T
(matmul_vectorized_2x2_bfp16, A 64 x 256 the host's encode + shuffle). C against Aq x Wq^T on the host: corr 0.999956,
max err 1.5e-2 (C's own bfp16 rounding). a tile: decode 19.8 us (0.83 Gvalues/s; 117 us when its 64-lane vectors were
built by inserts, not concats), matmul 1.0 us (C zeroed by vector stores - a scalar byte loop had cost ~20 us),
together 19.9 us: 0.105 TFLOP/s a core at M = 64. the decode a weight's fixed cost, the matmul the rows': at
DeepSeek's ~128 rows an expert in 8K steps ~6.6 TFLOP/s for the array (M = 512: ~22). half of a layer's experts on
the NPU beside the GPU: a prompt step ~20-40% faster on a rough model (to profile: the experts' share of a step).

## the fused decode, faster (2026-11-12)
| fused IQ2_XXS, one 64 x 256 tile | decode | + matmul | at M = 64 |
| --- | --- | --- | --- |
| v1 nested loops, row-major words | 19.8 us | 19.9 | 0.105 TFLOP/s |
| v2 group-major words, one counted loop | 17.9 | 19.9 | 0.106 |
| **v3 no setup pass: words read in place, d/8 a row, (2s + 1) from a 16-entry bf16 table, the scale a vector product a band-group** | **12.0** | **13.4** | **0.157** |
the setup pass (rows' words unpacked, 8 lane inserts and an emulated f32 product a row) had been 7.5 of v2's 18 us.
v3: 1.36 Gvalues/s, corr 0.99994 (d/8 and its product rounded to bf16: worst 1.8e-2). at ~128 rows an expert ~9.1
TFLOP/s for the array: ~25% of DeepSeek's routed experts, a step ~9% faster. what is left a 64 values: 8 grid rows'
index extracts and loads, 8 sign lookups into a mask, the words as 16-bit halves (66-byte blocks: 2-byte aligned).

IQ1_S fused (fused_iq1s.cc): its 2,048-row grid packed as 2-bit codes (4 KB; as bf16 its 32 KB would not fit beside
A and the decoded tile), expanded in registers (a row's code over its 8 lanes, a lane's field masked, two compares,
two selects), + delta in bf16, x the band-group's scale vector: corr 0.999949 (worst 2.0e-2), decode 16.6 us a tile
(0.99 Gvalues/s), + matmul 18.2. at ~128 rows an expert ~6.9 TFLOP/s for the array (IQ2_XXS ~9.1); DeepSeek's mix
(IQ1_S 57% of its routed time, IQ2_XXS 32%) ~7.7: ~22% of the routed experts the NPU's, a step ~8% faster.

IQ2_XXS's signs (fused_iq2xxs.cc): ggml's ksigns_iq2xs[k] is k with even parity in bit 7 - computed, not looked up.
v4: a band-group's 8 rows x 4 octets in 32 int32 lanes (shifts 0/7/14/21 by row selects, & 127, parity by xor folds),
an octet's 8 bytes over 64 lanes by an 8 x 8 transpose, each lane's bit tested: 15.0 us - slower than v3's scalar
lookups (12.0): the transpose an octet cost more than its 40 scalar ops. **v5: the same bytes narrowed to uint8 [l][r] -
an octet's 8 sign bytes end to end are its 64-lane mask, two 32-bit lanes: 10.97 us** (corr 0.999945), + matmul
12.9: ~9.7 TFLOP/s for the array at 128 rows. DeepSeek's mix ~9.9: ~27% of its routed experts, a step ~9.5% faster.

IQ1_S's decode taken apart (fused_iq1s.cc, a tile): full 17.4 us; its codes constant (the vector work alone) 5.7;
the index computed but no table load 15.2 - so ~2/3 is the scalar index path: 5 ops a row-octet to join qs's byte
and qh's 3 bits into the 11-bit index, then a broadcast. the grid as int8 rows would drop the broadcasts, but AIE
vectors are 128 bits at least (no 8-byte vector). the indices pre-assembled (an NPU layout's stand-in): 8.7 us.
**v5: the same indices by vector ops a row inside the decode** - its 32 qs bytes one load, qh's 8 words over 32 lanes
(Peano lowers no 128-bit AND: everything 512-bit), the shifts 0/3/6/9 merged by row selects, aie::transpose to the
octet order - **9.95 us** (corr 0.999949; the scalar reference overwritten by it each decode), + matmul 11.9:
~10 TFLOP/s for the array at 128 rows. DeepSeek's mix ~9.6: ~26% of the routed experts, a step ~9% faster.

## the whole array: one IQ2_XXS expert matmul on 32 cores (spikes/npu/fused/fused32.py, 2026-11-12)
C (64 x 2048) = A (64 x 4096) x W^T, W UD-IQ1_M's IQ2_XXS bytes: core (row r, column c) owns 64 output rows, all 16
K-steps of 256 through it (fused_iq2xxs.cc's fused_step, v5 decode). a K-step's A tile (18 KB bfp16) from each
column's shim through its memtile, broadcast (forward, 4 consumers); a column's W stream split at its memtile (4
cores, double-buffered); C in the core over the K-steps, joined at the memtile. corr 0.9995 against Aq x Wq^T (max
7e-2: C re-rounded to bfp16 at each of the 16 K-steps - accumulate f32 next).
| columns x 4 | us | TFLOP/s | a core | of one core alone (0.163) |
| --- | --- | --- | --- | --- |
| 1 | 323 | 0.42 | 0.104 | 64% |
| 2 | 256 | 1.05 | 0.131 | 80% |
| 4 | 279 | 1.92 | 0.120 | 74% |
| 8 | 271 | **3.96** | 0.124 | 76% |
linear in columns: DRAM and the memtiles keep 32 cores fed (~20 GB/s of W and A). a core's ~24% loss: the A tile
single-buffered (memory: 54 of 64 KB) - a K-step waits for its 18 KB. next: M = 128 with one decode (two A halves in
turn: the decode's cost a FLOP halved, the halves' fetch overlapped), f32 accumulation.
**M = 128, one decode for both 64-row halves of A (fused_step's half): 306 us, 7.03 TFLOP/s for the array (0.220 a
core), corr 0.999487** - DeepSeek's ~128 rows an expert in 8K steps, measured: 72% of the 32 x one-core projection
(~9.7). (M = 64 again beside it: 351 us, 3.06 - the box busy with the BF16 download; +-15% between runs until quiet.)
against the GPU's ~27 TFLOP/s on DeepSeek's routed experts: ~21% of them the NPU's, an 8K step ~7% faster. memory caps
M at 128 (192: C and the single-buffered A past 64 KB). next: A's fetch overlapped (~28% lost), C in f32 (its memory
against that), the single-core decode gains (each the array's).
**A's fetch overlapped**: a K-step's A as four 9 KB quarters (two 64-row halves x two 128 K halves), double-buffered (18
KB, as the one full buffer was), Bm decoded as two contiguous K halves (64 x 128 x 64 matmuls): back to back at M = 128,
**342 -> 288 us, 6.28 -> 7.46 TFLOP/s (+19%)** - but corr 0.99949 -> 0.99839, worst 7e-2 -> 1.3e-1: C re-rounded to
bfp16 at every partial sum (32 an output now, 16 before; 8-bit mantissas, an exponent shared by 8). the accumulator's
precision, apart from A's: C in f32 - 32 KB at 128 x 64, past the budget; at 32 rows a core 16 KB (~51 KB in all), a
core's efficiency the same (the decode a weight, the rows an expert unchanged). next: a matmul keeping C f32 (mm_bfp's
8x8 block MACs, accumulated into f32), N 32 a core.
**C in f32** (fused_iq2xxs.cc's mm_f32acc: a C sub-tile's partial sums loaded from f32 memory into the accumulator, the
same mac_8x8_8x8T loop, stored back f32; 32 rows a core, ~52 KB): **corr 0.999971, worst 9.0e-3** (from 1.3e-1: 14x;
what is left bfp16's operand rounding), **5.63-5.65 TFLOP/s** (0.176 a core; -24%: C's f32 traffic a quarter, the
fixed costs a call against 32 rows). a half's two quarters in one pass (C loaded and stored once) does not fit: two
quarters held at once and IRON sizes A's fifo for a third (27 KB), ~1 KB past 64. so f32 is the baseline (the NPU's
results feed the model: 13% worst-case accumulation error is what the KLD protocol would refuse) and speed is won back
inside it: the kernel's 4.3 KB stack, the single pass, the per-core decode.
a core's memory (llvm-size on its elf): .data 4.3 KB (the bf16 grid, kodd, krow32), .bss 9.3 (Bm), fifos ~39 (A 2 x 9,
W 2 x 2.1, C 16), stack 4.3 - ~57 KB. the single pass's third A buffer fits with W single-buffered (a 2 KB tile once a
K-step): **5.89 TFLOP/s (+4.6%)**, the same 9.0e-3 - less than the ~15% hoped: C's traffic was not the cost. a core's
K-step ~11.4 us: decode ~6 (32 rows x 256), two matmuls ~1.2, ~4 unaccounted - waits on A and W (a column's 4 cores
in lockstep on one A broadcast). next: trace a core's stalls (mlir-aie's event trace) before changing more.
**traced** (fused32.py, TRACE=bytes: @iron.jit(trace_config=TraceConfig(...)) - the runtime then supplies and writes
the buffer; parse.py + get_trace_summary; the full 8 columns leave no channel for trace packets, so 1 column, egress
through column 2): every core alike - a K-step's half 0 (decode + matmul) ~12,200-12,580 cycles, half 1 (matmul)
1,747-1,803; **86% of the span in kernels, 14% lock stalls (a constant ~1,175 cycles before each call - handoff, not a
starved buffer), memory stalls 1% of kernel time, the vector unit busy only 34% of kernel time**. so not waits: the
cores are scalar-bound inside the decode (index extraction, row addresses, sign words - no vector gather on AIE2P);
the matmul ~12% of a K-step. next: the decode's scalar path; a K-step's two halves one call (half the handoffs).
**v6: the grid indices read as bytes from the block** (ib[66 r + l]: no 32-bit word assembled from two halves, no shift
and mask an octet - a byte load, a shift, an add, the row's load): one core, back to back, decode 11.65 -> 9.42 us
(-19%), corr unchanged. the array (3 runs each, interleaved, the download running: +-10% a run): v6 167 us mean
(~6.4 TFLOP/s), v5 180 (~5.9) - ~7% (the handoffs and the noise dilute it). the scalar ops a value ~1 cycle: the
op count is the decode's time.
v7 (measured away): a band's 8 scale vectors and sign masks first into small arrays, then one flat 32-octet loop with a
short even body for the software pipeliner: decode 10.17 / 9.52 us against v6's 8.87 / 9.79 back to back - no gain
(the arrays' round trip as dear as the overlap it bought). v6 stays: ~9.2 us a 64 x 256 tile, ~1.8 Gvalues/s a core.
single-core runs scatter ~5%, the array's ~10%, the download writing beside them.

**IQ1_S on the array** (fused32.py, FMT=iq1s: fused_iq1s.cc's fused_step_f32 - its v5 decode, two K halves, 32 rows
a core, C f32; the single pass does not fit beside its 4 KB packed grid and 2 KB index scratch): UD-IQ1_M's gate bytes,
C 128 x 1024, K 4096: **5.70 TFLOP/s, corr 0.999976, worst 9.1e-3** - the first build. IQ2_XXS in the same mode 5.63
(its single pass + v6: ~6.4). so DeepSeek's two expert formats both ~5.7-6.4 TFLOP/s on the NPU: against the GPU's
~27 on its routed experts, ~18% of them the NPU's - an 8K step ~6% faster, the GPU busy throughout, ~2 W for it.

## where a DeepSeek prompt step's time goes (2026-11-12, low-power, rocprofv3, UD-IQ1_M 0.6.9, an 8K step)
14.91 s, the GPU busy 98.2% (538 tok/s under the profiler, 560 without):
| | s | share |
| --- | --- | --- |
| routed experts (grouped matmuls: IQ1_S 2.93, IQ2_XXS 1.63, IQ2_XS 0.32, IQ2_S 0.28) | 5.16 | 35.2% |
| dense matmuls (attention, shared expert, head: Q6_K / Q8_0) | 3.98 | 27.2% |
| attention (sparse, compressed, indexer) | 3.97 | 27.1% |
| hyper-connections | 1.05 | 7.2% |
| other | 0.49 | 3.3% |
the routed experts' work ~139 TFLOP a step (8,192 x 6 x 40 x ~35M x 2): the GPU at ~27 TFLOP/s on them - far past
Qwen's 14.7 (0.6.3). so with the NPU at ~6.6: ~20% of them its, the step ~7% faster; at ~20 (decode 3x faster) ~15%;
the routed experts' ceiling 35%; the dense matmuls (27%: Q6_K, Q8_0 - simpler decodes) would raise it. the energy
is the steadier case: what moves runs at ~2 W, not ~60. (rocprofv3's --memory-copy-trace failed silently here.)

## Qwen: IQ4_NL through the core's parallel lookup (spikes/npu/iq4nl, 2026-11-12)
Qwen UD-IQ3_XXS's experts: down IQ4_NL (45 of 48 layers), gate/up IQ2_S (26) and IQ3_XXS (21); UD-Q4_K_XL's Q4_K and
Q5_1. IQ4_NL (18 bytes a 32: d, then 16 bytes of 4-bit indices into ggml's kvalues_iq4nl): AIE2P's aie::parallel_lookup
(lut<4, bf16>: 16 entries a fetch, the table twice in two banks - mlir-aie's exp and hue kernels use it), indexed by the
raw byte twice - two 256-entry tables, a byte to its low / high nibble's value (4 KB): no bit ops (Peano lowers none
at 128 bits), no scalar work a value. a block: one 16-byte load, two fetches, a concat, a multiply by d. Qwen's own
bytes: **1.65 Gvalues/s a core**, every sign right, worst 9e-3 (d bf16) - the first build, the fastest decoder yet.
the same lookup for a grid (measured away): IQ2_XXS's 256 x 8 as a 2,048-entry table (16 KB), a group's 32 lanes
indexing row * 8 + j (its 4 index bytes broadcast over 8 lanes each), two fetches: 0.57 Gvalues/s against the bf16
rows' 1.11 (interleaved, steady): a row is 8 contiguous values one 16-byte load fetches; the lookup fetches a lane at
a time and still needs the index vector built from broadcasts. so: grid formats (IQ1_S, IQ2_XXS, IQ2_S, IQ3_XXS) rows
loaded by row; small codebooks (IQ4_NL, IQ4_XS likely) the hardware lookup on raw bytes; plain blocks (Q2_K, Q4_K, Q5_1)
vector arithmetic.

## Qwen: IQ3_XXS (spikes/npu/iq3xxs, 2026-11-12) - and subnormal scales
98 bytes a 256 (d, qs[64]: two grid indices an octet, 8 words of four 7-bit sign indices and a 4-bit scale); a
256-entry grid of 4 magnitudes. AIE vectors are 16 bytes at least, so the grid twice as bf16 (iq3_lo: a row's values
in lanes 0-3, iq3_hi: in 4-7, zeros elsewhere; 8 KB): an octet one aligned load from each, or'd (at 512 bits - 4 octets'
lows, then their highs: Peano lowers no 128-bit or). Qwen's own gate bytes: **0.90 Gvalues/s a core, worst 6.7e-3**.
its first run was 99.7% right: **13 of 4,096 blocks have a subnormal fp16 d** - every decoder here had mapped a zero
exponent to 0 (the earlier formats' samples held none). common/fp16.h: the conversion by the bits, subnormals
normalized by their leading bit (__builtin_clz, a rare branch), a power-of-two factor folded in; checked over all
63,488 finite fp16 values (its logic mirrored on the host: none wrong); every decoder routed through it, the array's
two kernels re-checked (corr unchanged).

## Qwen: IQ2_S (spikes/npu/iq2s, 2026-11-12)
82 bytes a 256 (d, qs[32] the indices' low bytes, signs[32] - an octet's byte, explicit -, qh[8] two high index bits
an octet, scales[8] 4 bits a 16); a 1,024-row grid of 8 magnitudes as bf16 (16 KB), an octet one row load; a group's
4 sign bytes one 32-bit word - its mask, no lookup, no parity; its two 16-value scales one vector. Qwen's own gate
bytes: **1.14 Gvalues/s a core, worst 5.4e-3** - the first build. with IQ4_NL (1.65) and IQ3_XXS (0.90), Qwen
UD-IQ3_XXS's three expert formats all decode on the NPU (left: IQ4_XS's one layer, Q2_0's three downs).

## Qwen's formats on the array (fused_qwen.cc, fused32.py FMT=iq4nl | iq3xxs | iq2s, 2026-11-12)
each decoded straight into the matmul's sub-tile order as two K halves, C in f32 (common/mm_f32.h, shared now):
IQ4_NL two fetches a row-block (an octet an 8-lane slice); IQ3_XXS a band's 8 rows' lo rows or'd with their hi rows at
64 lanes; IQ2_S 8 rows' grid rows, its sign bytes as they are, two scale vectors a group (16 rows a core: its 16 KB
grid). Qwen's own bytes as a 4096-wide matrix (its expert shapes are smaller - K 2560 / N 640 for gate and up, the
down's K 640 not a 256 multiple: their tiling later), C 128 x N:
| format | TFLOP/s | corr | worst |
| --- | --- | --- | --- |
| IQ4_NL | 3.39 | 0.999979 | 9.6e-3 |
| IQ3_XXS | 3.62 | 0.999970 | 9.1e-3 |
| IQ2_S (16 rows a core) | 2.85 | 0.999968 | 8.9e-3 |
all right the first build; half DeepSeek's (first versions): IQ4_NL's scale every 32 values - 8 fp16 -> bf16 a row a
K-step, the last rounding to bf16 scalar soft float. against the GPU's 14.7 TFLOP/s on Qwen's experts, ~3.5 is a fifth.
**fp16 -> bf16 by the bits** (common/fp16.h's fp16_to_bf16_shift: the f32 bits, rounded nearest-even by integer ops -
checked against ml_dtypes on all 190,464 cases, shifts 0/2/3): IQ4_NL 3.39 -> **4.60** (+36%, worst 9.6e-3 -> 5.2e-3),
IQ3_XXS 3.62 -> **5.01** (+38%), IQ2_S 2.85 -> 2.87 (its scales rarer); DeepSeek's two the same speed (IQ2_XXS 6.18,
IQ1_S 5.2-6.2 over three runs) and closer (worst 9.0e-3 -> 7.0e-3, 9.1e-3 -> 6.9e-3). no scalar float left in a decode.
**IQ2_S's grid packed** (fused_qwen.cc QFMT 3, FMT=iq2s2; iq2s_grid2.h): its magnitudes are 8 / 25 / 43 alone, so a
row is 8 two-bit codes in 16 bits - 2 KB for the grid, not 16 KB; a row's code over its 8 lanes, a lane's field masked,
two compares and two selects to bf16 (as IQ1_S's). 32 rows a core again: **2.83 TFLOP/s** (0.088 a core) against 2.76
at 16 rows the same run, the same corr 0.999977 / worst 7.5e-3. so the grid's memory was not what held IQ2_S: the
scalar work a value is (an index from two bytes, a sign byte, the scale nibbles - per 16 values, twice IQ2_XXS's). kept
(14 KB freed for buffers); the next lever is that scalar path, not the rows.
**what holds IQ2_S** (same session, 32 rows a core, TFLOP/s): ablations (ABL=, timing only, wrong values): the packed
build 2.80; its index without the high bits 2.92; one sign byte, not 8, 2.74; no group scales 2.19; all three 1.62 -
less work, slower: the cost is the compiler's schedule of this loop, not its op count. **the index and sign path in
vectors** (QFMT 4, FMT=iq2s3: a group's 8 rows' index, high-bit and sign words, the 32 indices and 4 sign masks by
shifts and selects at 32 lanes, as IQ2_XXS's v5): right (corr 0.999977) but **2.26-2.34** against 2.90 - Peano cannot
copy a stored vector's lanes back to scalars (copyPhysReg x0 -> r: a crash), and the only form it takes, reading the
indices back through a volatile pointer, stalls the loop. inline asm is not supported (no barrier). kept the packed
build (QFMT 3); the next look is the loop's own asm (the pipeliner's II), not more rewrites by guess.

## the GPU beside the NPU (2026-11-12, low-power, DeepSeek UD-IQ1_M, 0.6.9, an 8K prompt + 128 tokens)
alone 507 / 509 tok/s prompt; beside the NPU's memcpy loop (60-64 GB/s read + write) 489 / 498 / 511 - the low two
with the cache squeezed (100.9-104.9 GiB: the BF16 download's Xet RAM growth), the same budget (106.8 / 107.3 GiB) 509
against 511: no prompt loss. decode 15.0 -> 13.2 (-12%, bandwidth-bound - the literature's -14%). the NPU's work is
the prompt's, never the decode's.

## the literature (Strix Point / Krackan unless said; Halo's own numbers unmeasured)
- array: 8 x 4 compute tiles (64 KiB data + 16 KiB program each), 8 memory tiles (512 KiB), shim row; 16 hardware
  contexts. ~1.8 GHz. int8 512 MAC/tile/cycle: 59 TOPS peak, 56.3 by hand, 51.0 xrt-smi gemm (destevez.net/?p=23380);
  IRON GEMM 38 TOPS int8, 14.7 bf16 (arXiv 2512.13282). MX block-FP: 1024 MAC/cycle theoretical. no native int4.
- DRAM: ~50 GB/s measured (2512.13282), < 40 read (Gemma3 on NPU, arXiv 2602.06063) - the NoC's, not the bus's.
- buffers: amdxdna imports/exports dma-buf and maps user VAs (ubuf); XRT bo from a 4K-aligned userptr. HIP <-> XDNA
  zero copy unproven.
- launch: ~72 us a no-op (xrt-smi); ~4.9 ms a reconfiguration.
- power: 1.1-1.8 W under LLM load (2602.06063) against the iGPU's 53-58.
- concurrency on Halo (sleepingrobots.com, FastFlowLM beside llama.cpp): 1.42x together; the GPU's decode -14%, the
  NPU's -6% - the memory's bandwidth shared.
- FastFlowLM (Linux since 2026-03, NPU kernels closed): Halo Llama-3.2-1B 39.5 tok/s decode, Qwen3-8B 8.2 (GPU 19.7).

## osmos's questions
1. measured here: the NPU's read bandwidth, a launch, int8 GEMM TOPS, and the GPU's loss beside it (a DeepSeek
   prompt step, a decode).
2. a HIP buffer (hipMalloc, and host_slots' registered pages) imported by the NPU: zero copy or not.
3. the format: osmos's experts are IQ1_M / IQ2 / IQ3_XXS codebooks (and Q2_K, Q5_K). the NPU wants int8 / bf16 /
   MX. an int8 copy is 4x their bytes (no room); dequant on the AIE's vector units (codebook gathers?) unknown.
   DeepSeek's originals are MXFP4: does AIE2P take MX4?
4. where it pays: work the GPU does far under its ceiling - prompt experts at 14.7 TFLOP/s (Qwen, 0.6.3) - beside the
   GPU, not instead of it; never bandwidth-bound decode.

## DeepSeek's experts through the engine's path (2026-11-12): gate + up at the real shape, from C++, zero copy
**the kernel** (fused/fused_ds.py, fused_iq2xxs.cc ROWSTRIDE 132): an expert's ffn_gate_exps and ffn_up_exps
(IQ2_XXS, 2304 rows of K 5120) for 128 tokens in one launch, the weights read as GGUF lays them (1,320-byte rows; a
W tile a K-step pair - two 66-byte blocks, the DMA's 4-byte words - for 24 rows; core i rows (32 p + i) 24 for passes
p 0-2: 2304 = 3 x 32 x 24); no host relayout. mm_f32acc's 2 x 2 sub-tile loop assumed an even NR / 8 (24 rows: 3 -
its last step wrote over the next token block's sums, NaN in tokens 8-127): an odd tail added. blk.20 expert 0 and
blk.37 expert 311: corr 0.999977 / 0.999978, worst 7.8e-3 / 7.7e-3; **893-901 us on the NPU, 6.70-6.76 TFLOP/s** (6.04
GFLOP) - above the 4096-square tests.
**from C++** (host/ds_npu.hip: final.xclbin + insts.bin, xrt::kernel MLIR_AIE, opcode 3), each bit-identical to the
Python run's C: XRT's own buffers 1,019 us a launch end to end; the weights in HIP-registered host pages (the expert
cache's kind) as a userptr BO 1,018; and A, C hipMalloc'd (the step's buffers) imported as dma-bufs, C read back by
the GPU, 970-978 (6.2 TFLOP/s end to end). a userptr BO over an expert costs 87 us to make; a sub-BO of one BO over
the whole region 0.12 us (and bit-identical): the engine wraps each region once and carves an expert's view a launch.
against the GPU's ~27 TFLOP/s on these experts: the NPU's launch is ~4 of the GPU's expert matmuls in time.

## both DeepSeek gate/up formats (2026-11-12)
**IQ1_S** through fused_ds.py (FMT=iq1s; fused_iq1s.cc ROWSTRIDE 100: a K-step pair 100 bytes a row, 1,000 a row of
5120): blk.0 expert 0, **914 us, 6.61 TFLOP/s**, corr 0.999982, worst 7.8e-3 (IQ2_XXS's rerun 860 us, 7.02). common/
mm_f32.h now has the odd sub-tile tail (both kernels' NR 24). with IQ2_XXS: gate and up in 38 of UD-IQ1_M's 40 layers.
**two formats live at once** (host/ds_two.hip): both xclbins registered, a hardware context each (each the whole
array) - accepted. a launch alone 923 / 942 us; alternating every launch 3,588 / 3,621 (a switch ~2.7 ms); in layers
of 20 launches each, alternating 1,068 a launch. the engine switches at most once a layer (~50 parts, ~50 ms): ~5%.
one xclbin with both decoders (a format argument) would take that away - later.

## DeepSeek's down on the NPU (2026-11-12; fused_ds.py KIND=down, the kernels' WHOLEK)
K 2304 -> N 5120: a row's 9 blocks are no whole 4-byte words (IQ2_XXS 594 bytes, IQ1_S 450), a core's 16 rows are -
so a core's W tile is its 16 rows whole, read once a pass (the column's 64 rows contiguous), block s decoded at K-step
s; 10 passes of 32 x 16 rows. IQ2_XXS blk.5 expert 0: **549 us, 5.50 TFLOP/s**, corr 0.999978, worst 8.2e-3; IQ1_S
blk.0: **560 us, 5.39**, corr 0.999983, worst 7.1e-3. A is read again each pass (10 x 332 KB a column); held in the
memtile it would not be - later. UD-IQ1_M on the NPU now: gate/up 38 of 40 layers, down 20 of 40 (IQ2_XS's 10 and
IQ2_S's 10 left, and IQ2_XS's two gate/up).

## every UD-IQ1_M expert matrix on the NPU (2026-11-12, fused_ds.py)
| format, kind | us a part | TFLOP/s | corr | worst |
| --- | --- | --- | --- | --- |
| IQ2_XXS gate + up | 860-901 | 6.70-7.02 | 0.999977 | 7.8e-3 |
| IQ1_S gate + up | 914 | 6.61 | 0.999982 | 7.8e-3 |
| IQ2_XS gate + up (fused_iq2xs.cc, new) | 1,330 | 4.54 | 0.999979 | 8.6e-3 |
| IQ2_XXS down | 549 | 5.50 | 0.999978 | 8.2e-3 |
| IQ1_S down | 560 | 5.39 | 0.999983 | 7.1e-3 |
| IQ2_XS down | 655 | 4.61 | 0.999979 | 8.1e-3 |
| IQ2_S down (fused_qwen.cc QFMT 3, its grid packed) | 1,042 | 2.90 | 0.999979 | 7.9e-3 |
fused_iq2xs.cc: as IQ2_XXS's v6 - the grid as bf16 (512 rows, 8 KB), the 7-bit sign fields (bits 9, 25 of a group's
two words a row) to sign bytes by parity in vectors, a group's two scales two vectors; right on its first build.
fused_qwen.cc takes ROWSTRIDE / WHOLEK (its per-format BLK). gate/up 40 of 40 layers, down 40 of 40.

## the engine's first A/B (2026-11-12, low-power, DeepSeek UD-IQ1_M, an 8K prompt + 32, 106 GiB; spikes/npu/bench)
forward_npu at share 0.15 runs end to end: 80 calls a step (gate + up and down in all 40 layers), 3,002 parts, the
host waiting ~3.4-3.8 s on the NPU; the same answer every NPU run (stream b7ae38986f422c97), the GPU's its own
(7c3658b65fae8e5e; at 0.05 the NPU's sums move no token: the GPU's hash). the GPU idle on the NPU 60-130 ms a step -
its own rows outlast the NPU's in ~60-70 of 80 calls: the orchestration is not what costs.
prompt tok/s, each run its own process: GPU alone 553 555 556 556 553 558 | 498 (a sysfs sampler) 420 (rocprofv3) 487;
NPU 0.15: 552 532 552 | 437 409 432 (sampler) 458 (rocprofv3) 432. both bimodal - ~555 or ~430-490 - the slow mode
in both (the NPU's more often: 5 of 8, the GPU's 3 of 9). no gain to measure at this noise.
**the noise** (rocprofv3, a slow GPU run against a fast NPU run): attention and hyper-connection kernels the NPU never
touches swing a second between runs - scores_kernel 1.40 / 0.92 s, hc_post 0.75 / 0.36, index_score 0.26 / 0.56;
the lent step taken in every run (no split). the NPU's own effect in the trace: the routed experts' matmuls -1.1 s
(group -0.56, group_gemm -0.28, gemm -0.31), unpack +0.22 s (its reads in sub-tile order, uncoalesced), pack +0.04.
**the GPU beside a busy NPU** (contend.sh: the gate + up kernel looped through a GPU-alone prompt, 90 GiB, twice
each, identical): alone 556 / 11.4 decode; the NPU's weights in its own XRT buffer 532 (-4%) / 10.6; in a 12 GiB HIP-
registered region through user pointers (the cache's kind, SVA) 511 (-8%) / 10.6 - the NPU's traffic ~4% (A read
again by every column every pass: ~35 MB a gate + up part, 26 a down), the IOMMU's walks over 4 KiB pages ~4% more.
power is not it: package 62.7 W with the NPU against 69.6 alone (a sampled pair), the GPU's clock near the same.
so the ~7% the NPU's share would save is about what its traffic and translations cost the GPU - next: A once a part
(broadcast across the columns from one shim, or held in the memtiles: the down's 332 KB fits), the cache in 2 MiB
pages (the NPU's walks), the unpack coalesced; and the slow mode's cause (both runs) before any A/B claims a number.

## what bounds the fused kernels at DeepSeek's shape (2026-11-13, performance)
fused_ds.py with timing-only switches (the kernels' SPLIT: 1 the decode once a pass, 2 no matmul, 3 no work at all):
IQ2_XXS gate + up 1,119 us whole, **1,168 with no work at all**; the down 523 / 564 - the cores wait on their streams.
each core's A is the whole A again each pass (gate + up 6 x 737 KB = 4.4 MB a core a part, the down 10 x 332 KB): at a
core's stream port (~4-5 GB/s) that is the kernel's time; the broadcast (one A stream for 32 cores) cut DRAM's reads,
not what each core receives. the decode (~0.5 ms a core's rows once) hides behind it.
**measured away: tokens split, not rows** (fused_ds2.py, fused_iq2xxs.cc MSPLIT: a core holds all its 72 rows for 32
tokens at a time, 4 token passes a matrix, A once a matrix - 1.5 MB a core - its rows decoded a K half at a time, 4
times a part): right (corr 0.999977), but **2,769 us**: streams alone 666 (W now 4 x a column's rows, ~3 MB a column
channel), no decode 733 - the decode 4 x ~0.5 ms is the time. the rows tiling sits near the balance (streams ~1.1 ms,
decode ~0.5 behind them); faster needs both less A a core and a faster decode at once (64-token passes - not in a
core's 64 KB as laid out - and a 2x decode). kept: fused_ds.py's tiling.
**batching launches: measured away.** queued (the engine's way) a launch costs 902 us against 1,463 one at a time -
XRT overlaps a queued launch's setup; what is left is a call's first (~60 ms a prompt). the cost that is there: a
layer's gate + up and down are two kernels, two hardware contexts - a switch ~2.5 ms, ~244 a prompt (~0.3 s). one
design for both does not fit (a core's program 11.5-13 KB of 16, the two kinds' row counts 24 and 16).
**the engine** (an 8K prompt, 106 GiB, performance, two to three rounds interleaved, evictions ~0): GPU alone 626 tok/s;
the NPU writing its rows in place (no unpack) 10% 637; with A broadcast 10% 641 (+2.4%), **15% 642.5 (+2.6%)**, 20%
635.5 - there the GPU waits ~305 ms on the NPU: its time is the critical path past 15%. UD-IQ1_M ppl (8,191 tokens,
2,048-token steps) 2.4623 with the NPU at 15% against 2.4591 alone (+0.13%: its bfp16 A).

## 0.7.0: NPU mode's KL (DeepSeek, share 0.15, 0.6.6's protocol, paired against GPU-only)

d KLD (NPU - GPU, +- its standard error): UD-IQ1_M wiki -0.0095 +-0.0021, hold0..3 +0.0002 -0.0008 -0.0004 +0.0005;
osmos-evo-A wiki +0.0001 +-0.0013, hold0..3 +0.0005 +0.0001 +0.0011 +0.0005 (each +-0.0003..0.0007). within the noise
of a different rounding (the NPU's bfp16 A, bf16 W) - no cost to the model's distance.

## 0.7.0: Qwen's NPU mode (src/q4x/hip_q4x_npu.c), and the down's layout bug

the down's input is the swiglu's x16 - mm's tiled f16 (16 x 16 fragments, mm::x16_at), not rows. the first build
packed it as rows: the NPU's down rows against the GPU's corr 0.01, wiki KL against Qwen's own GPU run 0.32 (ppl 2.34
against 2.04) - while every bench's ids matched (decode is the GPU's; 32 greedy tokens are no check of a prompt's
bits). found by a check mode: the NPU's rows into scratch, the GPU's kept, compared a layer (gate / up 0.99994, the
down 0.01); the down's inputs dumped and scored in numpy - the NPU right for the rows it was given. fixed (pack
through x16_at): the down 0.9999. the pack test had encoded the same wrong layout; it now packs mm's own.

the fixed build, 0.10, against Qwen's own GPU run at 262K (0.6.9's references; q4x_kld, steps of 4,096): wiki KL
0.0120 (ppl 2.0602 / 2.0361), hold0..3 0.0040 / 0.0036 / 0.0024 / 0.0043 (ppl within -0.08 .. +0.19%). for scale,
0.6.9's 512K against 262K: 0.0212, 0.0125 / 0.0106 / 0.0086 / 0.0138 - NPU mode a third of that.

speed, the fixed build (8K prompt in 4K steps, performance, five rounds interleaved, evictions 28-400 ms a run): GPU
929.9 tok/s, 0.05 954.8 (+2.7%), 0.075 948 (three rounds), 0.10 947.1, 0.15 919, 0.20 859, 0.25 838 - the NPU past
0.10 the step's critical path. Qwen's default 0.05 (OSMOS_NPU_SHARE_QWEN). the first build's numbers (+3% at 0.10)
were its wrong down's; the IQ2_S cost scaling's A/B (flat 925 against scaled 958 at 0.10) ran on it too - the bug
changed the down's values read, not any launch's work, so the timing holds. decode the GPU's alone: ids the same.

## 0.21.0: XDNA 2 redesign, strict determinism, 0-ULP bit-exact Q8_0 proof, and dense LFM3 offload (2026-11-29)

### 1. Memory & driver foundations
- **2 MiB THP backing (`src/mem/hip_host_slots.c`):** with `--npu`, expert caches >= 2 MiB allocate via 2 MiB-aligned `mmap` + `MADV_HUGEPAGE` + `MADV_POPULATE_WRITE` before `hipHostRegister`. Verified via `/proc/self/smaps` in `test_npu_live_gpu`: 8 MiB `HostSlots` receives `AnonHugePages=8192 kB` (100% 2 MiB hugepages, 512x fewer IOMMU page walks) with exact `OsmosLedger` accounting.
- **Zero-churn async XRT driver (`src/npu/npu_xrt.cpp`):** pre-allocates `a_sub[kind][p]` once in `npu_open` (sizing `n->a` only to loaded kinds), splits `npu_run` into async `npu_submit` + `npu_wait` (keeping `Prepared` sub-BOs alive until completion and draining inflight runs on `npu_close`), and tracks `Dma::off` + `Dma::bytes` so ROCm suballocated (`< 2 MiB`, `off != 0`) `hipMalloc` buffers export/import cleanly at any `--max-tokens`.

### 2. Kernel precision & 8-column Qwen `SPLIT_MATS`
- **`conv_even` rounding:** all MoE IRON kernels (`fused_iq2xxs.cc`, `fused_iq1s.cc`, `fused_iq2xs.cc`, `fused_qwen.cc`) switched from AIE2P default truncation (`floor`) to `aie::rounding_mode::conv_even`, cutting RMSE vs FP64 GPU by ~35% and bias by ~34x (`corr 0.999981-0.999988`).
- **Qwen 8-col `SPLIT_MATS` (`fused_qwen.cc`, `fused_ds.py`, `iq3xxs_grid4.h`):** replaced `iq3_lo`/`iq3_hi` 8 KiB tables with a compact 2 KiB 4-element table (`iq3xxs_grid4.h`), freeing 6 KiB for double-buffered `AD=2` and moving Qwen gate+up to 8-col single-pass `SPLIT_MATS` (`cols 0..3 = gate`, `cols 4..7 = up`, `NR=40`):
  - `iq3xxs` gate+up: `573 -> 301 us` (**2.79 TFLOP/s, 1.90x faster**)
  - `iq4nl-down`: `403 -> 123 us` (**3.41 TFLOP/s, 3.28x faster**)

### 3. Strict determinism on MoE (DS4 & Q4x)
0.7.0 assigned NPU work dynamically from token counts (`floor(share * pairs / 128)` or first whole 128-token entries in table order), which changed bits whenever a prompt split across chunks or ran batched (`S > 1`).
- **Static Bresenham expert ownership (`npu_owns_expert(e, E, share)` in `include/osmos/npu/npu.h`):** every expert `e` is statically owned by either NPU or GPU independent of token count, chunk split, or concurrent batch (`S=1` vs `S=2`).
- **Safe tail staging (`NpuTailCopy` + `npu_copy_tail` in `kernels/npu_pack.hip`):** partial `< 128`-token parts write into dedicated registered tail scratch (`npu_tail_c0/c1`) and scatter only their valid `m` rows into `ga`/`up`/`out`, never clobbering adjacent GPU experts' rows.
- **DS4 overflow fix & skew headroom (`src/ds4/hip_ds4_npu.c`):** active on all prompt reads (`f->reading`) and large steps (`P >= E`). Giving `2x` skew headroom (`DS4_NPU_MAX_BATCH = 192`) eliminated NULL-stream overflow chunks (which previously forced GPU syncs and regressed -12%) and switched events to `hipEventDisableTiming` (avoiding bogus `hipEventElapsedTime` reads).
- **Live MoE verification (`performance`, 8,192 tokens, step 4,096):**
  - `osmos-evo-1017` (`dbench`): GPU `635 / 630 / 583` (median `630`) -> **NPU `share=0.08`: `646 tok/s`** (`+2.5%`, 161 calls, 0 overflows, identical 32 decoded tokens `90b407589c62e31f`). Default `OSMOS_NPU_SHARE_DS = 0.08f`.
  - `qwen38-ud-iq3_xxs` (`q4x_bench`, static `IQ2_S` 0.55x scaling): GPU `934.9 / 941.3` (mean `938.1`) -> **NPU `share=0.06`: `947.0 tok/s`** (`+1.0%`, identical 32 decoded tokens `5e82f3cb13e3ba73`). Default `OSMOS_NPU_SHARE_QWEN = 0.06f`.
  - Live E2E `test_npu_live_gpu` on 38B Qwen3.8-Flash (`15,222` XDNA 2 dispatches): **0 differing bits** across repeatability, split `130+62`, split `37+155`, batch `S=2`, and 0 ledger leaks.

### 4. 0-ULP bit-exact GPU <-> XDNA 2 Q8_0 proof and roofline law
To evaluate whether GPU and XDNA 2 can produce literally identical IEEE-754 bits on `Q8_0` dense matmuls:
- **Exact hardware match proved (0 / 262,144 differing bits across 536.9M MACs on real `osmos1.7b-Q8_0.gguf` weights):** AIE2P `vadd.f` (`aie_add` in `mlir-aie/python/utils/aie_fp32.py`) pre-rounds the smaller operand onto the larger operand's ULP grid with subnormal FTZ before adding. Matching this on Radeon 8060S (`wmma_i32_16x16x16_iu8_w32` + ~15-instruction `aie_add_dev`) against 32-core XDNA 2 dense INT8 (`mmul<8,8,8>`, `USE_VADD=1`) gave **0 differing bits** across all 262,144 FP32 outputs (`[256, 1024]`).
- **Roofline law (why production keeps GPU on `mm_f16` + XDNA 2 on `BFP16`):**
  - GPU `mm_f16` on `Q8_0` (`[2048, 7680]`): **37.6 TFLOP/s**
  - GPU `mmq_q8` FMA (per-32-block INT8): 23.8-25.7 TFLOP/s
  - GPU `mmq_q8` bit-exact (`aie_add_dev`): 7.5-8.0 TFLOP/s
  - XDNA 2 INT8 `Q8_0`: 4.25 TOPS (`25.7 + 4.25 = 29.95 TF < 37.6 TF` — moving GPU off `mm_f16` loses net throughput!).
  - Note: AIE2P `mmul_8_8<8,16,8>` is 2:4 sparse-B; dense INT8 is `mmul<8,8,8>` (512 MACs/cycle = 40.96 TOPS at 1.25 GHz).

### 5. Dense `Q8_0 -> BFP16` prompt offload on `osmos1.7b` (LFM3)
- **Kernel (`spikes/npu/fused/fused_q8.cc`, `fused_q8.py`; `q8-dense-gu/`):** 8-col `SPLIT_MATS` (`cols 0..3 = gate`, `cols 4..7 = up`, `NR=32`, `PASSES=2`, `M=256`, `M_TILE=32`, `WD=2`, `conv_even`) computes columns `[0, 1024)` (13.3% of `osmos1.7b`'s 7,680 FFN width) and drains directly in strided `ROWMAJOR` (`stride = 7680`) into `f->ga` and `f->up` — zero merge copy and zero tail staging buffer. Hits 8.73 TFLOP/s marginal (97% of the A-port `0.281 * NR = 8.99 TF` stream ceiling).
- **Engine integration (`src/lfm3/hip_lfm3_{make,step,seq}.c`, `src/run/hip_engine_lfm3.c`):** runs `[0, 1024)` on XDNA 2 concurrently with `[1024, 7680)` on GPU `mm_tokens_x16` using a non-blocking `f->npu_st` side stream so `npu_pack_a_dense` overlaps GPU matmul. Active on every prompt read regardless of chunk length so arbitrary splits stay 100% bit-exact (`NR=40` / 1,280 cols measured -3.2% as NPU became critical path; `NR=32` / 1,024 cols hides completely behind GPU; `ffn_down` at `N=2048` is too narrow for `NR=32`).
- **Live verification (`osmos1.7b`):**
  - Speed (`lfm3_run`, 4 interleaved rounds, 8,192 tokens, step 4,096): GPU mean `7,038 tok/s` (`1.164 s`) -> **GPU+NPU mean `7,118 tok/s` (`1.151 s`, peak `7,163.8 tok/s`, +1.1% to +2.7%)**, decode unchanged (`94.87` vs `94.38 tok/s`).
  - Quality (2,047 real tokens): GPU ppl `9.79934` vs NPU ppl `9.80190` (**dPPL +0.0262%**, **mean KL 0.000122**, **99.41% top-1 agreement**, **64/64 identical greedy tokens `f2f7e07a961d3bd0`**).
  - Live E2E `test_npu_live_gpu` + `osmos-serve --npu`: **0 differing bits** across repeatability, split `130+170`, split `37+263`, batch `S=2`, and suballocated `max_tokens=128` (`128+128+44`), with 0 ledger leaks.

## 0.41.0: Universal shape-agnostic 2D-ATB XDNA 2 dense GEMM engine (`NpuDense`)

### 1. Why prior NPU kernels plateaued (and how 2D-ATB breaks the ceiling)
0.7.0 / 0.21.0 hardcoded one xclbin per `(model, shape, quant)` with on-core dequantization (`1.1 Gvalues/s/core`) and 1D column streams (`A` broadcast over 1 column), capping dense throughput at `8.73 TFLOP/s` (`+1.1%` on `osmos1.7b Q8_0` only) and `~9.5 TFLOP/s` on MoE.
- **Single universal dynamic-shape 2D-ATB v3 `bfp16ebs8 -> bf16-acc` contiguous bf16-drain kernel (`spikes/npu/atb/atb_bfp16.{cc,py}`, `tools/npu/build.sh atb`):**
  - 4x8 AIE2P array (32 cores) with true 2D broadcast: `A` (`M_WAVE=512 = 4x128`, `ROWS`-outer) broadcasts horizontally across all 8 columns; `B` (`N_WAVE=1024 = 8x128`) broadcasts vertically down all 4 rows; `K_STEP=64`; `aie::rounding_mode::conv_even`.
  - **v3 silicon breakthroughs over v2 (`15.7–29.4 TF` → `27.5–33.0 TF` in normal `default` power mode):**
    - Zero-copy `bf16` `C` drain (`C2 depth=1` → `C3 depth=2` MemTile) halves `C` output bytes (`1.0 MiB/wave` vs `2.0 MiB/wave` F32) and unlocks Strix Halo's **full-duplex `79.1 GB/s`** L3 Shim R+W path instead of `v2`'s serialized `~38 us/wave` F32 drain stall (`+75.5%` on `K=1024`, `+44–49%` on `K=2048`, `+18–19%` on `K=5120`).
    - `nw`-outer, `mw`-inner loop with contiguous `g = nw * m_waves + mw` `C` drain keeps each `1024`-col `W` wave hot in Strix Halo's 32 MB MALL across `M`-waves while avoiding strided DRAM page misses.
    - Eliminates `atb_zero_c` via `atb_mac_first` (`.mul()` on `k=0`), sets rounding mode once at startup (`atb_init_rnd`), and enables `AIE_LOOP_GPR_REALLOC` (`38.23 TF` pure 32-core ceiling at `K=64`).
  - Dynamic `(m_waves, k_steps, n_waves)` BD programming emitted at runtime in pure C++17 (`src/npu/npu_atb_txn.{h,cpp}`, `src/npu/atb_bfp16_dispatch.inc`, vendored Apache-2.0 `TxnEncoding.h`) — zero Python/MLIR/LLVM runtime deps, one `139.6 KB` `atb-bfp16/final.xclbin` (`11.8 KB` gzipped tarball) serves every shape and quant format in a single contiguous NPU dispatch per matrix.
  - **Measured silicon ceiling (`Power Mode: default`):** **`32.99 TFLOP/s`** solo (`2048x5120->18432`, `96.3%` of Strix Halo's `56.5 GB/s` 8-col read ceiling), `31.82 TF` (`4096x2048->3072`), `31.57 TF` (`4096x2048->7168`), `27.53 TF` (`4096x1024->7168` at `72.2 GB/s` full-duplex). (L2-stationary `A` `K_STEP=128` spike proved `35.24 TF` / `40.06 TF` marginal on fixed `K <= 2560`; `bfp16ebs8-C` was rejected after simulation showed `5.1–6.6%` error on heavy-tailed LLM outliers vs `1.3–1.9%` for `bf16-C`.)
- **Format-agnostic GPU `stream-W` packer & LDS-coalesced `bf16->f32` unpacker (`kernels/npu_atb_pack.hip`):**
  - Packs F32 or tiled `x16` activations (`ROWS`-outer) and ANY of the 29 `quant::Type`s (plus `QTYPE_F16` and native `Fq4Mat` wide/packed via `fq4_layout.h`) on GPU directly into 2D-ATB `bfp16ebs8` dma-buf scratch (`0.05–0.33 ms` at 40 CUs) — zero permanent extra weight RAM and 100% `OsmosLedger`-tracked scratch (~20–144 MiB).
  - Unpacks contiguous `bf16` `c_buf[0..1]` into strided F32 `y` via a zero-bank-conflict 4 KiB LDS tile kernel (`16x128` tiles, 100% coalesced 4 KiB reads and 512 B/row writes, `40–250 us`), overlapping `c_buf[0]` unpack with `NPU[1]` on paired projections (`gate+up`) and eliminating external scratch dma-buf pinning.
  - Running `pack_a` + `pack_w` on the caller stream immediately before `gpu_fn` eliminates cross-stream event latency and prevents `mm_tokens_x16` from starving the packer of CUs; `gpu_r == 0` (`share=1.0`) skips `mm_x16_whole`.
- **Strict floor partition (`npu_dense_cols` in `include/osmos/npu/npu_dense.h`):**
  - Static `floor((rows * share + 1e-3) / 1024) * 1024` guarantees `nc / rows <= share` (never over-assigning 50% on `rows=2048` at `share=0.40`, or 89% on `rows=1152` at `share=0.50`), pure function of `(rows, share)` independent of `n`, prompt split, or batch size.
  - `--npu-share` extended to `(0, 1.0]` (`OSMOS_NPU_SHARE_DENSE = 0.50f`) for both peak hybrid throughput and low-wattage 100%-NPU operation (`45–70 W`).

### 2. Integrated families & E2E verification
Wired across four families/subsystems: `lfm3` (`osmos1.7b`), `mg` (`Muse-Glimmer-1.5` 30B INT4-Q4_K, keeping native W4A8 `fq4` on GPU tail + decode), `m5` (`NemoChonk-Nano 95B`), and `vision` (`OsmosVision`: Pixtral, Qwen3-VL, and Muse ViT, keeping dual-part `x16+x16_lo` `vit_down_residual` / `ffn_down_hi` on GPU for deep-ViT outlier precision).
- **Determinism & guarantees (`test_npu_dense_gpu`, `bench_npu_410.py`):** 0-ULP repeatability, arbitrary prompt split invariance, concurrent batch invariance, `drafted == plain` (verified with DFlash2 on `lfm3-q4` and `mg`, inline MTP on `m5`), decode 100% NPU-free (0% decode regression), 0 ledger leaks, full host ASan/LSan/UBSan clean, `NPU=0` stub clean.
- **Full-model Perplexity & KL (`ekld` on real English `calib16k-text.txt`, `READ=1`):**
  - `osmos1.7b Q8_0` (1023 tok): GPU `NLL 2.86499` | `share=0.40` `mean KL 0.00034` (`top-1 98.92%`) | `share=1.00` `mean KL 0.00172` (`top-1 98.14%`)
  - `osmos1.7b Q4_0` (1023 tok): GPU `NLL 3.24741` | `share=0.40` `mean KL 0.00290` (`top-1 98.14%`) | `share=1.00` `mean KL 0.00366` (`top-1 96.29%`)
  - `Muse-Glimmer-1.5 Q4_K` (1023 tok): GPU `NLL 1.81120` | `share=0.50` `mean KL 0.00416` (`top-1 97.26%`) | `share=1.00` `mean KL 0.00571` (`top-1 95.80%`)
  - `NemoChonk-Nano 95B --q8-dense` (511 tok): GPU `NLL 2.10379` | `share=0.40` `mean KL 0.00435` (`top-1 96.09%`) | `share=1.00` `mean KL 0.00519` (`top-1 94.13%`)
  - Vision Pearson corr vs GPU (`share=0.40`): Pixtral `0.9975`, Qwen3-VL `0.9995`, Muse ViT-G/14 `0.99991` (real `quads.jpg`, `0.9966` on `32x32` synthetic) — identical to v2 to 6 decimal places.

### 3. Real E2E Performance & Power (`v3`, `140W performance` & `70W power-saver`, cold prefill `--no-slots`)
| Model / Workload | Profile | GPU-only | Best Split (`share`) | Speedup | Energy (`mJ/t` or `J/img`) | `share=1.0` (Power Mode) |
| --- | --- | --- | --- | --- | --- | --- |
| `Muse-Glimmer-1.5` (30B Q4_K, 2K PP) | 140W | 687.0 t/s (130.4W) | **868.0 t/s** (`0.50`, 125.6W) | **1.26x** | `189.8 -> 144.8` (**-23.7%**) | 512.3 t/s @ **69.7W** (`136.1 mJ/t`, -28.3%) |
| `Muse-Glimmer-1.5` (30B Q4_K, 2K PP) | 70W | 498.8 t/s (62.0W) | **646.9 t/s** (`0.50`, 66.7W) | **1.30x** | `124.3 -> 103.0` (**-17.1%**) | 492.6 t/s @ **56.0W** (`0.99x` GPU, `113.7 mJ/t`) |
| `NemoChonk-Nano` (95B `--q8-dense`, 2K PP) | 140W | 1752.5 t/s (114.9W) | **1917.9 t/s** (`0.50`, 106.1W) | **1.09x** | `65.6 -> 55.4` (**-15.5%**) | 1557.7 t/s @ **91.3W** (`58.6 mJ/t`) |
| `NemoChonk-Nano` (95B `--q8-dense`, 2K PP) | 70W | 1510.7 t/s (71.9W) | **1689.7 t/s** (`0.50`, 70.9W) | **1.12x** | `47.5 -> 41.9` (**-11.8%**) | 1423.3 t/s @ **65.1W** (`45.7 mJ/t`) |
| `osmos1.7b-Q4_0-QAT` (4K PP) | 140W | 8248.8 t/s (96.6W) | 8228.3 t/s (`0.60`, 95.2W) | 1.00x | `11.7 -> 11.6` (-0.9%) | 5739.1 t/s @ **73.1W** |
| `osmos1.7b-Q4_0-QAT` (4K PP) | 70W | 6479.0 t/s (55.2W) | **6781.4 t/s** (`0.50`, 54.3W) | **1.05x** | `8.5 -> 8.0` (**-5.9%**) | 5427.9 t/s @ **48.5W** |
| `osmos1.7b-Q8_0` (4K PP) | 140W | 8860.1 t/s (76.5W) | 8527.2 t/s (`0.60`, 87.1W) | 0.96x* | `8.6 -> 10.2` | 5793.5 t/s @ **67.5W** |
| `osmos1.7b-Q8_0` (4K PP) | 70W | 5985.8 t/s (43.5W) | **6836.7 t/s** (`0.50`, 51.4W) | **1.14x** | `7.3 -> 7.5` | 5494.2 t/s @ **47.7W** (`0.92x` GPU) |
| `vision:pixtral-m5` (32x32 / 48x48) | 140W | 340.1 / 696.4 ms | **257.8 / 512.8 ms** (`0.50`) | **1.32x / 1.36x** | `-28.3% / -23.4%` | **303.1 / 637.7 ms** @ **71.2 / 85.2W** (beats GPU) |
| `vision:pixtral-m5` (32x32 / 48x48) | 70W | 352.3 / 746.1 ms | **271.6 / 572.6 ms** (`0.50–0.60`) | **1.30x / 1.30x** | `-34.5% / -26.7%` | **320.7 / 689.6 ms** @ **48.5 / 58.1W** (beats GPU) |
| `vision:muse-vit` (32x32 / 48x48) | 140W | 298.8 / 619.1 ms | **267.0 / 555.6 ms** (`0.45 / 0.50`) | **1.12x / 1.11x** | `+8.2% / -6.8%` | 324.3 / 668.3 ms @ **83.1 / 95.4W** |
| `vision:muse-vit` (32x32 / 48x48) | 70W | 349.1 / 731.1 ms | **313.2 / 640.0 ms** (`0.50`) | **1.11x / 1.14x** | `-13.0% / -16.8%` | 353.4 / 747.0 ms @ **54.1 / 59.6W** |
| `vision:qwen3vl` (32x32 / 48x48) | 140W | 70.7 / 184.6 ms | **69.0 / 173.5 ms** (`0.45 / 0.40`) | **1.02x / 1.06x** | `-0.2% / +14.1%` | 101.9 / 220.8 ms @ **60.1 / 74.2W** |
| `vision:qwen3vl` (32x32 / 48x48) | 70W | 82.3 / 223.2 ms | **83.7 / 201.6 ms** (`0.45`) | `0.98x` / **1.11x** | `+3.7% / -7.2%` | 106.2 / 238.0 ms @ **39.6 / 49.5W** |

*Note on `osmos1.7b-Q8_0` at 140W (`0.96x`): GPU-only draws only 76.5W (far below the 140W PPT cap) and runs fused `mm_tokens_swiglu_x16` (zero intermediate F32 `ga`/`up` DRAM writes); splitting `gate+up` across GPU+NPU must materialize F32 `ga`/`up` (`252 MB/layer`) and run `ops_swiglu_x16`. Under the 70W cap where GPU clocks throttle, XDNA 2 overcomes that DRAM cost and wins `+14%` on `Q8_0` and `+5%` on `Q4_0`. On `Muse-Glimmer-1.5`, **70W + NPU (`646.9 t/s` @ 67W) achieves 94.2% of 140W GPU-only (`687.0 t/s` @ 130W) at half the power**, and `140W + NPU` hits **`868.0 t/s` (`1.26x`) at `-23.7%` energy/token**.
