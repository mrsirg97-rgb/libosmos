/* Shape-agnostic, format-agnostic AMD XDNA 2 dense GEMM engine (2D-ATB v3 bfp16ebs8 -> bf16-acc contiguous drain).
   Single compiled xclbin (atb-bfp16/final.xclbin) + standalone C++ TXN generator (no Python/MLIR runtime deps).
   Supports arbitrary dynamic (M, K, N, ys) across all quant::Type formats via GPU-staged bfp16ebs8 packing and
   block-linear bf16->f32 unpacking through scope-owned OsmosLedger-tracked scratch buffers (SCOPE.md).
   Built with NPU=1; else every call fails closed. */
#ifndef OSMOS_NPU_NPU_DENSE_H
#define OSMOS_NPU_NPU_DENSE_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/mem/ledger.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NPU_DENSE_M_WAVE 512u   /* 4 core rows x 128 output rows per wave */
#define NPU_DENSE_N_WAVE 1024u  /* 8 core cols x 128 output cols per wave */
#define NPU_DENSE_K_STEP 64u    /* K reduction tile per step (multiple of 64 required) */
#define NPU_DENSE_MAX_STRIDE 1048575u /* Retained API ceiling for strided output validation */
#define NPU_DENSE_ABI 0x41544233u     /* "ATB3": hashed into state identity so GPU/NPU slots never mix */

/* Default NPU share for generic dense projections (derived from Strix Halo 140W v3 sweeps:
   0.50 peaks Muse-Glimmer 1.26x, NemoChonk-Nano 1.09x, Pixtral 1.36x) */
#define NPU_DENSE_DEFAULT_SHARE 0.50f

typedef struct NpuDense NpuDense;

typedef struct NpuDenseStats
{
  uint64_t calls;      /* single + pair calls dispatched to NPU */
  uint64_t dispatches; /* individual XRT matrix launches */
  uint64_t flops;      /* total 2*M*K*N_npu FLOPs computed on NPU */
  double wait_us;      /* host wait time across NPU dispatches */
} NpuDenseStats;

/* Pure static validation of a dense NPU share in (0, 1]. */
static inline bool npu_dense_share_ok(float share)
{
  return isfinite(share) && share > 0.0f && share <= 1.0f;
}

/* Deterministic static column partition: pure function of (rows, share) alone — independent of token count,
   prompt split boundaries, and concurrent batch size. Always a multiple of NPU_DENSE_N_WAVE in [0, rows],
   floored so actual NPU fraction nc / rows never exceeds the requested share (with 1e-3 col float32 tolerance
   so exact decimal fractions like 7680 * 0.40f == 3072 keep their exact wave). */
static inline uint32_t npu_dense_cols(uint32_t rows, float share)
{
  if (rows < NPU_DENSE_N_WAVE || !npu_dense_share_ok(share))
    return 0;
  const uint32_t max_waves = rows / NPU_DENSE_N_WAVE;
  const double target = (double)rows * (double)share + 1e-3;
  uint32_t waves = (uint32_t)(target / (double)NPU_DENSE_N_WAVE);
  if (waves > max_waves)
    waves = max_waves;
  return waves * NPU_DENSE_N_WAVE;
}

/* The widths QUANT_BF16R comes in (quant_bf16r_cols_ok: multiples of 1024 in [2048, 16384], excluding 9216). */
static inline bool npu_dense_bf16r_cols_ok(uint32_t cols)
{
  return cols >= 2048u && cols <= 16384u && cols % 1024u == 0u && cols % 1152u != 0u;
}

/* Deterministic hash tag mixing ABI and exact share bits into a family's state identity. */
static inline uint64_t npu_dense_identity_tag(float share)
{
  uint32_t bits = 0;
  if (npu_dense_share_ok(share))
    __builtin_memcpy(&bits, &share, sizeof bits);
  return ((uint64_t)NPU_DENSE_ABI << 32) | (uint64_t)bits;
}

bool npu_dense_built(void);
/* True when dir contains atb-bfp16/final.xclbin (or final.xclbin directly). */
bool npu_dense_has_kernel(const char *dir);

/* Scope-owned constructor (SCOPE.md):
   - ledger: borrowed GPU allocation tracker (NULL counts nothing)
   - dir: directory containing atb-bfp16/final.xclbin (or directly final.xclbin)
   - max_tokens: max rows per step (a_buf sized to round_up(max_tokens, 512) * max_k * 9/8)
   - max_k: max K across eligible layers (must be > 0 and multiple of NPU_DENSE_K_STEP)
   - max_w_elems: max (N_npu * K) across eligible layers (double-buffered w_buf[2] sized to max_w_elems * 9/8 each)
   - max_n_npu: max N_npu across eligible layers (double-buffered bf16 c_buf[2] sized to round_up(max_tokens, 512) *
     max_n_npu * sizeof(uint16_t) each)
   - share: static column share in (0, 1]
   Fails closed with loud context on any invalid arg, missing xclbin, or OOM (zero leaked bytes). */
NpuDense *npu_dense_create(struct OsmosLedger *ledger, const char *dir, uint32_t max_tokens, uint32_t max_k,
                           uint64_t max_w_elems, uint32_t max_n_npu, float share, char err[OSMOS_ERR]);
void npu_dense_destroy(NpuDense *d);

float npu_dense_share(const NpuDense *d);
uint64_t npu_dense_bytes(const NpuDense *d);
NpuDenseStats npu_dense_stats(const NpuDense *d);
const char *npu_dense_err(const NpuDense *d);

/* Register a GPU output buffer (whole hipMalloc) as an allowed destination for npu_dense_mat / npu_dense_pair. */
bool npu_dense_register(NpuDense *d, void *dev, uint64_t bytes, char err[OSMOS_ERR]);

/* True when (type, rows, cols, ys) can offload a non-zero static column slice to d. */
bool npu_dense_takes(const NpuDense *d, uint32_t type, uint32_t rows, uint32_t cols, uint32_t ys);

/* Run single dense projection: computes columns [0, N_npu) on NPU concurrently with optional GPU callback/stream
   caller work for [N_npu, rows).
   - x16 != NULL: packs A from tiled _Float16 x16 (mm::x16_at); else packs from row-major float x (stride xs).
   - y_cap_rows: writable row headroom in y (validated >= n; unpack kernel writes only rows [0, n) x cols [0, N_npu)).
   - gpu_fn / gpu_ctx: optional GPU launch invoked on `stream` AFTER packing is queued and BEFORE waiting on NPU,
     so GPU [N_npu, rows) runs concurrently with NPU [0, N_npu). NULL when NPU owns all rows or caller launched GPU. */
typedef bool (*NpuDenseGpuFn)(void *ctx);

bool npu_dense_mat(NpuDense *d, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x,
                   uint32_t xs, const void *x16, uint32_t n, float *y, uint32_t ys, uint32_t y_cap_rows,
                   void *stream, NpuDenseGpuFn gpu_fn, void *gpu_ctx, char err[OSMOS_ERR]);

/* Run paired dense projections sharing input A (e.g. gate + up, or q + gate): packs A once, pipelines w0 and w1
   across double-buffered w_buf[0..1], runs gpu_fn concurrently on stream, and queues both NPU launches back-to-back. */
bool npu_dense_pair(NpuDense *d, uint32_t type0, const void *w0, uint32_t r0, float *y0, uint32_t ys0, uint32_t cap0,
                    uint32_t type1, const void *w1, uint32_t r1, float *y1, uint32_t ys1, uint32_t cap1, uint32_t cols,
                    const float *x, uint32_t xs, const void *x16, uint32_t n, void *stream, NpuDenseGpuFn gpu_fn,
                    void *gpu_ctx, char err[OSMOS_ERR]);

#ifdef __cplusplus
}
#endif

#endif
