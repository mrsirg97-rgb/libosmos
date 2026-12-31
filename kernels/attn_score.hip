// DS4 F32/FP4 indexer scoring kernels (ops_index_score, ops_index_score_fp4*, ops_index_score_rows*)
#include <cmath>
#include <cstdint>

#include <hip/hip_runtime.h>
#include "port.h"

#include "attn_common.h"
#include "kvload.h"
#include "launch.h"
#include "paged.h"

extern "C" {
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/ops.h"
}

namespace {

using attn_ops::dispatch_run_batch;
using attn_ops::IndexBatch;
using attn_ops::IndexItem;
using attn_ops::kIxHeads;
using attn_ops::kWave;
using attn_ops::visible;
using launches::ok;
using launches::st;
using paged::ctz_u32;
using paged::is_pow2;
using paged::phys_row;

// token t's score[c] = sum over heads h of relu(q_h . k_c) * w_h, for its visible rows c - a product over a run's
// tokens and its rows (the run's tokens share their keys): a block kIxTok tokens x kIxHeads head slots by kIxRows
// rows, a thread kIxR of the slots by kIxC rows, d staged kIxStep at a time, the next stage's loads issued before this
// one's sums. each (token, head, row)'s dot s += q d * k d over d ascending (a multiply, then an add), relu * w, then
// the heads summed in the order a 32-lane xor tree sums them (lane i + lane i ^ off, off 16 .. 1: lane 0's) - the
// bits of a wave a row, a lane a head
constexpr int kIxTok = 2, kIxTokFp4 = 4, kIxRows = 64, kIxR = 8, kIxC = 4, kIxStep = 16;
typedef float f4 __attribute__((ext_vector_type(4)));

// GATHER (the candidate layers past 16K: ops_index_score_rows): a tile's rows a token's kept blocks' (list:
// block ids, n_list of them), not its first max_n - a token a tile (TOK 1), each (token, head, row) the same order of
// sums as the plain tile's, so a kept row's score the same bits; the rest unwritten (ops_topk masks them unread)
// FMA (ops_index_score_fp4 / rows): the sums' a + q x k one fused step - q and the keys FP4 values (E2M1 times a
// power of two: 2 bits of mantissa each), so q x k is exact and fma(q, k, a) rounds as round(q x k) + a does: the
// same bits in half the instructions. exact but where a product leaves the normal range: each (slot, row)'s
// smallest nonzero |q| x |k| under 2^-126 (a product under- or subnormal-rounded) or its largest at 2^127 (an fma's
// finite past a product's inf), its sum taken again the multiply-then-add way (counted into fallbacks)
template <int TOK, bool GATHER, bool FMA = false>
__device__ __attribute__((always_inline)) inline void index_score_body(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, uint32_t kfmt, const float* __restrict__ w,
    const int32_t* __restrict__ pos, uint32_t ratio, uint32_t heads, uint32_t hd, uint32_t n_tok,
    float* __restrict__ score, uint32_t stride, const uint32_t* __restrict__ list, const uint32_t* __restrict__ n_list,
    uint32_t list_stride, uint32_t block, uint32_t* __restrict__ fallbacks,
    const int32_t* __restrict__ block_table = nullptr, uint32_t page_shift = 0) {
  constexpr int kIxM = kIxHeads * TOK, kIxThreads = (kIxM / kIxR) * (kIxRows / kIxC);
  constexpr int TX = kIxRows / kIxC, G = kIxC / 4, KS = kIxStep;
  constexpr int QL = kIxM * KS / 4 / kIxThreads, KL = kIxRows * KS / 4 / kIxThreads;  // a thread's float4s
  static_assert(QL >= 1 && KL >= 1 && kIxR % 4 == 0 && kIxHeads == kWave, "whole float4s; a lane a head");
  static_assert(!GATHER || TOK == 1, "a gathered tile one token's rows");
  constexpr int kStage = KS * (kIxM + 4) + KS * (kIxRows + 4), kSums = kIxM * (kIxRows + 1);
  __shared__ __attribute__((aligned(16))) float lds[kStage > kSums ? kStage : kSums];
  float(*qs)[kIxM + 4] = (float(*)[kIxM + 4]) lds;
  float(*ks)[kIxRows + 4] = (float(*)[kIxRows + 4]) (lds + KS * (kIxM + 4));
  const uint32_t t0 = blockIdx.y * TOK, c0 = blockIdx.x * kIxRows;
  uint32_t n_hi = 0;  // the most rows a token of the tile sees
  for (uint32_t t = t0; t < t0 + TOK && t < n_tok; t++) n_hi = max(n_hi, visible(pos, t, ratio));
  // a tile's row i: c0 + i, or (GATHER) the row of its token's kept list's entry; UINT32_MAX past them
  const uint32_t* lt = GATHER ? list + (uint64_t) t0 * list_stride : nullptr;
  const uint32_t nl = GATHER && t0 < n_tok ? n_list[t0] : 0;
  const auto row_of = [&](uint32_t i) -> uint32_t {
    if constexpr (GATHER) {
      const uint32_t e = (c0 + i) / block;
      const uint32_t r = e < nl ? lt[e] * block + (c0 + i) % block : UINT32_MAX;
      return r < n_hi ? r : UINT32_MAX;
    } else {
      return c0 + i < n_hi ? c0 + i : UINT32_MAX;
    }
  };
  if (GATHER ? c0 >= nl * block : c0 >= n_hi) return;  // the whole block
  const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
  const float* qp[QL];
  const uint8_t* kp[KL];  // a key row (kvfmt.h's, kfmt), read as kvload.h reads it
  int qi[QL], qd[QL], ki[KL], kd[KL];  // a load's slot (or row) and d in the stage
  OSMOS_CUDA_UNROLL
  for (int j = 0; j < QL; j++) {
    const int i = threadIdx.x + j * kIxThreads;
    qi[j] = i / (KS / 4), qd[j] = i % (KS / 4) * 4;
    const uint32_t t = t0 + qi[j] / kIxHeads, h = qi[j] % kIxHeads;
    qp[j] = t < n_tok && h < heads ? q + ((uint64_t) t * heads + h) * hd + qd[j] : nullptr;
  }
  OSMOS_CUDA_UNROLL
  for (int j = 0; j < KL; j++) {
    const int i = threadIdx.x + j * kIxThreads;
    ki[j] = i / (KS / 4), kd[j] = i % (KS / 4) * 4;
    const uint32_t r = row_of((uint32_t) ki[j]);
    kp[j] = r != UINT32_MAX ? keys + phys_row(r, block_table, page_shift) * kv_row_bytes((KvFmt) kfmt, hd) : nullptr;
  }
  f4 qn[QL];
  kv::Raw kn[KL];  // the keys' bytes in flight, decoded when staged
  OSMOS_CUDA_UNROLL
  for (int j = 0; j < QL; j++) qn[j] = qp[j] ? *(const f4*) qp[j] : f4{};
  OSMOS_CUDA_UNROLL
  for (int j = 0; j < KL; j++) kn[j] = kp[j] ? kv::fetch4(kfmt, kp[j], hd, kd[j]) : kv::Raw{};
  f4 acc[kIxR][G] = {};
  // (FMA) the guard's bounds: each slot's and row's smallest nonzero |value| and largest, as uint bits (positive
  // floats order as their bits)
  __shared__ uint32_t q_lo[FMA ? kIxM : 1], q_hi[FMA ? kIxM : 1], k_lo[FMA ? kIxRows : 1], k_hi[FMA ? kIxRows : 1];
  float qlo[QL], qhi[QL], klo[KL], khi[KL];
  if constexpr (FMA) {
    for (uint32_t i = threadIdx.x; i < (uint32_t) kIxM; i += kIxThreads) q_lo[i] = 0x7F800000u, q_hi[i] = 0;
    for (uint32_t i = threadIdx.x; i < (uint32_t) kIxRows; i += kIxThreads) k_lo[i] = 0x7F800000u, k_hi[i] = 0;
    OSMOS_CUDA_UNROLL
    for (int j = 0; j < QL; j++) qlo[j] = INFINITY, qhi[j] = 0.0f;
    OSMOS_CUDA_UNROLL
    for (int j = 0; j < KL; j++) klo[j] = INFINITY, khi[j] = 0.0f;
  }
  const auto bound = [](float& lo, float& hi, float v) {
    const float a = fabsf(v);
    lo = a > 0.0f ? fminf(lo, a) : lo, hi = fmaxf(hi, a);  // (a NaN: fmaxf keeps hi; its sum NaN either way)
  };
  for (uint32_t d0 = 0; d0 < hd; d0 += KS) {
    __syncthreads();
    OSMOS_CUDA_UNROLL
    for (int j = 0; j < QL; j++)
      OSMOS_CUDA_UNROLL
      for (int e = 0; e < 4; e++) {
        qs[qd[j] + e][qi[j]] = qn[j][e];
        if constexpr (FMA) bound(qlo[j], qhi[j], qn[j][e]);
      }
    OSMOS_CUDA_UNROLL
    for (int j = 0; j < KL; j++) {
      const f4 kj = kp[j] ? kv::decode4(kfmt, kn[j]) : f4{};
      OSMOS_CUDA_UNROLL
      for (int e = 0; e < 4; e++) {
        ks[kd[j] + e][ki[j]] = kj[e];
        if constexpr (FMA) bound(klo[j], khi[j], kj[e]);
      }
    }
    __syncthreads();
    if (d0 + KS < hd) {
      OSMOS_CUDA_UNROLL
      for (int j = 0; j < QL; j++) qn[j] = qp[j] ? *(const f4*) (qp[j] + d0 + KS) : f4{};
      OSMOS_CUDA_UNROLL
      for (int j = 0; j < KL; j++) kn[j] = kp[j] ? kv::fetch4(kfmt, kp[j], hd, kd[j] + d0 + KS) : kv::Raw{};
    }
#pragma unroll
    for (int d = 0; d < KS; d++) {
      f4 a[kIxR / 4], b[G];
      OSMOS_CUDA_UNROLL
      for (int i = 0; i < kIxR / 4; i++) a[i] = *(const f4*) &qs[d][ty * 4 + i * (kIxM / (kIxR / 4))];
      OSMOS_CUDA_UNROLL
      for (int g = 0; g < G; g++) b[g] = *(const f4*) &ks[d][tx * 4 + g * (kIxRows / G)];
      OSMOS_CUDA_UNROLL
      for (int i = 0; i < kIxR; i++) {
        const float av = a[i / 4][i % 4];
        if constexpr (FMA) {
          OSMOS_CUDA_UNROLL
          for (int g = 0; g < G; g++)
            OSMOS_CUDA_UNROLL
            for (int e = 0; e < 4; e++) acc[i][g][e] = __fmaf_rn(av, b[g][e], acc[i][g][e]);
        } else {
          OSMOS_CUDA_UNROLL
          for (int g = 0; g < G; g++) acc[i][g] = acc[i][g] + f4{av, av, av, av} * b[g];
        }
      }
    }
  }
  if constexpr (FMA) {
    OSMOS_CUDA_UNROLL
    for (int j = 0; j < QL; j++)
      atomicMin(&q_lo[qi[j]], __float_as_uint(qlo[j])), atomicMax(&q_hi[qi[j]], __float_as_uint(qhi[j]));
    OSMOS_CUDA_UNROLL
    for (int j = 0; j < KL; j++)
      atomicMin(&k_lo[ki[j]], __float_as_uint(klo[j])), atomicMax(&k_hi[ki[j]], __float_as_uint(khi[j]));
  }
  __syncthreads();
  float(*vs)[kIxRows + 1] = (float(*)[kIxRows + 1]) lds;  // [slot][row]: relu(s) * w, in the staging's room
  // (unrolled whole: acc's every index a constant, so it stays in registers - clang 20's CUDA, left a loop, puts acc
  // on the stack and reads it by a generic load of the stack's own address, a fault)
#pragma unroll
  for (int i = 0; i < kIxR; i++) {
    const int m = ty * 4 + (i / 4) * (kIxM / (kIxR / 4)) + i % 4;
    const uint32_t t = t0 + m / kIxHeads, h = m % kIxHeads;
    const bool real = t < n_tok && h < heads;  // an empty slot: 0, as a lane past the heads
    const float wv = real ? w[(uint64_t) t * heads + h] : 0.0f;
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int c = tx * 4 + g * (kIxRows / G) + e;
        float sdot = acc[i][g][e];
        if constexpr (FMA) {
          const float lo = __uint_as_float(q_lo[m]) * __uint_as_float(k_lo[c]);
          const float hi = __uint_as_float(q_hi[m]) * __uint_as_float(k_hi[c]);
          const uint32_t r = row_of((uint32_t) c);
          if (real && r != UINT32_MAX && (lo < 0x1p-126f || hi >= 0x1p127f)) {  // the multiply-then-add sum
            const float* qr = q + ((uint64_t) t * heads + h) * hd;
            const uint8_t* kr = keys + phys_row(r, block_table, page_shift) * kv_row_bytes((KvFmt) kfmt, hd);
            float sum = 0.0f;
            for (uint32_t d = 0; d < hd; d += 4) {
              const f4 kv4 = kv::load4(kfmt, kr, hd, d);
              for (int x = 0; x < 4; x++) sum = __fadd_rn(sum, __fmul_rn(qr[d + x], kv4[x]));
            }
            sdot = sum;
            if (fallbacks) atomicAdd(fallbacks, 1u);
          }
        }
        vs[m][c] = real ? (sdot < 0.0f ? 0.0f : sdot) * wv : 0.0f;
      }
  }
  __syncthreads();
  for (int o = threadIdx.x; o < TOK * kIxRows; o += kIxThreads) {
    const int tt = o / kIxRows, c = o % kIxRows;
    const uint32_t t = t0 + tt, r = GATHER ? row_of((uint32_t) c) : c0 + c;
    if (t >= n_tok || r == UINT32_MAX || r >= visible(pos, t, ratio) || r >= stride) continue;
#if defined(__CUDACC__)
    static_assert(kIxHeads == 32, "unrolled reduction tree assumes kIxHeads == 32");
    float x16[16];
#pragma unroll
    for (int h = 0; h < 16; h++) x16[h] = vs[tt * kIxHeads + h][c] + vs[tt * kIxHeads + h + 16][c];
    float x8[8];
#pragma unroll
    for (int h = 0; h < 8; h++) x8[h] = x16[h] + x16[h + 8];
    float x4[4];
#pragma unroll
    for (int h = 0; h < 4; h++) x4[h] = x8[h] + x8[h + 4];
    const float x2_0 = x4[0] + x4[2], x2_1 = x4[1] + x4[3];
    score[(uint64_t) t * stride + r] = x2_0 + x2_1;
#else
    float x[kIxHeads];
    for (int h = 0; h < kIxHeads; h++) x[h] = vs[tt * kIxHeads + h][c];
    for (int off = kIxHeads / 2; off > 0; off >>= 1)
      for (int h = 0; h < off; h++) x[h] = x[h] + x[h + off];
    score[(uint64_t) t * stride + r] = x[0];
#endif
  }
}

template <int TOK, bool GATHER, bool FMA = false>
__global__ __launch_bounds__((kIxHeads * TOK / kIxR) * (kIxRows / kIxC)) void index_score_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, uint32_t kfmt, const float* __restrict__ w,
    const int32_t* __restrict__ pos, uint32_t ratio, uint32_t heads, uint32_t hd, uint32_t n_tok,
    float* __restrict__ score, uint32_t stride, const uint32_t* __restrict__ list, const uint32_t* __restrict__ n_list,
    uint32_t list_stride, uint32_t block, uint32_t* __restrict__ fallbacks = nullptr,
    const int32_t* __restrict__ block_table = nullptr, uint32_t page_shift = 0) {
  index_score_body<TOK, GATHER, FMA>(q, keys, kfmt, w, pos, ratio, heads, hd, n_tok, score, stride, list, n_list,
                                     list_stride, block, fallbacks, block_table, page_shift);
}

template <uint32_t N>
__global__ __launch_bounds__((kIxHeads * 1 / kIxR) * (kIxRows / kIxC)) void index_score_rows_runs_kernel(
    IndexBatch<N> b, uint32_t ratio, uint32_t list_stride, uint32_t block, uint32_t heads, uint32_t hd,
    uint32_t stride) {
  const IndexItem& item = b.r[blockIdx.z];
  const OpsIndexRun& run = item.r;
  if (blockIdx.y >= run.n_tok) return;
  index_score_body<1, true, true>(run.q, (const uint8_t*) run.keys, KV_FP4_POW2, run.w, run.pos, ratio, heads, hd,
                                  run.n_tok, run.score, stride, run.list, run.n_list, list_stride, block, nullptr,
                                  run.block_table, item.page_shift);
}

}  // namespace

extern "C" bool ops_index_score(const float* q, const void* keys, uint32_t keys_fmt, const float* w, const int32_t* pos,
                                uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok,
                                float* score, uint32_t stride, void* stream) {
  if (!q || !keys || !w || !pos || !score || !ratio || !max_n || max_n > stride || !heads || heads > (uint32_t) kWave ||
      !head_dim || !n_tok || ((uint64_t) n_tok + kIxTok - 1u) / kIxTok > launches::kMaxGridY)
    return false;
  if (head_dim % kIxStep || keys_fmt > KV_FP4_POW2 || head_dim % kv_block((KvFmt) keys_fmt)) return false;
  constexpr int threads = (kIxHeads * kIxTok / kIxR) * (kIxRows / kIxC);
  const uint32_t gx = (uint32_t) (((uint64_t) max_n + kIxRows - 1u) / kIxRows);
  const uint32_t gy = (uint32_t) (((uint64_t) n_tok + kIxTok - 1u) / kIxTok);
  index_score_kernel<kIxTok, false, false><<<dim3(gx, gy), threads, 0, st(stream)>>>(
      q, (const uint8_t*) keys, keys_fmt, w, pos, ratio, heads, head_dim, n_tok, score, stride, nullptr, nullptr, 0, 1);
  return ok();
}

extern "C" bool ops_index_score_fp4_paged(const float* q, const void* keys, const float* w, const int32_t* pos,
                                          uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim,
                                          uint32_t n_tok, float* score, uint32_t stride, uint32_t* fallbacks,
                                          const int32_t* block_table, uint32_t page_rows, void* stream) {
  if (!q || !keys || !w || !pos || !score || !ratio || !max_n || max_n > stride || !heads || heads > (uint32_t) kWave ||
      !head_dim || !n_tok || ((uint64_t) n_tok + kIxTokFp4 - 1u) / kIxTokFp4 > launches::kMaxGridY)
    return false;
  if (head_dim % kIxStep || head_dim % kv_block(KV_FP4_POW2)) return false;
  if (block_table && !is_pow2(page_rows)) return false;
  const uint32_t shift = block_table ? ctz_u32(page_rows) : 0u;
  constexpr int threads = (kIxHeads * kIxTokFp4 / kIxR) * (kIxRows / kIxC);
  const uint32_t gx = (uint32_t) (((uint64_t) max_n + kIxRows - 1u) / kIxRows);
  const uint32_t gy = (uint32_t) (((uint64_t) n_tok + kIxTokFp4 - 1u) / kIxTokFp4);
  index_score_kernel<kIxTokFp4, false, true><<<dim3(gx, gy), threads, 0, st(stream)>>>(
          q, (const uint8_t*) keys, KV_FP4_POW2, w, pos, ratio, heads, head_dim, n_tok, score, stride, nullptr, nullptr,
          0, 1, fallbacks, block_table, shift);
  return ok();
}

extern "C" bool ops_index_score_fp4(const float* q, const void* keys, const float* w, const int32_t* pos,
                                    uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok,
                                    float* score, uint32_t stride, uint32_t* fallbacks, void* stream) {
  return ops_index_score_fp4_paged(q, keys, w, pos, ratio, max_n, heads, head_dim, n_tok, score, stride, fallbacks,
                                   nullptr, 0, stream);
}

extern "C" bool ops_index_score_rows_paged(const float* q, const void* keys, uint32_t keys_fmt, const float* w,
                                           const int32_t* pos, uint32_t ratio, const uint32_t* list,
                                           const uint32_t* n_list, uint32_t list_stride, uint32_t block, uint32_t heads,
                                           uint32_t head_dim, uint32_t n_tok, float* score, uint32_t stride,
                                           const int32_t* block_table, uint32_t page_rows, void* stream) {
  if (!q || !keys || !w || !pos || !score || !stride || !ratio || !list || !n_list || !list_stride || !block ||
      kIxRows % block || !heads || heads > (uint32_t) kWave || !head_dim || !n_tok || n_tok > launches::kMaxGridY ||
      (block_table && !is_pow2(page_rows)))
    return false;
  if (keys_fmt != KV_FP4_POW2 || head_dim % kIxStep || head_dim % kv_block(KV_FP4_POW2)) return false;
  if (head_dim == 128)
    return attn_ops::index_score_rows_dot4_paged(q, keys, w, pos, ratio, list, n_list, list_stride, block, heads, n_tok,
                                                 score, stride, block_table, page_rows, stream);
  const uint32_t shift = block_table ? ctz_u32(page_rows) : 0u;
  constexpr int threads = (kIxHeads * 1 / kIxR) * (kIxRows / kIxC);
  const uint32_t tiles = (uint32_t) (((uint64_t) list_stride * block + kIxRows - 1) / kIxRows);
  index_score_kernel<1, true, true><<<dim3(tiles, n_tok), threads, 0, st(stream)>>>(
      q, (const uint8_t*) keys, KV_FP4_POW2, w, pos, ratio, heads, head_dim, n_tok, score, stride, list, n_list,
      list_stride, block, nullptr, block_table, shift);
  return ok();
}

extern "C" bool ops_index_score_rows(const float* q, const void* keys, uint32_t keys_fmt, const float* w,
                                     const int32_t* pos, uint32_t ratio, const uint32_t* list, const uint32_t* n_list,
                                     uint32_t list_stride, uint32_t block, uint32_t heads, uint32_t head_dim,
                                     uint32_t n_tok, float* score, uint32_t stride, void* stream) {
  return ops_index_score_rows_paged(q, keys, keys_fmt, w, pos, ratio, list, n_list, list_stride, block, heads, head_dim,
                                    n_tok, score, stride, nullptr, 0, stream);
}

extern "C" bool ops_index_score_rows_runs(const OpsIndexRun* runs, uint32_t n_runs, uint32_t keys_fmt, uint32_t ratio,
                                          uint32_t list_stride, uint32_t block, uint32_t heads, uint32_t head_dim,
                                          uint32_t stride, void* stream) {
  if (!runs || !n_runs || !ratio || !list_stride || !block || kIxRows % block || !heads || heads > (uint32_t) kWave ||
      !head_dim || !stride || head_dim % kIxStep || keys_fmt != KV_FP4_POW2 || head_dim % kv_block(KV_FP4_POW2))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].q || !runs[i].keys || !runs[i].w || !runs[i].pos || !runs[i].list || !runs[i].n_list ||
        !runs[i].score || !runs[i].n_tok || runs[i].n_tok > launches::kMaxGridY ||
        (runs[i].block_table && !is_pow2(runs[i].page_rows)))
      return false;
  if (n_runs == 1)
    return ops_index_score_rows_paged(runs[0].q, runs[0].keys, keys_fmt, runs[0].w, runs[0].pos, ratio, runs[0].list,
                                      runs[0].n_list, list_stride, block, heads, head_dim, runs[0].n_tok, runs[0].score,
                                      stride, runs[0].block_table, runs[0].page_rows, stream);
  if (head_dim == 128)
    return attn_ops::index_score_rows_dot4_runs(runs, n_runs, ratio, list_stride, block, heads, stride, stream);
  constexpr int threads = (kIxHeads * 1 / kIxR) * (kIxRows / kIxC);
  const uint32_t tiles = (uint32_t) (((uint64_t) list_stride * block + kIxRows - 1) / kIxRows);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += OPS_RUNS_MAX) {
    const uint32_t c = n_runs - a < OPS_RUNS_MAX ? n_runs - a : OPS_RUNS_MAX;
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < c; i++)
      if (runs[a + i].n_tok > max_tok) max_tok = runs[a + i].n_tok;
    const bool r = dispatch_run_batch(c, [&](auto NTag) {
      constexpr uint32_t N = decltype(NTag)::value;
      IndexBatch<N> b{};
      for (uint32_t i = 0; i < c; i++)
        b.r[i] = {runs[a + i], runs[a + i].block_table ? ctz_u32(runs[a + i].page_rows) : 0u};
      index_score_rows_runs_kernel<N>
          <<<dim3(tiles, max_tok, c), threads, 0, ss>>>(b, ratio, list_stride, block, heads, head_dim, stride);
      return ok();
    });
    if (!r) return false;
  }
  return true;
}
