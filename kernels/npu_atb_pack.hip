// GPU packing and unpack kernels for the universal 2D-ATB v3 XDNA 2 dense GEMM engine (osmos/gpu/npu_atb_pack.h).
// Packs row-major F32 or tiled x16 _Float16 activations and ANY quant::Type weight matrix into 2D-ATB v3
// bfp16ebs8 tile layouts (M_WAVE=512, N_WAVE=1024, K_STEP=64), and unpacks contiguous block-linear bf16 C
// tiles into row-major strided F32 outputs, matching spikes/npu/atb/atb_bfp16.{cc,py} bit-for-bit.
#include <cstdint>

#include "fq4_layout.h"
#include "launch.h"
#include "port.h"
#include "quant.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/npu_atb_pack.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/qtype.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

constexpr uint32_t kMWave = 512u;
constexpr uint32_t kNWave = 1024u;
constexpr uint32_t kKStep = 64u;

// Quantize 8 F32 values to AIE2P bfp16ebs8: shared 8-bit exponent + 8 signed int8 mantissas (conv_even).
__device__ inline void pack_bfp16ebs8(const float (&v)[8], uint8_t* o) {
  uint32_t e = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t ej = (__float_as_uint(v[j]) >> 23) & 0xFFu;
    e = ej > e ? ej : e;
  }
  int32_t q[8];
  for (int pass = 0; pass < 2; pass++) {
    bool carry = false;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      q[j] = (int32_t)rintf(ldexpf(v[j], 133 - (int)e));
      carry |= q[j] > 127;
    }
    if (!carry || e >= 255u) break;
    e++;
  }
  o[0] = (uint8_t)e;
#pragma unroll
  for (int j = 0; j < 8; j++)
    o[1 + j] = (uint8_t)(int8_t)(q[j] < -128 ? -128 : q[j] > 127 ? 127 : q[j]);
}

__device__ inline uint64_t a_blk_index(uint32_t m, uint32_t kb, uint32_t k_steps) {
  const uint32_t mw = m >> 9, mr = m & 511u;
  // ROWS-outer mapping: each of the 4 core rows owns 128 contiguous output rows
  // mr = ((((row * 4 + st) * 2 + br) * 2 + half) * 8 + r)
  const uint32_t row = mr >> 7;
  const uint32_t cr = mr & 127u;
  const uint32_t st_idx = cr >> 5;
  const uint32_t br = (cr >> 4) & 1u;
  const uint32_t half = (cr >> 3) & 1u;
  const uint32_t r = cr & 7u;
  const uint32_t ks = kb >> 3, cb = kb & 7u;
  return (((((((uint64_t)mw * 4u + row) * k_steps + ks) * 4u + st_idx) * 2u + br) * 8u + cb) * 2u + half) * 8u + r;
}

__device__ inline uint64_t b_blk_index(uint32_t row, uint32_t kb, uint32_t k_steps) {
  const uint32_t nw = row / kNWave, nr = row % kNWave;
  const uint32_t col = nr >> 7;
  const uint32_t cr = nr & 127u;
  const uint32_t blk = cr >> 4;
  const uint32_t half = (cr >> 3) & 1u;
  const uint32_t r = cr & 7u;
  const uint32_t ks = kb >> 3, cb = kb & 7u;
  return (((((((uint64_t)nw * 8u + col) * k_steps + ks) * 8u + blk) * 8u + cb) * 2u + half) * 8u + r);
}

__global__ void pack_a_f32_k(const float* __restrict__ x, uint32_t xs, uint32_t n, uint32_t K,
                             uint8_t* __restrict__ dst) {
  const uint32_t m_pad = ((n + kMWave - 1u) / kMWave) * kMWave;
  const uint32_t nb = K >> 3;
  const uint64_t id = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
  if (id >= (uint64_t)m_pad * nb) return;
  const uint32_t kb = (uint32_t)(id % nb);
  const uint32_t m = (uint32_t)(id / nb);
  float v[8];
  if (m < n) {
    const float* rowp = x + (uint64_t)m * xs + (uint64_t)kb * 8u;
    if (((uintptr_t)rowp & 15u) == 0u) {
      const float4* p = (const float4*)rowp;
      const float4 a = p[0], b = p[1];
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
      v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    } else {
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = rowp[j];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = 0.0f;
  }
  pack_bfp16ebs8(v, dst + a_blk_index(m, kb, K / kKStep) * 9u);
}

__global__ void pack_a_x16_k(const _Float16* __restrict__ x16, uint32_t n, uint32_t K, uint8_t* __restrict__ dst) {
  const uint32_t m_pad = ((n + kMWave - 1u) / kMWave) * kMWave;
  const uint32_t nb = K >> 3;
  const uint64_t id = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
  if (id >= (uint64_t)m_pad * nb) return;
  const uint32_t kb = (uint32_t)(id % nb);
  const uint32_t m = (uint32_t)(id / nb);
  float v[8];
  if (m < n) {
    const uint64_t off = mm::x16_at(m, kb * 8u, K);
    const _Float16* p = x16 + off;
    if (((uintptr_t)p & 15u) == 0u) {
      __attribute__((aligned(16))) _Float16 h[8];
      *(uint4*)h = *(const uint4*)p;
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = (float)h[j];
    } else {
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = (float)p[j];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = 0.0f;
  }
  pack_bfp16ebs8(v, dst + a_blk_index(m, kb, K / kKStep) * 9u);
}

template <quant::Type QT>
__global__ void pack_w_quant_k(const uint8_t* __restrict__ w, uint32_t N, uint32_t K, uint8_t* __restrict__ dst) {
  const uint32_t nb = K >> 3;
  const uint64_t id = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
  if (id >= (uint64_t)N * nb) return;
  const uint32_t kb = (uint32_t)(id % nb);
  const uint32_t row = (uint32_t)(id / nb);
  int chunk = 0;
  const uint8_t* bp = quant::at<QT>(w, row, K, kb, &chunk);
  float v[8];
  quant::decode<QT>(bp, chunk, v);
  pack_bfp16ebs8(v, dst + b_blk_index(row, kb, K / kKStep) * 9u);
}

template <bool PACKED>
__global__ void pack_w_fq4_k(const uint8_t* __restrict__ w, uint32_t N, uint32_t K, uint32_t base,
                             uint8_t* __restrict__ dst) {
  using L = fq4::Layout<PACKED>;
  const uint32_t nb_k = K >> 3;
  const uint64_t id = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
  if (id >= (uint64_t)N * nb_k) return;
  const uint32_t kb = (uint32_t)(id % nb_k);
  const uint32_t row = (uint32_t)(id / nb_k);
  const uint32_t r_tile = row >> 4, r = row & 15u;
  const uint32_t b = kb >> 5;
  const uint32_t k_in_b = (kb & 31u) << 3;
  const uint32_t g = k_in_b >> 5;
  const uint32_t sub = (k_in_b >> 4) & 1u;
  const uint32_t w_idx = (k_in_b >> 3) & 1u;
  const uint32_t nb = K / FQ4_GROUP;
  const uint8_t* tb = w + (uint64_t)r_tile * L::row_bytes(nb) + L::block(b);
  const uint32_t word = *(const uint32_t*)(tb + g * 256u + r * 16u + sub * 8u + w_idx * 4u);
  const fq4::Scale sc = fq4::finish1<PACKED>(fq4::load1<PACKED>(tb, b, r), base);
  float v[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t byte_i = (word >> (8 * i)) & 0xFFu;
    v[i] = fmaf(sc.d, (float)(byte_i & 0x0Fu), -sc.dm);
    v[4 + i] = fmaf(sc.d, (float)(byte_i >> 4), -sc.dm);
  }
  pack_bfp16ebs8(v, dst + b_blk_index(row, kb, K / kKStep) * 9u);
}

__global__ void pack_w_f16_k(const _Float16* __restrict__ w, uint32_t N, uint32_t K, uint8_t* __restrict__ dst) {
  const uint32_t nb = K >> 3;
  const uint64_t id = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
  if (id >= (uint64_t)N * nb) return;
  const uint32_t kb = (uint32_t)(id % nb);
  const uint32_t row = (uint32_t)(id / nb);
  const _Float16* p = w + (uint64_t)row * K + (uint64_t)kb * 8u;
  float v[8];
  if (((uintptr_t)p & 15u) == 0u) {
    __attribute__((aligned(16))) _Float16 h[8];
    *(uint4*)h = *(const uint4*)p;
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (float)h[j];
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (float)p[j];
  }
  pack_bfp16ebs8(v, dst + b_blk_index(row, kb, K / kKStep) * 9u);
}

__global__ void copy_tail_k(const float* __restrict__ src, float* __restrict__ dst, uint32_t rows, uint32_t cols,
                            uint32_t dst_stride) {
  const uint32_t cols4 = cols >> 2;
  const uint64_t id = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
  if (id >= (uint64_t)rows * cols4) return;
  const uint32_t c4 = (uint32_t)(id % cols4);
  const uint32_t r = (uint32_t)(id / cols4);
  const float4* sp = (const float4*)(src + (uint64_t)r * cols);
  float4* dp = (float4*)(dst + (uint64_t)r * dst_stride);
  if (((uintptr_t)(dst + (uint64_t)r * dst_stride) & 15u) == 0u) {
    dp[c4] = sp[c4];
  } else {
    const float4 v = sp[c4];
    float* d = dst + (uint64_t)r * dst_stride + (uint64_t)c4 * 4u;
    d[0] = v.x, d[1] = v.y, d[2] = v.z, d[3] = v.w;
  }
}

// Unpack contiguous v3 block-linear bf16 C buffer:
//   (nw, mw, col=8, row=4, st=4, br=2, blk=8, hm=2, hn=2, r=8, t=8 bf16)
// One 256-thread block unpacks one (16 rows x 128 cols) tile via 4 KiB LDS:
//   - Phase 1: 256 threads read 256 contiguous uint4s (4096 B, 100% coalesced, zero cache-line waste)
//   - Phase 2: 16 threads/row write 16 contiguous float4 pairs (512 B/row, 100% coalesced)
__global__ void unpack_c_bf16_k(const uint4* __restrict__ src_u4, float* __restrict__ dst, uint32_t rows, uint32_t cols,
                                uint32_t dst_stride) {
  __shared__ uint4 smem[16][17];
  const uint32_t m_waves = (rows + kMWave - 1u) / kMWave;
  const uint32_t c_tiles = cols >> 7;  // cols / 128
  const uint32_t tile_id = blockIdx.x;
  const uint32_t c_tile = tile_id % c_tiles;
  const uint32_t m_tile = tile_id / c_tiles;

  const uint32_t m_base = m_tile << 4;
  if (m_base >= rows) return;
  const uint32_t c_base = c_tile << 7;

  const uint32_t mw = m_tile >> 5;
  const uint32_t mt = m_tile & 31u;
  const uint32_t row = mt >> 3;
  const uint32_t st_idx = (mt >> 1) & 3u;
  const uint32_t br = mt & 1u;

  const uint32_t nw = c_tile >> 3;
  const uint32_t col = c_tile & 7u;

  const uint64_t g = (uint64_t)nw * m_waves + mw;
  const uint64_t tile_base = (((((g * 8u + col) * 4u + row) * 4u + st_idx) * 2u + br) << 8);

  const uint32_t tid = threadIdx.x;
  const uint32_t r = tid & 7u;
  const uint32_t hn = (tid >> 3) & 1u;
  const uint32_t hm = (tid >> 4) & 1u;
  const uint32_t blk = tid >> 5;
  smem[(hm << 3) | r][(blk << 1) | hn] = src_u4[tile_base + tid];
  __syncthreads();

  const uint32_t lm = tid >> 4;
  const uint32_t lg = tid & 15u;
  const uint32_t m = m_base + lm;
  if (m >= rows) return;

  const uint4 v = smem[lm][lg];
  float4 f0, f1;
  f0.x = __uint_as_float(v.x << 16);
  f0.y = __uint_as_float(v.x & 0xFFFF0000u);
  f0.z = __uint_as_float(v.y << 16);
  f0.w = __uint_as_float(v.y & 0xFFFF0000u);
  f1.x = __uint_as_float(v.z << 16);
  f1.y = __uint_as_float(v.z & 0xFFFF0000u);
  f1.z = __uint_as_float(v.w << 16);
  f1.w = __uint_as_float(v.w & 0xFFFF0000u);
  float* out = dst + (uint64_t)m * dst_stride + (uint64_t)(c_base + (lg << 3));
  if (((uintptr_t)out & 15u) == 0u) {
    float4* dp = (float4*)out;
    dp[0] = f0;
    dp[1] = f1;
  } else {
    out[0] = f0.x, out[1] = f0.y, out[2] = f0.z, out[3] = f0.w;
    out[4] = f1.x, out[5] = f1.y, out[6] = f1.z, out[7] = f1.w;
  }
}

template <quant::Type QT>
bool launch_pack_w(const void* w, uint32_t N, uint32_t K, uint8_t* dst, void* stream) {
  if ((K % (uint32_t)quant::Block<QT>::values) != 0u) return false;
  if constexpr (QT == quant::kBF16R) {
    const uint32_t cpr = K >> 3;
    if (!cpr || (cpr & (cpr - 1u)) != 0u) return false;
  }
  const uint64_t total = (uint64_t)N * (K >> 3);
  pack_w_quant_k<QT><<<grid(total), kThreads, 0, st(stream)>>>((const uint8_t*)w, N, K, dst);
  return ok();
}

}  // namespace

extern "C" bool npu_atb_type_ok(uint32_t type) {
  if (type == NPU_ATB_FQ4_WIDE) return true;
  if ((type & 0xFF00u) == NPU_ATB_FQ4_PACKED_BASE) {
    const uint32_t base = type & 0xFFu;
    return base >= 1u && base <= 254u;
  }
  switch (type) {
    case QTYPE_F32:
    case QTYPE_F16:
    case QTYPE_BF16:
    case MM_BF16_SPLIT:
    case QUANT_BF16R:
    case QTYPE_F8_E4M3:
    case QTYPE_Q8_0:
    case QTYPE_Q4_0:
    case QTYPE_Q4_1:
    case QTYPE_Q5_1:
    case QTYPE_Q2_0:
    case QTYPE_Q2_K:
    case QTYPE_Q3_K:
    case QTYPE_Q4_K:
    case QTYPE_Q5_K:
    case QUANT_Q5_KR:
    case QTYPE_Q6_K:
    case QTYPE_IQ2_XXS:
    case QTYPE_IQ2_XS:
    case QTYPE_IQ3_XXS:
    case QTYPE_IQ1_S:
    case QTYPE_IQ4_NL:
    case QTYPE_IQ3_S:
    case QTYPE_IQ2_S:
    case QTYPE_IQ4_XS:
    case QTYPE_IQ1_M:
    case QTYPE_MXFP4:
    case QTYPE_MXFP8:
    case QTYPE_FP8_128:
    case QTYPE_Q4_128:
    case QTYPE_NVFP4:
      return true;
    default:
      return false;
  }
}

extern "C" bool npu_atb_pack_a_f32(const float* x, uint32_t xs, uint32_t n, uint32_t K, uint8_t* dst, void* stream) {
  if (!x || !dst || !n || !K || (K % kKStep) != 0u || xs < K) return false;
  const uint32_t m_pad = ((n + kMWave - 1u) / kMWave) * kMWave;
  const uint64_t total = (uint64_t)m_pad * (K >> 3);
  pack_a_f32_k<<<grid(total), kThreads, 0, st(stream)>>>(x, xs, n, K, dst);
  return ok();
}

extern "C" bool npu_atb_pack_a_x16(const void* x16, uint32_t n, uint32_t K, uint8_t* dst, void* stream) {
  if (!x16 || !dst || !n || !K || (K % kKStep) != 0u) return false;
  const uint32_t m_pad = ((n + kMWave - 1u) / kMWave) * kMWave;
  const uint64_t total = (uint64_t)m_pad * (K >> 3);
  pack_a_x16_k<<<grid(total), kThreads, 0, st(stream)>>>((const _Float16*)x16, n, K, dst);
  return ok();
}

extern "C" bool npu_atb_pack_w(uint32_t type, const void* w, uint32_t N, uint32_t K, uint8_t* dst, void* stream) {
  if (!w || !dst || !N || !K || (N % kNWave) != 0u || (K % kKStep) != 0u) return false;
  if (type == NPU_ATB_FQ4_WIDE) {
    if ((K % FQ4_GROUP) != 0u) return false;
    const uint64_t total = (uint64_t)N * (K >> 3);
    pack_w_fq4_k<false><<<grid(total), kThreads, 0, st(stream)>>>((const uint8_t*)w, N, K, 0u, dst);
    return ok();
  }
  if ((type & 0xFF00u) == NPU_ATB_FQ4_PACKED_BASE) {
    const uint32_t base = type & 0xFFu;
    if (base < 1u || base > 254u || (K % (2u * FQ4_GROUP)) != 0u) return false;
    const uint64_t total = (uint64_t)N * (K >> 3);
    pack_w_fq4_k<true><<<grid(total), kThreads, 0, st(stream)>>>((const uint8_t*)w, N, K, base, dst);
    return ok();
  }
  switch (type) {
    case QTYPE_F32: return launch_pack_w<quant::kF32>(w, N, K, dst, stream);
    case QTYPE_F16: {
      const uint64_t total = (uint64_t)N * (K >> 3);
      pack_w_f16_k<<<grid(total), kThreads, 0, st(stream)>>>((const _Float16*)w, N, K, dst);
      return ok();
    }
    case QTYPE_BF16:
    case MM_BF16_SPLIT: return launch_pack_w<quant::kBF16>(w, N, K, dst, stream);
    case QUANT_BF16R: return launch_pack_w<quant::kBF16R>(w, N, K, dst, stream);
    case QTYPE_F8_E4M3: return launch_pack_w<quant::kF8_E4M3>(w, N, K, dst, stream);
    case QTYPE_Q8_0: return launch_pack_w<quant::kQ8_0>(w, N, K, dst, stream);
    case QTYPE_Q4_0: return launch_pack_w<quant::kQ4_0>(w, N, K, dst, stream);
    case QTYPE_Q4_1: return launch_pack_w<quant::kQ4_1>(w, N, K, dst, stream);
    case QTYPE_Q5_1: return launch_pack_w<quant::kQ5_1>(w, N, K, dst, stream);
    case QTYPE_Q2_0: return launch_pack_w<quant::kQ2_0>(w, N, K, dst, stream);
    case QTYPE_Q2_K: return launch_pack_w<quant::kQ2_K>(w, N, K, dst, stream);
    case QTYPE_Q3_K: return launch_pack_w<quant::kQ3_K>(w, N, K, dst, stream);
    case QTYPE_Q4_K: return launch_pack_w<quant::kQ4_K>(w, N, K, dst, stream);
    case QTYPE_Q5_K: return launch_pack_w<quant::kQ5_K>(w, N, K, dst, stream);
    case QUANT_Q5_KR: return launch_pack_w<quant::kQ5_KR>(w, N, K, dst, stream);
    case QTYPE_Q6_K: return launch_pack_w<quant::kQ6_K>(w, N, K, dst, stream);
    case QTYPE_IQ2_XXS: return launch_pack_w<quant::kIQ2_XXS>(w, N, K, dst, stream);
    case QTYPE_IQ2_XS: return launch_pack_w<quant::kIQ2_XS>(w, N, K, dst, stream);
    case QTYPE_IQ3_XXS: return launch_pack_w<quant::kIQ3_XXS>(w, N, K, dst, stream);
    case QTYPE_IQ1_S: return launch_pack_w<quant::kIQ1_S>(w, N, K, dst, stream);
    case QTYPE_IQ4_NL: return launch_pack_w<quant::kIQ4_NL>(w, N, K, dst, stream);
    case QTYPE_IQ3_S: return launch_pack_w<quant::kIQ3_S>(w, N, K, dst, stream);
    case QTYPE_IQ2_S: return launch_pack_w<quant::kIQ2_S>(w, N, K, dst, stream);
    case QTYPE_IQ4_XS: return launch_pack_w<quant::kIQ4_XS>(w, N, K, dst, stream);
    case QTYPE_IQ1_M: return launch_pack_w<quant::kIQ1_M>(w, N, K, dst, stream);
    case QTYPE_MXFP4: return launch_pack_w<quant::kMXFP4>(w, N, K, dst, stream);
    case QTYPE_MXFP8: return launch_pack_w<quant::kMXFP8>(w, N, K, dst, stream);
    case QTYPE_FP8_128: return launch_pack_w<quant::kFP8_128>(w, N, K, dst, stream);
    case QTYPE_Q4_128: return launch_pack_w<quant::kQ4_128>(w, N, K, dst, stream);
    case QTYPE_NVFP4: return launch_pack_w<quant::kNVFP4>(w, N, K, dst, stream);
    default: return false;
  }
}

extern "C" bool npu_atb_copy_tail(const float* src, float* dst, uint32_t rows, uint32_t cols, uint32_t dst_stride,
                                  void* stream) {
  if (!src || !dst || !rows || !cols || (cols & 3u) != 0u || dst_stride < cols) return false;
  const uint64_t total = (uint64_t)rows * (cols >> 2);
  copy_tail_k<<<grid(total), kThreads, 0, st(stream)>>>(src, dst, rows, cols, dst_stride);
  return ok();
}

extern "C" bool npu_atb_unpack_c_bf16(const void* src_bf16, float* dst, uint32_t rows, uint32_t cols,
                                      uint32_t dst_stride, void* stream) {
  if (!src_bf16 || !dst || !rows || !cols || (cols % kNWave) != 0u || dst_stride < cols) return false;
  const uint32_t m_tiles = (rows + 15u) >> 4;
  const uint32_t c_tiles = cols >> 7;
  const uint64_t blocks = (uint64_t)m_tiles * c_tiles;
  if (blocks > UINT32_MAX) return false;
  unpack_c_bf16_k<<<(uint32_t)blocks, 256u, 0, st(stream)>>>((const uint4*)src_bf16, dst, rows, cols, dst_stride);
  return ok();
}
