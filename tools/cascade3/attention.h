#pragma once
#include "buffers.h"
#include "ops.h"
#include <memory>
extern "C"
{
#include "osmos/err.h"
#include "osmos/gpu/attn_core.h"
}

// Keys and values as F16 rows, a position after another. An entry past F16's range sets overflow.
constexpr int heads_q = inner / head_dim;
static_assert(inner % 512 == 0);
__global__ void store_kv(const float *k, const float *v, _Float16 *keys, _Float16 *values, int *overflow)
{
  const size_t i = size_t(blockIdx.y) * kv + blockIdx.x * blockDim.x + threadIdx.x;
  if (!(fabsf(k[i]) <= mm::kF16Max) || !(fabsf(v[i]) <= mm::kF16Max))
    atomicOr(overflow, 1);
  keys[i] = _Float16(k[i]);
  values[i] = _Float16(v[i]);
}
// attn_mg16 casts FP32 queries directly to F16; check Q against F16's range so overflow cannot silently collapse to 0.
__global__ void check_f16(const float *x, int *overflow)
{
  const size_t i = size_t(blockIdx.y) * (inner / 4) + blockIdx.x * blockDim.x + threadIdx.x;
  const float4 v = reinterpret_cast<const float4 *>(x)[i];
  if (!(fabsf(v.x) <= mm::kF16Max) || !(fabsf(v.y) <= mm::kF16Max) || !(fabsf(v.z) <= mm::kF16Max) ||
      !(fabsf(v.w) <= mm::kF16Max))
    atomicOr(overflow, 1);
}
__global__ void fill(float *x, float value) { x[blockIdx.x * blockDim.x + threadIdx.x] = value; }

// Causal attention of 32 query heads over 2 key heads on osmos's 16-heads-a-key-head kernels (Muse-Glimmer's): a row's
// bits depend on its position alone. They scale a head by sigmoid(gate), which this model does not have: OPEN is 1 in F32.
class Attention
{
public:
  explicit Attention(int cap) : scratch(bytes(cap)), gate(max_chunk * heads_q)
  {
    constexpr float OPEN = 100;
    const AttnCoreDesc d = desc(cap);
    char err[OSMOS_ERR] = "";
    core.reset(attn_core_create(&d, scratch.get(), bytes(cap), err));
    if (!core)
      throw std::runtime_error(err);
    fill<<<max_chunk * heads_q / 128, 128>>>(gate.get(), OPEN);
    ok(hipGetLastError());
  }
  static size_t bytes(int cap)
  {
    const AttnCoreDesc d = desc(cap);
    return attn_core_scratch(&d);
  }
  // Rows pos .. pos + n over every key up to their own; their output as F32 and as the next product's x16.
  bool run(const float *q, const _Float16 *k, const _Float16 *v, int pos, int n, float *out, _Float16 *x16, int *overflow) const
  {
    AttnStep s = {};
    s.q = q, s.n_tok = n, s.pos0 = pos, s.gate = gate.get(), s.read = n > 1;
    s.keys.k = k, s.keys.v = v, s.keys.n_keys = pos + n;
    s.out = out, s.x16 = x16, s.overflow = overflow;
    return attn_core_run(core.get(), &s, nullptr);
  }

private:
  static AttnCoreDesc desc(int cap)
  {
    AttnCoreDesc d = {};
    d.heads = heads_q, d.kv_heads = kv / head_dim, d.dk = d.dv = head_dim;
    d.k_rows = d.v_rows = ATTN_ROWS_F16;
    d.scaling = 0.08838834764831845f; // 1 / sqrt(head_dim)
    d.gate = ATTN_GATE_HEAD, d.block = ATTN_BLOCK_HEADS, d.unit = ATTN_UNIT_HEADS;
    d.max_tokens = max_chunk, d.max_keys = cap;
    return d;
  }
  struct Destroy
  {
    void operator()(AttnCore *c) const { attn_core_destroy(c); }
  };
  HipBuf<byte_t> scratch;
  HipBuf<float> gate;
  std::unique_ptr<AttnCore, Destroy> core;
};
