#pragma once
#include "buffers.h"
#include "ops.h"
extern "C"
{
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/qtype.h"
}

// The kernels beside osmos's matrix products, which only write: squared ReLU, the residual's sum, the experts' sum.
__global__ void relu2_rows(float *x, int n)
{
  float &to = x[size_t(blockIdx.y) * n + blockIdx.x * blockDim.x + threadIdx.x];
  to = to <= 0.0f ? 0.0f : to * to;
}
__global__ void add_rows(float *x, const float *from, int n)
{
  const size_t i = size_t(blockIdx.y) * n + blockIdx.x * blockDim.x + threadIdx.x;
  x[i] += from[i];
}
// where: a pick's row in out. Summed in rank order.
__global__ void mix(float *x, const float *out, const int *where, const float *coeff)
{
  const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  float a = 0;
  for (int k = t * active; k < (t + 1) * active; ++k)
    a += out[size_t(where[k]) * hidden + i] * coeff[k];
  x[size_t(t) * hidden + i] += a;
}

// The routed experts on osmos's grouped products: the picks sorted by expert into 16-row tiles, each expert's rows read
// together. A row's bits do not depend on the rows beside it.
class Experts
{
public:
  Experts() : bounds(bounds_of(max_chunk)), x16(size_t(bounds.slots) * std::max(hidden, width) * sizeof(_Float16)),
              matrices(size_t(bounds.entries) * Q4X_GROUP_TENSORS), entry(size_t(bounds.entries) * 5),
              slot(size_t(bounds.slots) * 2), place(max_chunk * active), offsets(experts * 3)
  {
  }
  const int *where() const { return place.get(); }

  // up and down: a block's matrices, an expert after another. h and out: a row a pick, at where()'s.
  bool run(const byte_t *up, const byte_t *down, const int *picks, const float *x, float *h, float *out, int n, int *overflow)
  {
    const Q4xExpertBounds b = bounds_of(n);
    const uint32_t rows = n * active, e = bounds.entries;
    Q4xExpertTiles t = {};
    const byte_t *const base[] = {up, up, down};
    for (int j = 0; j < Q4X_GROUP_TENSORS; ++j)
      t.base[j] = base[j], t.bytes[j] = expert_bytes, t.ptr[j] = matrices.get() + size_t(j) * e;
    t.cnt = entry.get();
    uint32_t *const at = reinterpret_cast<uint32_t *>(entry.get());
    t.xg = at + e, t.yg = at + 2 * e, t.xd = at + 3 * e, t.yd = at + 4 * e;
    t.gidx = slot.get(), t.hidx = slot.get() + bounds.slots;
    t.where = place.get(), t.off = offsets.get();
    const auto product = [&](int j, int m, int cols, const uint32_t *from, float *y, const uint32_t *to)
    {
      return mm_group_tile_runs(QTYPE_Q4_0, t.ptr[j], t.cnt, b.first, b.count, Q4X_TILE_RUNS, n, m, cols, x16.get(),
                                from, y, to, nullptr);
    };
    if (!q4x_expert_tiles(picks, rows, active, experts, hidden, width, &t, nullptr) ||
        !mm_x16_rows(x, hidden, t.gidx, b.slots, hidden, x16.get(), overflow, nullptr) ||
        !product(0, width, hidden, t.xg, h, t.yg))
      return false;
    relu2_rows<<<dim3(width / 64, rows), 64>>>(h, width);
    return mm_x16_rows(h, width, t.hidx, b.slots, width, x16.get(), overflow, nullptr) &&
           product(2, hidden, width, t.xd, out, t.yd);
  }

private:
  static constexpr uint64_t expert_bytes = uint64_t(width) * hidden / 32 * 18;
  static Q4xExpertBounds bounds_of(int n)
  {
    Q4xExpertBounds b;
    q4x_expert_bounds(n * active, experts, &b);
    return b;
  }
  const Q4xExpertBounds bounds; // a whole chunk's: the tables' sizes
  HipBuf<byte_t> x16;
  HipBuf<const void *> matrices;
  HipBuf<int> entry, slot, place, offsets;
};
