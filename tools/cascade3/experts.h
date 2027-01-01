#pragma once
#include "buffers.h"
#include "ops.h"
extern "C"
{
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/qtype.h"
}

// The kernels beside osmos's matrix products, which only write F32.
__device__ float relu2(float a) { return a <= 0.0f ? 0.0f : a * a; }
// Rows of x (idx's where set, -1 none; else count of them) through squared ReLU, as the next product's x16. A thread
// writes eight neighbours of a tile's row.
__global__ void relu2_x16(const float *x, const int *idx, _Float16 *x16, int *overflow, int cols, int count)
{
  constexpr int run = 8;
  const int t = blockIdx.y, c = (blockIdx.x * blockDim.x + threadIdx.x) * run, r = t >= count ? -1 : idx ? idx[t] : t;
  if (c >= cols)
    return;
  _Float16 h[run] = {};
  bool over = false;
  if (r >= 0)
#pragma unroll
    for (int i = 0; i < run; ++i)
    {
      const float v = relu2(x[size_t(r) * cols + c + i]);
      over |= !(fabsf(v) <= mm::kF16Max);
      h[i] = _Float16(v);
    }
  if (over)
    atomicOr(overflow, 1);
  __builtin_memcpy(x16 + mm::x16_at(t, c, cols), h, sizeof h);
}
// The residuals of the shared expert and of the routed ones, summed in rank order. where: a pick's row in out.
__global__ void mix(float *x, const float *shared, const float *out, const int *where, const float *coeff)
{
  const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t at = size_t(t) * hidden + i;
  float a = 0;
  for (int k = t * active; k < (t + 1) * active; ++k)
    a += out[size_t(where[k]) * hidden + i] * coeff[k];
  x[at] = (x[at] + shared[at]) + a;
}
constexpr int whole_tiles(int rows) { return (rows + MM_TILE - 1) / MM_TILE * MM_TILE; }

// The routed experts on osmos's grouped products: the picks sorted by expert into 16-row tiles, each expert's rows read
// together. A row's bits do not depend on the rows beside it.
class Experts
{
public:
  Experts() : bounds(bounds_of(max_chunk)),
              x16(size_t(whole_tiles(bounds.slots)) * std::max(hidden, width) * sizeof(_Float16)),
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
    relu2_x16<<<dim3((width / 8 + 63) / 64, whole_tiles(b.slots)), 64>>>(h, t.hidx, f16(x16), overflow, width, b.slots);
    return product(2, hidden, width, t.xd, out, t.yd);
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
