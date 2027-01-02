// mv_run's and mv_strided's tiles for F32 weights: a decode's few rows a wave a block (against 8 waves a block), and the
// prompt's (R 3 NW 12; at most 4 rows the narrow tile, a wave all the rows of its
// own tokens) against the wide tile they replace (mv.h's wide_kernel at R 4 NW 8): every output the same bits - on
// Qwen3.8's F32 shapes (the router 512 x 2560, the inject 4 x 10240, the shared gate 1 x 2560, DeltaNet's gates
// 48 x 2560), token counts off the tiles' multiples, a stride wider than the row. needs a GPU; skipped (77) without one.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "mv.h"

extern "C" {
#include "osmos/gpu/mv.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static uint32_t rng = 1017;
static float uniform() {
  rng = rng * 1664525u + 1013904223u;
  return (float) (rng >> 8) / (float) (1 << 23) - 1.0f;
}

static float* dev(size_t n, float scale) {
  std::vector<float> h(n);
  for (float& v : h) v = scale * uniform();
  float* d = nullptr;
  CHECK(hipMalloc(&d, n * 4) == hipSuccess && hipMemcpy(d, h.data(), n * 4, hipMemcpyHostToDevice) == hipSuccess);
  return d;
}

static void run(const char* name, uint32_t rows, uint32_t cols, uint32_t n, uint32_t xs) {
  float *w = dev((size_t) rows * cols, 1.0f), *x = dev((size_t) n * xs, 4.0f), *ya = nullptr, *yb = nullptr;
  const size_t yn = (size_t) n * rows;
  CHECK(hipMalloc(&ya, yn * 4) == hipSuccess && hipMalloc(&yb, yn * 4) == hipSuccess);
  CHECK(hipMemset(ya, 0x5A, yn * 4) == hipSuccess && hipMemset(yb, 0x5A, yn * 4) == hipSuccess);
  CHECK((mv::wide_launch<quant::kF32, 4, 8>(w, rows, cols, x, xs, n, yb, rows, nullptr)));
  CHECK(mv_strided(QTYPE_F32, w, rows, cols, x, xs, n, ya, rows, nullptr) && hipDeviceSynchronize() == hipSuccess);
  std::vector<uint32_t> a(yn), b(yn);
  CHECK(hipMemcpy(a.data(), ya, yn * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(b.data(), yb, yn * 4, hipMemcpyDeviceToHost) == hipSuccess);
  size_t bad = 0;
  for (size_t i = 0; i < yn; i++) bad += a[i] != b[i];
  if (bad) std::fprintf(stderr, "  %s %u x %u, %u tokens: %zu outputs differ\n", name, rows, cols, n, bad);
  CHECK(bad == 0);
  std::printf("  %-12s %3u x %5u, %4u tokens (stride %u): the 4 x 8 wide tile's bits\n", name, rows, cols, n, xs);
  CHECK(hipFree(w) == hipSuccess && hipFree(x) == hipSuccess && hipFree(ya) == hipSuccess && hipFree(yb) == hipSuccess);
}

// a decode's (mv_run, 1 .. MV_MAX_TOKENS tokens) on a matrix short of a block of 8 waves on every CU: a wave a block -
// against the 8-wave block (mv.h's launch at its default), every output the same bits
template <int NT>
static void run_few(const char* name, uint32_t rows, uint32_t cols) {
  float *w = dev((size_t) rows * cols, 1.0f), *x = dev((size_t) NT * cols, 4.0f), *ya = nullptr, *yb = nullptr;
  const size_t yn = (size_t) NT * rows;
  CHECK(hipMalloc(&ya, yn * 4) == hipSuccess && hipMalloc(&yb, yn * 4) == hipSuccess);
  CHECK(hipMemset(ya, 0x5A, yn * 4) == hipSuccess && hipMemset(yb, 0x5A, yn * 4) == hipSuccess);
  constexpr int u = NT == 1 ? 4 : 2;  // mv.hip's F32 tune
  CHECK((mv::launch<quant::kF32, NT, 1, u>(w, rows, cols, x, cols, yb, rows, nullptr)));
  CHECK(mv_run(QTYPE_F32, w, rows, cols, x, NT, ya, nullptr) && hipDeviceSynchronize() == hipSuccess);
  std::vector<uint32_t> a(yn), b(yn);
  CHECK(hipMemcpy(a.data(), ya, yn * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(b.data(), yb, yn * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(!std::memcmp(a.data(), b.data(), yn * 4));
  std::printf("  %-12s %3u x %5u, %u tokens: the 8-wave block's bits\n", name, rows, cols, NT);
  CHECK(hipFree(w) == hipSuccess && hipFree(x) == hipSuccess && hipFree(ya) == hipSuccess && hipFree(yb) == hipSuccess);
}

// gpu_narrow_bf16 on a router kept F32: values BF16 holds (signed zeros, denormals, infinities among them) become its
// BF16 tensor, half the bytes, and every product keeps its bits at a decode's, a multi-lane step's and a prompt's
// counts, alone and first in a joint; one value BF16 cannot hold and the tensor stays F32, untouched
static void narrowed(uint32_t rows, uint32_t cols) {
  const size_t wn = (size_t) rows * cols;
  std::vector<uint32_t> h(wn);
  for (size_t i = 0; i < wn; i++) {
    const float v = 0.1f * uniform();
    std::memcpy(&h[i], &v, 4), h[i] &= 0xFFFF0000u;
  }
  h[1] = 0x80000000u, h[2] = 0x00010000u, h[cols + 3] = 0x807F0000u;
  GgufTensor t = {};
  t.type = QTYPE_F32, t.n_dims = 2, t.dims[0] = cols, t.dims[1] = rows, t.bytes = wn * 4;
  Gguf g = {};
  g.tensors = &t, g.n_tensors = 1;
  float* w = nullptr;
  void* held[2] = {nullptr, nullptr};
  CHECK(hipMalloc(&w, wn * 4) == hipSuccess && hipMalloc(&held[0], wn * 4) == hipSuccess);
  CHECK(hipMemcpy(w, h.data(), wn * 4, hipMemcpyHostToDevice) == hipSuccess);
  for (size_t at : {(size_t) 0, wn / 2, wn - 1}) {  // one low bit anywhere: left F32
    std::vector<uint32_t> odd = h;
    odd[at] |= 1u;
    CHECK(hipMemcpy(held[0], odd.data(), wn * 4, hipMemcpyHostToDevice) == hipSuccess);
    uint32_t dq = 0;
    void* was = held[0];
    CHECK(gpu_narrow_bf16(nullptr, &g, held, &dq, &t) && dq == 0 && held[0] == was);
    CHECK(gpu_table_bytes_dq(&g, held, nullptr, &dq) == wn * 4);
  }
  CHECK(hipMemcpy(held[0], h.data(), wn * 4, hipMemcpyHostToDevice) == hipSuccess);
  uint32_t dq = 0;
  CHECK(gpu_narrow_bf16(nullptr, &g, held, &dq, &t) && dq == QTYPE_BF16);
  CHECK(gpu_table_bytes_dq(&g, held, nullptr, &dq) == wn * 2);
  for (uint32_t n : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 13u, 17u, 21u, 26u, 30u, 33u, 64u, 255u, 256u, 2048u}) {
    float *x = dev((size_t) n * cols, 4.0f), *ya = nullptr, *yb = nullptr;
    const size_t yn = (size_t) n * rows;
    CHECK(hipMalloc(&ya, yn * 4) == hipSuccess && hipMalloc(&yb, yn * 4) == hipSuccess);
    CHECK(hipMemset(ya, 0x5A, yn * 4) == hipSuccess && hipMemset(yb, 0xA5, yn * 4) == hipSuccess);
    CHECK(mv_strided(QTYPE_F32, w, rows, cols, x, cols, n, ya, rows, nullptr));
    CHECK(mv_strided(dq, held[0], rows, cols, x, cols, n, yb, rows, nullptr) && hipDeviceSynchronize() == hipSuccess);
    std::vector<uint32_t> a(yn), b(yn);
    CHECK(hipMemcpy(a.data(), ya, yn * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(b.data(), yb, yn * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(!std::memcmp(a.data(), b.data(), yn * 4));
    CHECK(hipFree(x) == hipSuccess && hipFree(ya) == hipSuccess && hipFree(yb) == hipSuccess);
  }
  std::printf("  %-12s %3u x %5u held BF16: the F32 tensor's bits, 1 .. 2048 tokens\n", "router", rows, cols);
  CHECK(hipFree(w) == hipSuccess && hipFree(held[0]) == hipSuccess);
}

// QUANT_BF16R matvec parity vs QTYPE_BF16 across mv_strided, mv_joint, mv_slabs, mv_strided_crelu2, and
// mv_gate_up_swiglu at pow2 and non-pow2 widths (2048/3072/12288), plus fail-closed slice-alignment & 9216 refusals.
static void check_bf16r_mv() {
  constexpr uint32_t kR0 = 32, kR1 = 48, kRows = kR0 + kR1, kSideR = 32;
  for (uint32_t cols : {2048u, 3072u, 12288u}) {
    auto mk_bf16 = [&](uint32_t rows) {
      std::vector<uint16_t> h((size_t) rows * cols);
      for (auto& v : h) {
        const float f = 0.25f * uniform();
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        v = (uint16_t) (u >> 16);
      }
      uint16_t* d = nullptr;
      CHECK(hipMalloc(&d, h.size() * 2) == hipSuccess &&
            hipMemcpy(d, h.data(), h.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
      return d;
    };
    uint16_t *w = mk_bf16(kRows), *wu = mk_bf16(kRows), *ws = mk_bf16(kSideR);
    uint16_t *wr = nullptr, *wur = nullptr;
    CHECK(hipMalloc(&wr, (size_t) kRows * cols * 2) == hipSuccess &&
          hipMalloc(&wur, (size_t) kRows * cols * 2) == hipSuccess);
    CHECK(quant_repack_bf16r(w, kRows, cols, wr, nullptr) && quant_repack_bf16r(wu, kRows, cols, wur, nullptr));
    auto eq = [](const float* da, const float* db, size_t n) {
      std::vector<uint32_t> a(n), b(n);
      CHECK(hipMemcpy(a.data(), da, n * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(b.data(), db, n * 4, hipMemcpyDeviceToHost) == hipSuccess && a == b);
    };
    for (uint32_t n : {1u, 4u, 8u, 17u}) {
      float *x = dev((size_t) n * cols, 2.0f), *ya = nullptr, *yb = nullptr;
      float *ya0 = nullptr, *ya1 = nullptr, *yb0 = nullptr, *yb1 = nullptr, *ysa = nullptr, *ysb = nullptr;
      const size_t yn = (size_t) n * kRows;
      CHECK(hipMalloc(&ya, yn * 4) == hipSuccess && hipMalloc(&yb, yn * 4) == hipSuccess &&
            hipMalloc(&ya0, (size_t) n * kR0 * 4) == hipSuccess && hipMalloc(&ya1, (size_t) n * kR1 * 4) == hipSuccess &&
            hipMalloc(&yb0, (size_t) n * kR0 * 4) == hipSuccess && hipMalloc(&yb1, (size_t) n * kR1 * 4) == hipSuccess &&
            hipMalloc(&ysa, (size_t) n * kSideR * 4) == hipSuccess &&
            hipMalloc(&ysb, (size_t) n * kSideR * 4) == hipSuccess);
      CHECK(mv_strided(QTYPE_BF16, w, kRows, cols, x, cols, n, ya, kRows, nullptr) &&
            mv_strided(QUANT_BF16R, wr, kRows, cols, x, cols, n, yb, kRows, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      eq(ya, yb, yn);
      CHECK(mv_strided_crelu2(QTYPE_BF16, w, kRows, cols, x, cols, n, 1.5f, ya, kRows, nullptr) &&
            mv_strided_crelu2(QUANT_BF16R, wr, kRows, cols, x, cols, n, 1.5f, yb, kRows, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      eq(ya, yb, yn);
      CHECK(mv_gate_up_swiglu(QTYPE_BF16, w, wu, kRows, cols, x, cols, n, ya, kRows, nullptr) &&
            mv_gate_up_swiglu(QUANT_BF16R, wr, wur, kRows, cols, x, cols, n, yb, kRows, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      eq(ya, yb, yn);
      const MvOut oa[2] = {{ya0, kR0, kR0}, {ya1, kR1, kR1}}, ob[2] = {{yb0, kR0, kR0}, {yb1, kR1, kR1}};
      CHECK(mv_joint(QTYPE_BF16, w, cols, x, cols, n, oa, 2, nullptr) &&
            mv_joint(QUANT_BF16R, wr, cols, x, cols, n, ob, 2, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      eq(ya0, yb0, (size_t) n * kR0), eq(ya1, yb1, (size_t) n * kR1);
      // Fail closed on unaligned non-final slice (rows % 16 != 0) and rejected 9216 width
      const MvOut bad_o[2] = {{yb0, 17, 17}, {yb1, kRows - 17, kRows - 17}};
      CHECK(!mv_joint(QUANT_BF16R, wr, cols, x, cols, n, bad_o, 2, nullptr));
      CHECK(!mv_strided(QUANT_BF16R, wr, kRows, 9216, x, 9216, n, yb, kRows, nullptr));
      CHECK(!mv_strided_crelu2(QUANT_BF16R, wr, kRows, 9216, x, 9216, n, 1.5f, yb, kRows, nullptr));
      CHECK(!mv_gate_up_swiglu(QUANT_BF16R, wr, wur, kRows, 9216, x, 9216, n, yb, kRows, nullptr));
      if (n <= MV_MAX_TOKENS) {
        const MvOut osa = {ysa, kSideR, kSideR}, osb = {ysb, kSideR, kSideR};
        const MvSlab sa[2] = {{QTYPE_BF16, cols, w, x, cols, 2, oa}, {QTYPE_BF16, cols, ws, x, cols, 1, &osa}};
        const MvSlab sb[2] = {{QUANT_BF16R, cols, wr, x, cols, 2, ob}, {QTYPE_BF16, cols, ws, x, cols, 1, &osb}};
        CHECK(mv_slabs_ok(sa, 2, n) && mv_slabs(sa, 2, n, nullptr));
        CHECK(mv_slabs_ok(sb, 2, n) && mv_slabs(sb, 2, n, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        eq(ya0, yb0, (size_t) n * kR0), eq(ya1, yb1, (size_t) n * kR1), eq(ysa, ysb, (size_t) n * kSideR);
        MvSlab bad_sl[2] = {sb[0], sb[1]};
        bad_sl[0].out = bad_o;
        CHECK(!mv_slabs_ok(bad_sl, 2, n) && !mv_slabs(bad_sl, 2, n, nullptr));
        bad_sl[0] = sb[0], bad_sl[0].cols = 9216;
        CHECK(!mv_slabs_ok(bad_sl, 2, n) && !mv_slabs(bad_sl, 2, n, nullptr));
      }
      CHECK(hipFree(x) == hipSuccess && hipFree(ya) == hipSuccess && hipFree(yb) == hipSuccess &&
            hipFree(ya0) == hipSuccess && hipFree(ya1) == hipSuccess && hipFree(yb0) == hipSuccess &&
            hipFree(yb1) == hipSuccess && hipFree(ysa) == hipSuccess && hipFree(ysb) == hipSuccess);
    }
    CHECK(hipFree(w) == hipSuccess && hipFree(wu) == hipSuccess && hipFree(ws) == hipSuccess &&
          hipFree(wr) == hipSuccess && hipFree(wur) == hipSuccess);
  }
  std::printf("  QUANT_BF16R mv_strided/joint/slabs/crelu2/swiglu (2048/3072/12288) + alignment/9216 refusals: 0-ULP ok\n");
}

int main() {
  std::printf("[test_mv_f32_wide_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_mv_f32_wide_gpu] skipped: no GPU\n");
    return 77;
  }
  for (uint32_t n : {9u, 37u, 2048u}) run("router", 512, 2560, n, 2560);
  for (uint32_t n : {9u, 37u, 2048u}) run("inject", 4, 10240, n, 10240);
  run("shared gate", 1, 2560, 2048, 2560);
  run("gates", 48, 2560, 333, 2560);
  run("odd rows", 7, 2560, 100, 2600);   // past the narrow tile, rows not the tile's multiple, a wider stride
  run("three rows", 3, 512, 21, 520);    // the narrow tile with a row of its 4 past the end
  run_few<1>("sink", 48, 6144);           // Inkling's: the sink, its convs' taps
  run_few<1>("conv taps", 32, 6144);
  run_few<3>("odd rows", 7, 2560);
  run_few<8>("sink", 48, 6144);
  narrowed(512, 3072);                    // Hy4.1's routers
  narrowed(7, 512);
  check_bf16r_mv();
  std::printf("[test_mv_f32_wide_gpu] ok\n");
  return 0;
}
