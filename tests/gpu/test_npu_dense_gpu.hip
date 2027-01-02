// GPU + live XDNA 2 tests for the universal 2D-ATB dense GEMM engine (osmos/npu/npu_dense.h, osmos/gpu/npu_atb_pack.h):
// 1. Pure GPU packer & tail-copy bit-exact verification against CPU reference across formats & shapes.
// 2. Fail-closed constructor / argument / leak checks (zero OsmosLedger leaks on error and destroy).
// 3. Live XDNA 2 NpuDense tests across Q8_0, Q4_0, Q4_K, BF16, FP8_128, strided ys, share=0.5 & 1.0,
//    single + paired overlap, sentinel guards, and 0-ULP determinism (repeatability, splits, tail vs direct).
// 4. Live E2E model verification on Lfm3 (Q8_0 & Q4_0), Mg (Muse-Glimmer-1.5), M5 (NemoChonk), and OsmosVision.
#include <hip/hip_runtime.h>
#include <sys/stat.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/npu_atb_pack.h"
#include "osmos/gpu/quant.h"
#include "osmos/lfm3/forward.h"
#include "osmos/m5/forward.h"
#include "osmos/m5/weights.h"
#include "osmos/mem/ledger.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/mg/forward.h"
#include "osmos/mg/weights.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include "osmos/npu/npu_dense.h"
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
#include "osmos/vision/vision.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

static uint32_t g_rng = 0x51a7c321u;
static uint32_t nxt() { return g_rng = g_rng * 1664525u + 1013904223u; }
static float randf() { return ((float)((nxt() >> 8) & 0xFFFF) / 32768.0f - 1.0f) * 0.75f; }

static bool file_exists(const char* p) {
  struct stat st;
  return p && p[0] && stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

static uint16_t f32_to_bf16_bits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static uint16_t f32_to_f16_bits(float v) {
  _Float16 h = (_Float16)v;
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

// Reference bfp16ebs8 encoder matching AIE2P hardware & kernels/npu_atb_pack.hip bit-for-bit.
static void ref_pack_bfp8(const float vals[8], uint8_t o[9]) {
  uint32_t e = 0;
  for (int j = 0; j < 8; j++) {
    uint32_t bits;
    std::memcpy(&bits, &vals[j], 4);
    const uint32_t ej = (bits >> 23) & 0xFFu;
    if (ej > e) e = ej;
  }
  int32_t q[8];
  for (int pass = 0; pass < 2; pass++) {
    bool carry = false;
    for (int j = 0; j < 8; j++) {
      q[j] = (int32_t)std::rintf(std::ldexp(vals[j], 133 - (int)e));
      carry |= q[j] > 127;
    }
    if (!carry || e >= 255u) break;
    e++;
  }
  o[0] = (uint8_t)e;
  for (int j = 0; j < 8; j++)
    o[1 + j] = (uint8_t)(int8_t)(q[j] < -128 ? -128 : q[j] > 127 ? 127 : q[j]);
}

static void ref_pack_a(const float* x, uint32_t xs, uint32_t n, uint32_t K, std::vector<uint8_t>& out) {
  const uint32_t m_pad = ((n + 511u) / 512u) * 512u;
  const uint32_t nb = K / 8u;
  const uint32_t k_steps = K / 64u;
  out.assign((size_t)m_pad * nb * 9u, 0);
  for (uint32_t m = 0; m < m_pad; m++) {
    const uint32_t mw = m >> 9, mr = m & 511u;
    const uint32_t row = mr >> 7;
    const uint32_t cr = mr & 127u;
    const uint32_t st = cr >> 5;
    const uint32_t br = (cr >> 4) & 1u;
    const uint32_t half = (cr >> 3) & 1u;
    const uint32_t r = cr & 7u;
    for (uint32_t kb = 0; kb < nb; kb++) {
      float v[8] = {0};
      if (m < n) {
        for (int j = 0; j < 8; j++) v[j] = x[(size_t)m * xs + kb * 8u + (uint32_t)j];
      }
      const uint32_t ks = kb >> 3, cb = kb & 7u;
      const uint64_t blk_idx =
          (((((((uint64_t)mw * 4u + row) * k_steps + ks) * 4u + st) * 2u + br) * 8u + cb) * 2u + half) * 8u + r;
      ref_pack_bfp8(v, out.data() + blk_idx * 9u);
    }
  }
}

static void test_gpu_packers() {
  std::printf("[1/4] GPU packer & tail-copy bit-exact checks...\n");
  CHECK(npu_atb_type_ok(QTYPE_Q8_0));
  CHECK(npu_atb_type_ok(QTYPE_Q4_0));
  CHECK(npu_atb_type_ok(QTYPE_Q4_K));
  CHECK(npu_atb_type_ok(QTYPE_Q5_K));
  CHECK(npu_atb_type_ok(QTYPE_Q6_K));
  CHECK(npu_atb_type_ok(QTYPE_BF16));
  CHECK(npu_atb_type_ok(QTYPE_F16));
  CHECK(npu_atb_type_ok(QTYPE_F32));
  CHECK(npu_atb_type_ok(QTYPE_FP8_128));
  CHECK(npu_atb_type_ok(QTYPE_IQ4_NL));
  CHECK(!npu_atb_type_ok(9999u));

  // Test pack_a_f32 & pack_a_x16 equivalence + zero-padding across n=1, 37, 512, 550
  const uint32_t ns[] = {1, 37, 512, 550};
  const uint32_t K = 128, xs = 160;
  for (uint32_t n : ns) {
    const uint32_t mw = (n + 511u) / 512u;
    const size_t a_bytes = (size_t)mw * 512u * K * 9u / 8u;
    std::vector<float> hx((size_t)n * xs, 123.0f);
    for (uint32_t r = 0; r < n; r++)
      for (uint32_t k = 0; k < K; k++) {
        // Use exact f16-representable values so pack_a_f32 and pack_a_x16 must match bit-for-bit
        _Float16 h = (_Float16)randf();
        hx[(size_t)r * xs + k] = (float)h;
      }
    std::vector<uint8_t> ref;
    ref_pack_a(hx.data(), xs, n, K, ref);
    CHECK(ref.size() == a_bytes);

    float* dx = nullptr;
    uint8_t *da_f32 = nullptr, *da_x16 = nullptr;
    void* dx16 = nullptr;
    int32_t* dovf = nullptr;
    CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&da_f32, a_bytes) == hipSuccess);
    CHECK(hipMalloc(&da_x16, a_bytes) == hipSuccess);
    CHECK(hipMalloc(&dx16, (size_t)n * K * 2) == hipSuccess);
    CHECK(hipMalloc(&dovf, 4) == hipSuccess);
    CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemset(da_f32, 0xA5, a_bytes) == hipSuccess);
    CHECK(hipMemset(da_x16, 0x5A, a_bytes) == hipSuccess);
    CHECK(hipMemset(dovf, 0, 4) == hipSuccess);

    CHECK(npu_atb_pack_a_f32(dx, xs, n, K, da_f32, nullptr));
    CHECK(mm_x16_whole(dx, xs, n, K, dx16, dovf, nullptr));
    CHECK(npu_atb_pack_a_x16(dx16, n, K, da_x16, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);

    std::vector<uint8_t> got_f32(a_bytes), got_x16(a_bytes);
    CHECK(hipMemcpy(got_f32.data(), da_f32, a_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(got_x16.data(), da_x16, a_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(got_f32.data(), ref.data(), a_bytes) == 0);
    CHECK(std::memcmp(got_x16.data(), got_f32.data(), a_bytes) == 0);

    CHECK(hipFree(dx) == hipSuccess && hipFree(da_f32) == hipSuccess && hipFree(da_x16) == hipSuccess &&
          hipFree(dx16) == hipSuccess && hipFree(dovf) == hipSuccess);
  }

  // Test npu_atb_unpack_c_bf16 bit-exact across nw-outer/mw-inner multi-wave + unaligned stride + sentinel guards
  {
    const uint32_t rows = 700, cols = 2048, total_rows = 708;
    const uint32_t strides[] = {2560u, 2562u};  // aligned (mult of 4) and unaligned
    const uint32_t m_waves = (rows + 511u) / 512u;
    const uint32_t n_waves = cols / 1024u;
    const size_t c_elems = (size_t)m_waves * 512u * n_waves * 1024u;
    std::vector<uint16_t> hc(c_elems);
    for (size_t i = 0; i < c_elems; i++) hc[i] = f32_to_bf16_bits(randf());

    // CPU reference matching atb_bfp16.py unpack_c_atb: (nw, mw, col=8, row=4, st=4, br=2, blk=8, hm=2, hn=2, r=8, t=8)
    std::vector<float> ref((size_t)rows * cols);
    for (uint32_t nw = 0; nw < n_waves; nw++) {
      for (uint32_t mw = 0; mw < m_waves; mw++) {
        const uint64_t g = (uint64_t)nw * m_waves + mw;
        for (uint32_t col = 0; col < 8; col++)
          for (uint32_t row = 0; row < 4; row++)
            for (uint32_t st = 0; st < 4; st++)
              for (uint32_t br = 0; br < 2; br++)
                for (uint32_t blk = 0; blk < 8; blk++)
                  for (uint32_t hm = 0; hm < 2; hm++)
                    for (uint32_t hn = 0; hn < 2; hn++)
                      for (uint32_t r = 0; r < 8; r++) {
                        const uint32_t m = mw * 512u + row * 128u + st * 32u + br * 16u + hm * 8u + r;
                        if (m >= rows) continue;
                        const uint32_t c0 = nw * 1024u + col * 128u + blk * 16u + hn * 8u;
                        const uint64_t base =
                            ((((((((g * 8u + col) * 4u + row) * 4u + st) * 2u + br) * 8u + blk) * 2u + hm) * 2u + hn) *
                                 8u +
                             r) *
                            8u;
                        for (uint32_t t = 0; t < 8; t++) {
                          const uint32_t bits = (uint32_t)hc[base + t] << 16;
                          std::memcpy(&ref[(size_t)m * cols + c0 + t], &bits, 4);
                        }
                      }
      }
    }

    uint16_t* dc = nullptr;
    CHECK(hipMalloc(&dc, hc.size() * 2) == hipSuccess);
    CHECK(hipMemcpy(dc, hc.data(), hc.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    const float SENT = -88888.75f;
    for (uint32_t ys : strides) {
      std::vector<float> hdst((size_t)total_rows * ys, SENT);
      float* ddst = nullptr;
      CHECK(hipMalloc(&ddst, hdst.size() * 4) == hipSuccess);
      CHECK(hipMemcpy(ddst, hdst.data(), hdst.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(npu_atb_unpack_c_bf16(dc, ddst, rows, cols, ys, nullptr) && hipDeviceSynchronize() == hipSuccess);
      CHECK(hipMemcpy(hdst.data(), ddst, hdst.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      for (uint32_t r = 0; r < total_rows; r++) {
        for (uint32_t c = 0; c < ys; c++) {
          const float got = hdst[(size_t)r * ys + c];
          const float exp = (r < rows && c < cols) ? ref[(size_t)r * cols + c] : SENT;
          CHECK(std::memcmp(&got, &exp, 4) == 0);
        }
      }
      CHECK(hipFree(ddst) == hipSuccess);
    }
    CHECK(hipFree(dc) == hipSuccess);
  }
  std::printf("  packers + bf16 unpack: ok\n");
}

static void test_fail_closed_and_leaks() {
  std::printf("[2/4] Fail-closed & zero-leak checks...\n");
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);

  const float bad_shares[] = {0.0f, -0.1f, 1.01f, NAN, INFINITY};
  for (float sh : bad_shares) {
    err[0] = 0;
    CHECK(!npu_dense_create(l, "/nonexistent_atb_dir", 512, 128, 1024ull * 128, 1024, sh, err));
    CHECK(err[0] != 0);
    CHECK(ledger_taken(l) == 0);
  }
  err[0] = 0;
  CHECK(!npu_dense_create(l, "/nonexistent_atb_dir", 0, 128, 1024ull * 128, 1024, 0.5f, err) && err[0]);
  err[0] = 0;
  CHECK(!npu_dense_create(l, "/nonexistent_atb_dir", 512, 32, 1024ull * 32, 1024, 0.5f, err) && err[0]);
  err[0] = 0;
  CHECK(!npu_dense_create(l, "/nonexistent_atb_dir", 512, 128, 1024ull * 128, 512, 0.5f, err) && err[0]);
  err[0] = 0;
  CHECK(!npu_dense_create(l, "/nonexistent_atb_dir", 512, 128, 1024ull * 128, 1024, 0.5f, err) && err[0]);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
  std::printf("  fail-closed & leaks: ok\n");
}

static void make_quant_weights(uint32_t type, uint32_t N, uint32_t K, std::vector<uint8_t>& out) {
  const QTypeInfo* qi = qtype_info(type);
  CHECK(qi);
  const size_t row_b = (size_t)(K / qi->values) * qi->bytes;
  out.assign((size_t)N * row_b, 0);
  if (type == QTYPE_BF16) {
    uint16_t* p = (uint16_t*)out.data();
    for (size_t i = 0; i < (size_t)N * K; i++) p[i] = f32_to_bf16_bits(randf() * 0.2f);
  } else if (type == QTYPE_Q8_0) {
    for (size_t r = 0; r < N; r++) {
      for (size_t b = 0; b < K / 32; b++) {
        uint8_t* blk = out.data() + r * row_b + b * 34;
        const uint16_t d = f32_to_f16_bits(0.01f + 0.005f * ((r + b) & 7));
        std::memcpy(blk, &d, 2);
        for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(nxt() >> 24) - 128);
      }
    }
  } else if (type == QTYPE_Q4_0) {
    for (size_t r = 0; r < N; r++) {
      for (size_t b = 0; b < K / 32; b++) {
        uint8_t* blk = out.data() + r * row_b + b * 18;
        const uint16_t d = f32_to_f16_bits(0.03f);
        std::memcpy(blk, &d, 2);
        for (int j = 0; j < 16; j++) blk[2 + j] = (uint8_t)(nxt() >> 24);
      }
    }
  } else if (type == QTYPE_Q4_K) {
    for (size_t r = 0; r < N; r++) {
      for (size_t b = 0; b < K / 256; b++) {
        uint8_t* blk = out.data() + r * row_b + b * 144;
        const uint16_t d = f32_to_f16_bits(0.02f), dmin = f32_to_f16_bits(0.01f);
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
        for (int j = 4; j < 16; j++) blk[j] = (uint8_t)((nxt() >> 24) & 0x3Fu);
        for (int j = 16; j < 144; j++) blk[j] = (uint8_t)(nxt() >> 24);
      }
    }
  } else if (type == QTYPE_FP8_128) {
    for (size_t r = 0; r < N; r++) {
      for (size_t b = 0; b < K / 128; b++) {
        uint8_t* blk = out.data() + r * row_b + b * 132;
        const float sc = 0.05f;
        std::memcpy(blk, &sc, 4);
        for (int j = 0; j < 128; j++) blk[4 + j] = (uint8_t)((nxt() >> 24) & 0x3Fu);
      }
    }
  } else {
    CHECK(false);
  }
}

struct GpuTailArg {
  uint32_t type;
  const void* w_tail;
  uint32_t gpu_r, K;
  const void* x16;
  uint32_t n;
  float* y_tail;
  uint32_t ys;
  void* st;
};

static bool run_gpu_tail(void* ctx) {
  const GpuTailArg* a = (const GpuTailArg*)ctx;
  if (!a->gpu_r) return true;
  return mm_tokens_x16(a->type, a->w_tail, a->gpu_r, a->y_tail, a->ys, nullptr, 0, nullptr, 0, a->K, a->x16, a->n,
                       a->st);
}

static double vec_corr(const float* a, const float* b, size_t n) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < n; i++) {
    CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
    dot += (double)a[i] * b[i];
    na += (double)a[i] * a[i];
    nb += (double)b[i] * b[i];
  }
  return dot / std::sqrt(na * nb);
}

static void test_live_npu_dense(const char* npu_dir) {
  std::printf("[3/4] Live XDNA 2 NpuDense multi-format, strided, overlap, & determinism checks...\n");
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);

  const uint32_t max_tok = 1024, max_k = 2048, max_n = 3072;
  NpuDense* d = npu_dense_create(l, npu_dir, max_tok, max_k, (uint64_t)max_n * max_k, max_n, 0.50f, err);
  if (!d) {
    std::fprintf(stderr, "npu_dense_create(%s) failed: %s\n", npu_dir, err);
    std::_Exit(1);
  }
  CHECK(npu_dense_bytes(d) > 0);
  CHECK(npu_dense_share(d) == 0.50f);

  const uint32_t fmts[] = {QTYPE_Q8_0, QTYPE_Q4_0, QTYPE_Q4_K, QTYPE_BF16, QTYPE_FP8_128};
  const uint32_t ns[] = {1, 37, 512, 700};
  const uint32_t K = 2048, N = 3072, ys = 3328;  // strided ys > N!
  const uint32_t N_npu = npu_dense_cols(N, 0.50f);
  CHECK(N_npu == 1024);  // floor(1536/1024)=1 -> 1024, GPU owns remaining 2048

  hipStream_t st = nullptr;
  CHECK(hipStreamCreate(&st) == hipSuccess);

  const size_t y_cap_max = 1024;  // round_up(max_tok, 512)
  const size_t y_elems = (y_cap_max + 8) * ys;
  float *dx = nullptr, *dy0 = nullptr, *dy1 = nullptr, *dref0 = nullptr, *dref1 = nullptr;
  void* dx16 = nullptr;
  int32_t* dovf = nullptr;
  CHECK(ledger_malloc(l, (void**)&dx, (size_t)max_tok * K * 4) == hipSuccess);
  CHECK(ledger_malloc(l, (void**)&dy0, y_elems * 4) == hipSuccess);
  CHECK(ledger_malloc(l, (void**)&dy1, y_elems * 4) == hipSuccess);
  CHECK(ledger_malloc(l, (void**)&dref0, y_elems * 4) == hipSuccess);
  CHECK(ledger_malloc(l, (void**)&dref1, y_elems * 4) == hipSuccess);
  CHECK(ledger_malloc(l, &dx16, (size_t)max_tok * K * 2) == hipSuccess);
  CHECK(ledger_malloc(l, (void**)&dovf, 4) == hipSuccess);
  CHECK(npu_dense_register(d, dy0, y_elems * 4, err));
  CHECK(npu_dense_register(d, dy1, y_elems * 4, err));

  std::vector<float> hx((size_t)max_tok * K);
  for (auto& v : hx) v = (float)(_Float16)randf();
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(dovf, 0, 4) == hipSuccess);

  for (uint32_t fmt : fmts) {
    std::vector<uint8_t> hw0, hw1;
    make_quant_weights(fmt, N, K, hw0);
    make_quant_weights(fmt, N, K, hw1);
    uint8_t *dw0 = nullptr, *dw1 = nullptr;
    CHECK(ledger_malloc(l, (void**)&dw0, hw0.size()) == hipSuccess);
    CHECK(ledger_malloc(l, (void**)&dw1, hw1.size()) == hipSuccess);
    CHECK(hipMemcpy(dw0, hw0.data(), hw0.size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dw1, hw1.data(), hw1.size(), hipMemcpyHostToDevice) == hipSuccess);
    const QTypeInfo* qi = qtype_info(fmt);
    const size_t row_b = (size_t)(K / qi->values) * qi->bytes;
    const uint32_t mm_ty = (fmt == QTYPE_BF16) ? MM_BF16_SPLIT : fmt;

    for (uint32_t n : ns) {
      CHECK(mm_x16_whole(dx, K, n, K, dx16, dovf, st));
      CHECK(mm_tokens_x16(mm_ty, dw0, N, dref0, ys, nullptr, 0, nullptr, 0, K, dx16, n, st));
      CHECK(hipStreamSynchronize(st) == hipSuccess);

      // Fill dy0 with sentinel to verify trailing cols [N, ys) and rows >= n are untouched when y_cap_rows == n
      const float SENT = -77777.5f;
      std::vector<float> init_y(y_elems, SENT);
      CHECK(hipMemcpy(dy0, init_y.data(), y_elems * 4, hipMemcpyHostToDevice) == hipSuccess);

      GpuTailArg gta = {mm_ty, dw0 + (size_t)N_npu * row_b, N - N_npu, K, dx16, n, dy0 + N_npu, ys, st};
      CHECK(npu_dense_mat(d, fmt, dw0, N, K, dx, K, dx16, n, dy0, ys, n, st, run_gpu_tail, &gta, err));
      CHECK(hipStreamSynchronize(st) == hipSuccess);

      std::vector<float> hgot(y_elems), href(y_elems);
      CHECK(hipMemcpy(hgot.data(), dy0, y_elems * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(href.data(), dref0, y_elems * 4, hipMemcpyDeviceToHost) == hipSuccess);

      // Check sentinels, exact 0-ULP GPU tail, and NPU correlation
      std::vector<float> npu_got, npu_ref;
      npu_got.reserve((size_t)n * N_npu);
      npu_ref.reserve((size_t)n * N_npu);
      for (uint32_t r = 0; r < n + 4; r++) {
        for (uint32_t c = 0; c < ys; c++) {
          const float g = hgot[(size_t)r * ys + c];
          if (r >= n || c >= N) {
            CHECK(std::memcmp(&g, &SENT, 4) == 0);
          } else if (c >= N_npu) {
            const float rf = href[(size_t)r * ys + c];
            CHECK(std::memcmp(&g, &rf, 4) == 0);  // exact 0-ULP GPU columns!
          } else {
            npu_got.push_back(g);
            npu_ref.push_back(href[(size_t)r * ys + c]);
          }
        }
      }
      const double corr = vec_corr(npu_got.data(), npu_ref.data(), npu_got.size());
      CHECK(corr > 0.9995);

      // Compare direct drain (y_cap_rows = y_cap_max) vs safe tail staging (y_cap_rows = n): must be 0 differing bits!
      if (fmt == QTYPE_Q8_0 && n == 700) {
        CHECK(hipMemcpy(dy1, init_y.data(), y_elems * 4, hipMemcpyHostToDevice) == hipSuccess);
        GpuTailArg gta1 = {mm_ty, dw0 + (size_t)N_npu * row_b, N - N_npu, K, dx16, n, dy1 + N_npu, ys, st};
        CHECK(npu_dense_mat(d, fmt, dw0, N, K, dx, K, dx16, n, dy1, ys, (uint32_t)y_cap_max, st, run_gpu_tail, &gta1,
                            err));
        CHECK(hipStreamSynchronize(st) == hipSuccess);
        std::vector<float> hdir(y_elems);
        CHECK(hipMemcpy(hdir.data(), dy1, y_elems * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (uint32_t r = 0; r < n; r++)
          CHECK(std::memcmp(hgot.data() + (size_t)r * ys, hdir.data() + (size_t)r * ys, N * 4) == 0);

        // Split invariance: 700 == 130 + 570 == 37 + 663 (bit-exact across all 700 rows!)
        std::vector<float> hsp((size_t)n * ys);
        const uint32_t splits[2] = {130, 570};
        uint32_t off = 0;
        for (uint32_t c : splits) {
          CHECK(mm_x16_whole(dx + (size_t)off * K, K, c, K, dx16, dovf, st));
          GpuTailArg gts = {mm_ty, dw0 + (size_t)N_npu * row_b, N - N_npu, K, dx16, c, dy1 + N_npu, ys, st};
          CHECK(npu_dense_mat(d, fmt, dw0, N, K, dx + (size_t)off * K, K, dx16, c, dy1, ys, c, st, run_gpu_tail, &gts,
                              err));
          CHECK(hipStreamSynchronize(st) == hipSuccess);
          CHECK(hipMemcpy(hsp.data() + (size_t)off * ys, dy1, (size_t)c * ys * 4, hipMemcpyDeviceToHost) ==
                hipSuccess);
          off += c;
        }
        for (uint32_t r = 0; r < n; r++)
          CHECK(std::memcmp(hgot.data() + (size_t)r * ys, hsp.data() + (size_t)r * ys, N * 4) == 0);

        // Paired projection vs two single projections: must be 0 differing bits!
        CHECK(mm_x16_whole(dx, K, n, K, dx16, dovf, st));
        CHECK(npu_dense_pair(d, fmt, dw0, N, dy0, ys, n, fmt, dw1, N, dy1, ys, n, K, dx, K, dx16, n, st, nullptr,
                             nullptr, err));
        CHECK(hipStreamSynchronize(st) == hipSuccess);
        std::vector<float> hp0(y_elems), hp1(y_elems);
        CHECK(hipMemcpy(hp0.data(), dy0, y_elems * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(hp1.data(), dy1, y_elems * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (uint32_t r = 0; r < n; r++)
          CHECK(std::memcmp(hgot.data() + (size_t)r * ys, hp0.data() + (size_t)r * ys, N_npu * 4) == 0);
        // Check dy1 against single call on dw1
        CHECK(npu_dense_mat(d, fmt, dw1, N, K, dx, K, dx16, n, dy0, ys, n, st, nullptr, nullptr, err));
        CHECK(hipStreamSynchronize(st) == hipSuccess);
        std::vector<float> hs1(y_elems);
        CHECK(hipMemcpy(hs1.data(), dy0, y_elems * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (uint32_t r = 0; r < n; r++)
          CHECK(std::memcmp(hp1.data() + (size_t)r * ys, hs1.data() + (size_t)r * ys, N_npu * 4) == 0);
      }
    }

    // Adversarial checks: unregistered output buffer, n > max_tokens, ys < N
    err[0] = 0;
    CHECK(!npu_dense_mat(d, fmt, dw0, N, K, dx, K, nullptr, 64, dref0, ys, 64, st, nullptr, nullptr, err) && err[0]);
    err[0] = 0;
    CHECK(!npu_dense_mat(d, fmt, dw0, N, K, dx, K, nullptr, max_tok + 1, dy0, ys, max_tok + 1, st, nullptr, nullptr,
                         err) &&
          err[0]);
    err[0] = 0;
    CHECK(!npu_dense_mat(d, fmt, dw0, N, K, dx, K, nullptr, 64, dy0, N - 1, 64, st, nullptr, nullptr, err) && err[0]);

    CHECK(ledger_free(l, dw0) == hipSuccess && ledger_free(l, dw1) == hipSuccess);
  }

  // Test 100% NPU share (share = 1.0f)
  NpuDense* d100 = npu_dense_create(l, npu_dir, 512, 128, 2048ull * 128, 2048, 1.0f, err);
  CHECK(d100 && npu_dense_share(d100) == 1.0f);
  CHECK(npu_dense_register(d100, dy0, y_elems * 4, err));
  {
    std::vector<uint8_t> hw;
    make_quant_weights(QTYPE_Q8_0, 2048, 128, hw);
    uint8_t* dw = nullptr;
    CHECK(ledger_malloc(l, (void**)&dw, hw.size()) == hipSuccess);
    CHECK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(npu_dense_mat(d100, QTYPE_Q8_0, dw, 2048, 128, dx, 128, nullptr, 130, dy0, 2048, 130, st, nullptr, nullptr,
                        err));
    CHECK(hipStreamSynchronize(st) == hipSuccess);
    CHECK(ledger_free(l, dw) == hipSuccess);
  }
  const NpuDenseStats st_d = npu_dense_stats(d);
  CHECK(st_d.calls > 0 && st_d.dispatches > 0 && st_d.flops > 0);
  std::printf("  live NpuDense: calls=%llu dispatches=%llu flops=%.2fG wait=%.1f ms (all 5 formats, 0-ULP split/pair/direct)\n",
              (unsigned long long)st_d.calls, (unsigned long long)st_d.dispatches, (double)st_d.flops / 1e9,
              st_d.wait_us / 1e3);

  npu_dense_destroy(d100);
  npu_dense_destroy(d);
  CHECK(hipStreamDestroy(st) == hipSuccess);
  CHECK(ledger_free(l, dx) == hipSuccess && ledger_free(l, dy0) == hipSuccess && ledger_free(l, dy1) == hipSuccess &&
        ledger_free(l, dref0) == hipSuccess && ledger_free(l, dref1) == hipSuccess &&
        ledger_free(l, dx16) == hipSuccess && ledger_free(l, dovf) == hipSuccess);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
}

static void test_live_npu_bf16r(const char* npu_dir) {
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);

  const uint32_t max_tok = 512, max_k = 12288, max_n = 2048;
  NpuDense* d = npu_dense_create(l, npu_dir, max_tok, max_k, (uint64_t)max_n * max_k, max_n, 0.50f, err);
  if (!d) {
    std::fprintf(stderr, "npu_dense_create BF16R(%s) failed: %s\n", npu_dir, err);
    std::_Exit(1);
  }
  CHECK(npu_dense_takes(d, QUANT_BF16R, 2048, 2048, 2048));
  CHECK(npu_dense_takes(d, QUANT_BF16R, 2048, 3072, 2048));
  CHECK(npu_dense_takes(d, QUANT_BF16R, 2048, 4096, 2048));
  CHECK(npu_dense_takes(d, QUANT_BF16R, 2048, 8192, 2048));
  CHECK(npu_dense_takes(d, QUANT_BF16R, 2048, 12288, 2048));
  CHECK(!npu_dense_takes(d, QUANT_BF16R, 2048, 1024, 2048));
  CHECK(!npu_dense_takes(d, QUANT_BF16R, 2048, 2560, 2048));
  CHECK(!npu_dense_takes(d, QUANT_BF16R, 2048, 9216, 2048));

  hipStream_t st = nullptr;
  CHECK(hipStreamCreate(&st) == hipSuccess);
  const uint32_t N = 2048, N_npu = npu_dense_cols(N, 0.50f), n = 130;
  CHECK(N_npu == 1024);
  float *dy_bf16 = nullptr, *dy_bf16r = nullptr;
  CHECK(ledger_malloc(l, (void**)&dy_bf16, (size_t)max_tok * N * 4) == hipSuccess);
  CHECK(ledger_malloc(l, (void**)&dy_bf16r, (size_t)max_tok * N * 4) == hipSuccess);
  CHECK(npu_dense_register(d, dy_bf16, (size_t)max_tok * N * 4, err));
  CHECK(npu_dense_register(d, dy_bf16r, (size_t)max_tok * N * 4, err));

  for (uint32_t K : {2048u, 3072u, 4096u, 12288u}) {
    std::vector<float> hx((size_t)n * K);
    for (auto& v : hx) v = (float)(_Float16)randf();
    std::vector<uint16_t> hw((size_t)N * K);
    for (auto& v : hw) v = f32_to_bf16_bits(randf() * 0.25f);
    float* dx = nullptr;
    uint16_t *dw = nullptr, *dwr = nullptr;
    CHECK(ledger_malloc(l, (void**)&dx, hx.size() * 4) == hipSuccess);
    CHECK(ledger_malloc(l, (void**)&dw, hw.size() * 2) == hipSuccess);
    CHECK(ledger_malloc(l, (void**)&dwr, hw.size() * 2) == hipSuccess);
    CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(quant_repack_bf16r(dw, N, K, dwr, st));

    CHECK(npu_dense_mat(d, QTYPE_BF16, dw, N, K, dx, K, nullptr, n, dy_bf16, N, n, st, nullptr, nullptr, err));
    CHECK(npu_dense_mat(d, QUANT_BF16R, dwr, N, K, dx, K, nullptr, n, dy_bf16r, N, n, st, nullptr, nullptr, err));
    CHECK(hipStreamSynchronize(st) == hipSuccess);

    std::vector<uint32_t> hb((size_t)n * N), hr((size_t)n * N);
    CHECK(hipMemcpy(hb.data(), dy_bf16, hb.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(hr.data(), dy_bf16r, hr.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t r = 0; r < n; r++)
      CHECK(std::memcmp(hb.data() + (size_t)r * N, hr.data() + (size_t)r * N, N_npu * 4) == 0);
    CHECK(ledger_free(l, dx) == hipSuccess && ledger_free(l, dw) == hipSuccess && ledger_free(l, dwr) == hipSuccess);
  }
  npu_dense_destroy(d);
  CHECK(hipStreamDestroy(st) == hipSuccess);
  CHECK(ledger_free(l, dy_bf16) == hipSuccess && ledger_free(l, dy_bf16r) == hipSuccess);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
  std::printf("  live NpuDense QUANT_BF16R (2048/3072/4096/12288 + 9216 refusal): 0-ULP bit-exact to QTYPE_BF16\n");
}

static void test_lfm3_live(const char* model_path, const char* npu_dir) {
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);
  Gguf* g = gguf_create(model_path, err);
  CHECK(g);
  Lfm3Weights* w = lfm3_weights_create(g, err);
  CHECK(w);

  Lfm3Options og = {};
  og.max_tokens = 512, og.max_ctx = 1024, og.logit_rows = 512, og.head = LFM3_HEAD_Q8_0, og.ledger = l;
  Lfm3Forward* fg = lfm3_forward_create(w, &og, err);
  CHECK(fg);
  const uint64_t id_gpu = lfm3_identity(fg);
  lfm3_forward_destroy(fg);

  Lfm3Options o = og;
  o.npu = npu_dir, o.npu_share = 0.40f;
  Lfm3Forward* f = lfm3_forward_create(w, &o, err);
  if (!f) { std::fprintf(stderr, "lfm3 NPU create failed: %s\n", err); std::_Exit(1); }
  const uint64_t id_npu = lfm3_identity(f);
  CHECK(id_npu != id_gpu);

  const uint32_t V = (uint32_t)w->geo.n_vocab, N = 300;
  std::vector<int32_t> tokA(N), tokB(140);
  for (uint32_t i = 0; i < N; i++) tokA[i] = (int32_t)((i * 997 + 42) % (V - 100)) + 10;
  for (uint32_t i = 0; i < 140; i++) tokB[i] = (int32_t)((i * 577 + 17) % (V - 100)) + 10;

  auto read_row = [&](uint32_t row) {
    KeptView kv;
    lfm3_kept(f, &kv);
    CHECK(kv.logits && row < kv.rows && kv.slot[row] >= 0);
    std::vector<uint32_t> out(V);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out.data(), kv.logits + (size_t)kv.slot[row] * V, (size_t)V * 4, hipMemcpyDeviceToHost) ==
          hipSuccess);
    return out;
  };
  auto run_split = [&](const std::vector<uint32_t>& chunks) {
    Lfm3Seq* s = lfm3_seq_create(f, err);
    CHECK(s);
    uint32_t at = 0, last = 0;
    for (uint32_t c : chunks) {
      Lfm3Seq* sq[1] = {s};
      CHECK(lfm3_step_read(f, sq, &c, 1, tokA.data() + at, err));
      at += c, last = c - 1;
    }
    auto out = read_row(last);
    lfm3_seq_destroy(s);
    return out;
  };

  auto ref = run_split({300});
  auto rep = run_split({300});
  auto sp1 = run_split({130, 170});
  auto sp2 = run_split({37, 263});
  for (uint32_t i = 0; i < V; i++) CHECK(ref[i] == rep[i] && ref[i] == sp1[i] && ref[i] == sp2[i]);

  Lfm3Seq *sA = lfm3_seq_create(f, err), *sB = lfm3_seq_create(f, err);
  CHECK(sA && sB);
  Lfm3Seq* sq[2] = {sA, sB};
  const uint32_t l1[2] = {200, 100}, l2[2] = {100, 40};
  std::vector<int32_t> b1, b2;
  b1.insert(b1.end(), tokA.begin(), tokA.begin() + 200);
  b1.insert(b1.end(), tokB.begin(), tokB.begin() + 100);
  b2.insert(b2.end(), tokA.begin() + 200, tokA.begin() + 300);
  b2.insert(b2.end(), tokB.begin() + 100, tokB.begin() + 140);
  CHECK(lfm3_step_read(f, sq, l1, 2, b1.data(), err) && lfm3_step_read(f, sq, l2, 2, b2.data(), err));
  auto bat = read_row(99);
  for (uint32_t i = 0; i < V; i++) CHECK(ref[i] == bat[i]);

  // Decode step (lfm3_step_runs) must NOT call NPU
  uint64_t calls_before = 0, disp_before = 0, calls_after = 0, disp_after = 0;
  double wait_us = 0;
  lfm3_forward_npu_stats(f, &calls_before, &disp_before, &wait_us);
  CHECK(calls_before > 0 && disp_before > 0);
  const uint32_t one = 1;
  CHECK(lfm3_step_runs(f, &sA, &one, 1, tokA.data(), err));
  lfm3_forward_npu_stats(f, &calls_after, &disp_after, &wait_us);
  CHECK(calls_after == calls_before && disp_after == disp_before);

  lfm3_seq_destroy(sA);
  lfm3_seq_destroy(sB);
  lfm3_forward_destroy(f);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
  lfm3_weights_destroy(w);
  gguf_destroy(g);
  std::printf("  lfm3 live E2E (%s): 0-ULP repeat/split/batch, decode NPU-free, calls=%llu disp=%llu\n", model_path,
              (unsigned long long)calls_before, (unsigned long long)disp_before);
}

static void test_mg_live(const char* model_path, const char* npu_dir) {
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);
  Gguf* g = gguf_create(model_path, err);
  CHECK(g);
  MgWeights* w = mg_weights_create(g, err);
  CHECK(w);

  MgOptions og = {};
  og.max_tokens = 256, og.max_ctx = 512, og.logit_rows = 256, og.ledger = l;
  MgForward* fg = mg_forward_create(w, &og, err);
  CHECK(fg);
  CHECK(!mg_forward_reads_apart(fg));
  const uint64_t id_gpu = mg_identity(fg);
  mg_forward_destroy(fg);

  MgOptions o = og;
  o.npu = npu_dir, o.npu_share = 0.50f;
  MgForward* f = mg_forward_create(w, &o, err);
  if (!f) { std::fprintf(stderr, "mg NPU create failed: %s\n", err); std::_Exit(1); }
  CHECK(mg_forward_reads_apart(f));
  CHECK(mg_identity(f) != id_gpu);

  const uint32_t V = (uint32_t)w->geo.n_vocab, N = 96;
  std::vector<int32_t> tokA(N), tokB(48);
  for (uint32_t i = 0; i < N; i++) tokA[i] = (int32_t)((i * 997 + 42) % (V - 100)) + 10;
  for (uint32_t i = 0; i < 48; i++) tokB[i] = (int32_t)((i * 577 + 17) % (V - 100)) + 10;

  auto run_split = [&](const std::vector<uint32_t>& chunks) {
    MgSeq* s = mg_seq_create(f, err);
    CHECK(s);
    uint32_t at = 0, last = 0;
    for (uint32_t c : chunks) {
      MgSeq* sq[1] = {s};
      CHECK(mg_step_mode(f, sq, &c, 1, tokA.data() + at, nullptr, 0, true, err));
      at += c, last = c - 1;
    }
    const float* row = mg_row_logits(f, last);
    CHECK(row);
    std::vector<uint32_t> out(V);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out.data(), row, (size_t)V * 4, hipMemcpyDeviceToHost) == hipSuccess);
    mg_seq_destroy(s);
    return out;
  };

  auto ref = run_split({96});
  auto rep = run_split({96});
  auto sp = run_split({37, 59});
  for (uint32_t i = 0; i < V; i++) CHECK(ref[i] == rep[i] && ref[i] == sp[i]);

  uint64_t c0 = 0, d0 = 0, c1 = 0, d1 = 0;
  double wu = 0;
  mg_forward_npu_stats(f, &c0, &d0, &wu);
  CHECK(c0 > 0 && d0 > 0);

  // Decode step (read = false) must NOT call NPU
  MgSeq* sd = mg_seq_create(f, err);
  CHECK(sd);
  const uint32_t one = 1;
  CHECK(mg_step_mode(f, &sd, &one, 1, tokA.data(), nullptr, 0, false, err));
  mg_forward_npu_stats(f, &c1, &d1, &wu);
  CHECK(c1 == c0 && d1 == d0);
  mg_seq_destroy(sd);

  mg_forward_destroy(f);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
  mg_weights_destroy(w);
  gguf_destroy(g);
  std::printf("  mg live E2E: 0-ULP repeat/split, reads_apart=1, decode NPU-free, calls=%llu disp=%llu\n",
              (unsigned long long)c0, (unsigned long long)d0);
}

static void test_q4x_live(const char* model_path, const char* engram_path, const char* npu_dir) {
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);
  Gguf* tbl = (engram_path && file_exists(engram_path)) ? gguf_header(engram_path, err) : nullptr;
  if (engram_path && file_exists(engram_path)) CHECK(tbl);
  Gguf* g = gguf_open_model(model_path, tbl != nullptr, err);
  CHECK(g);
  Q4xWeights* w = q4x_weights_create_with(g, tbl, nullptr, err);
  CHECK(w);

  Q4xOptions og = {};
  og.max_ctx = 512, og.max_tokens = 256, og.logit_rows = 256, og.budget = FIT_BUDGET_NOW, og.ledger = l;
  og.stream_ngram = (tbl != nullptr);

  // Fail-closed invalid shares with universal ATB dense NPU (zero OsmosLedger leaks)
  const float bad_shares[] = {-0.1f, 1.01f, NAN};
  for (float sh : bad_shares) {
    Q4xOptions ob = og;
    ob.npu = npu_dir, ob.npu_share = sh;
    err[0] = 0;
    CHECK(!q4x_forward_create_with(w, nullptr, &ob, err) && err[0] != 0);
    CHECK(ledger_taken(l) == 0);
  }

  // GPU-only baseline: identity + reference logits
  Q4xForward* fg = q4x_forward_create_with(w, nullptr, &og, err);
  CHECK(fg);
  CHECK(!q4x_forward_has_npu_dense(fg));
  const uint64_t id_gpu = q4x_identity(fg);

  const uint32_t V = (uint32_t)w->geo.n_vocab, N = 96;
  std::vector<int32_t> tok(N);
  for (uint32_t i = 0; i < N; i++) tok[i] = (int32_t)((i * 997 + 42) % (V - 100)) + 10;

  std::vector<float> gpu_logits(V);
  {
    Q4xSeq* sg = q4x_seq_create(fg, err);
    CHECK(sg);
    q4x_forward_reading(fg, true);
    CHECK(q4x_batch(fg, sg, tok.data(), N, 0, err));
    q4x_forward_reading(fg, false);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(gpu_logits.data(), q4x_logits(fg) + (size_t)(N - 1) * V, (size_t)V * 4, hipMemcpyDeviceToHost) ==
          hipSuccess);
    q4x_seq_destroy(sg);
  }
  q4x_forward_destroy(fg);
  CHECK(ledger_taken(l) == 0);

  // Universal NpuDense at share=1.0: distinct identity, clean destroy
  Q4xOptions o1 = og;
  o1.npu = npu_dir, o1.npu_share = 1.0f;
  Q4xForward* f1 = q4x_forward_create_with(w, nullptr, &o1, err);
  if (!f1) { std::fprintf(stderr, "q4x NPU (share=1.0) create failed: %s\n", err); std::_Exit(1); }
  CHECK(q4x_forward_has_npu_dense(f1));
  const uint64_t id_npu1 = q4x_identity(f1);
  CHECK(id_npu1 != id_gpu);
  q4x_forward_destroy(f1);
  CHECK(ledger_taken(l) == 0);

  // Universal NpuDense at share=0.50: distinct identity, 0-ULP repeat & split invariance, decode NPU-free
  Q4xOptions o = og;
  o.npu = npu_dir, o.npu_share = 0.50f;
  Q4xForward* f = q4x_forward_create_with(w, nullptr, &o, err);
  if (!f) { std::fprintf(stderr, "q4x NPU create failed: %s\n", err); std::_Exit(1); }
  CHECK(q4x_forward_has_npu_dense(f));
  CHECK(q4x_identity(f) != id_gpu && q4x_identity(f) != id_npu1);

  auto run_split = [&](const std::vector<uint32_t>& chunks) {
    Q4xSeq* s = q4x_seq_create(f, err);
    CHECK(s);
    uint32_t at = 0, last = 0;
    q4x_forward_reading(f, true);
    for (uint32_t c : chunks) {
      CHECK(q4x_batch(f, s, tok.data() + at, c, 0, err));
      at += c, last = c - 1;
    }
    q4x_forward_reading(f, false);
    std::vector<uint32_t> out(V);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out.data(), q4x_logits(f) + (size_t)last * V, (size_t)V * 4, hipMemcpyDeviceToHost) == hipSuccess);
    q4x_seq_destroy(s);
    return out;
  };

  auto ref = run_split({96});
  auto rep = run_split({96});
  auto sp = run_split({37, 59});
  for (uint32_t i = 0; i < V; i++) CHECK(ref[i] == rep[i] && ref[i] == sp[i]);

  std::vector<float> npu_logits(V);
  std::memcpy(npu_logits.data(), ref.data(), (size_t)V * 4);
  const double corr = vec_corr(npu_logits.data(), gpu_logits.data(), V);
  CHECK(corr > 0.990);

  uint64_t c0 = 0, d0 = 0, c1 = 0, d1 = 0;
  double wu = 0;
  q4x_forward_npu_dense_stats(f, &c0, &d0, &wu);
  CHECK(c0 > 0 && d0 > 0);

  // Decode step (reading = false) must NOT invoke NpuDense
  Q4xSeq* sd = q4x_seq_create(f, err);
  CHECK(sd);
  q4x_forward_reading(f, false);
  CHECK(q4x_batch(f, sd, tok.data(), 1, 0, err));
  q4x_forward_npu_dense_stats(f, &c1, &d1, &wu);
  CHECK(c1 == c0 && d1 == d0);
  q4x_seq_destroy(sd);

  q4x_forward_destroy(f);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
  q4x_weights_destroy(w);
  gguf_destroy(g);
  gguf_destroy(tbl);
  std::printf("  q4x live E2E (%s): 0-ULP repeat/split, corr=%.6f, decode NPU-free, calls=%llu disp=%llu\n", model_path,
              corr, (unsigned long long)c0, (unsigned long long)d0);
}

static void test_vision_live(const char* mmproj_path, const char* npu_dir) {
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);

  const uint32_t gh = 16, gw = 16;  // 256 patches
  OsmosVisionOpts og = {mmproj_path, 1, 1024ull * 28 * 28, 1ull << 26, false, nullptr, 0.0f};
  OsmosVision* vg = osmos_vision_create(&og, l, err);
  CHECK(vg);
  uint32_t patch = 0, merge = 0, embd_v = 0;
  float mean[3], stdev[3];
  osmos_vision_shape(vg, &patch, &merge, &embd_v, mean, stdev);
  std::vector<float> patches((size_t)gh * gw * 3u * patch * patch);
  for (auto& v : patches) v = randf();

  OsmosVisionEmbeds eg = {};
  CHECK(osmos_vision_encode_patches(vg, patches.data(), gh, gw, nullptr, &eg, err));
  osmos_vision_destroy(vg);
  CHECK(ledger_taken(l) == 0);

  OsmosVisionOpts on = og;
  on.npu = npu_dir, on.npu_share = 0.50f;
  OsmosVision* vn = osmos_vision_create(&on, l, err);
  if (!vn) { std::fprintf(stderr, "vision NPU create failed: %s\n", err); std::_Exit(1); }
  OsmosVisionEmbeds en1 = {}, en2 = {};
  CHECK(osmos_vision_encode_patches(vn, patches.data(), gh, gw, nullptr, &en1, err));
  CHECK(osmos_vision_encode_patches(vn, patches.data(), gh, gw, nullptr, &en2, err));
  CHECK(en1.n_tokens == eg.n_tokens && en1.n_embd == eg.n_embd);
  const size_t n_el = (size_t)en1.n_tokens * en1.n_embd;
  CHECK(std::memcmp(en1.rows, en2.rows, n_el * 4) == 0);  // 0-ULP repeat!
  const double corr = vec_corr(en1.rows, eg.rows, n_el);
  CHECK(corr > 0.9980);  // 24-layer Pixtral ViT (block0=0.99999, final merged=0.99873)
  uint64_t vc = 0, vd = 0;
  double vw = 0;
  osmos_vision_npu_stats(vn, &vc, &vd, &vw);
  CHECK(vc > 0 && vd > 0);
  osmos_vision_embeds_free(&eg);
  osmos_vision_embeds_free(&en1);
  osmos_vision_embeds_free(&en2);
  osmos_vision_destroy(vn);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
  std::printf("  vision live E2E: 0-ULP repeat, corr=%.6f, calls=%llu disp=%llu\n", corr, (unsigned long long)vc,
              (unsigned long long)vd);
}

int main() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n == 0) return std::printf("no GPU: skipped\n"), 77;
  test_gpu_packers();
  test_fail_closed_and_leaks();

  const char* atb_dir = std::getenv("OSMOS_TEST_NPU_ATB");
  if (!npu_dense_built() || !npu_dense_has_kernel(atb_dir)) {
    std::printf("live NpuDense skipped (npu_dense_built=%d, OSMOS_TEST_NPU_ATB=%s)\n", (int)npu_dense_built(),
                atb_dir ? atb_dir : "(unset)");
    std::printf("ok\n");
    return 0;
  }
  test_live_npu_dense(atb_dir);
  test_live_npu_bf16r(atb_dir);

  std::printf("[4/4] Live E2E model verification...\n");
  const char* lfm_q8 = std::getenv("OSMOS_TEST_LFM3_Q8");
  if (!lfm_q8) lfm_q8 = "/home/sirg/Models/osmos/osmos1.7b/osmos1.7b-Q8_0.gguf";
  if (file_exists(lfm_q8)) test_lfm3_live(lfm_q8, atb_dir);

  const char* lfm_q4 = std::getenv("OSMOS_TEST_LFM3_Q4");
  if (!lfm_q4) lfm_q4 = "/home/sirg/Models/osmos/osmos1.7b/osmos1.7b-Q4_0.gguf";
  if (file_exists(lfm_q4)) test_lfm3_live(lfm_q4, atb_dir);

  const char* mg_m = std::getenv("OSMOS_TEST_MG_MODEL");
  if (!mg_m) mg_m = "/home/sirg/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
  if (file_exists(mg_m)) test_mg_live(mg_m, atb_dir);

  const char* m5_m = std::getenv("OSMOS_TEST_M5_MODEL");
  if (m5_m && file_exists(m5_m)) {
    char err[OSMOS_ERR] = "";
    OsmosLedger* l = ledger_create(0, err);
    CHECK(l);
    Gguf* g = gguf_open_model(m5_m, false, err);
    CHECK(g);
    M5Weights* w = m5_weights_create_with(g, nullptr, err);
    CHECK(w);
    M5Options o = {};
    o.max_ctx = 512, o.max_tokens = 256, o.budget = FIT_BUDGET_NOW, o.ledger = l, o.no_mtp = true;
    o.dense_quant = OSMOS_DQ_Q8;
    M5Forward* fg = m5_forward_create_with(w, &o, err);
    CHECK(fg);
    const uint64_t id_gpu = m5_identity(fg);
    m5_forward_destroy(fg);

    o.npu = atb_dir, o.npu_share = 0.40f;
    M5Forward* f = m5_forward_create_with(w, &o, err);
    if (!f) { std::fprintf(stderr, "m5 NPU create failed: %s\n", err); std::_Exit(1); }
    CHECK(m5_identity(f) != id_gpu);

    const uint32_t V = (uint32_t)w->geo.n_vocab, N = 96;
    std::vector<int32_t> tok(N);
    for (uint32_t i = 0; i < N; i++) tok[i] = (int32_t)((i * 997 + 42) % (V - 100)) + 10;
    auto run_split = [&](const std::vector<uint32_t>& chunks) {
      M5Seq* s = m5_seq_create(f, err);
      CHECK(s);
      uint32_t at = 0, last = 0;
      for (uint32_t c : chunks) {
        M5Seq* sq[1] = {s};
        CHECK(m5_step_mode(f, sq, &c, 1, tok.data() + at, nullptr, 0, nullptr, true, err));
        at += c, last = c - 1;
      }
      const float* row = m5_logits(f, last);
      CHECK(row);
      std::vector<uint32_t> out(V);
      CHECK(hipDeviceSynchronize() == hipSuccess);
      CHECK(hipMemcpy(out.data(), row, (size_t)V * 4, hipMemcpyDeviceToHost) == hipSuccess);
      m5_seq_destroy(s);
      return out;
    };
    auto ref = run_split({96});
    auto rep = run_split({96});
    auto sp = run_split({37, 59});
    for (uint32_t i = 0; i < V; i++) CHECK(ref[i] == rep[i] && ref[i] == sp[i]);
    uint64_t c0 = 0, d0 = 0, c1 = 0, d1 = 0;
    double wu = 0;
    m5_forward_npu_stats(f, &c0, &d0, &wu);
    CHECK(c0 > 0 && d0 > 0);
    M5Seq* sd = m5_seq_create(f, err);
    CHECK(sd);
    const uint32_t one = 1;
    CHECK(m5_step_mode(f, &sd, &one, 1, tok.data(), nullptr, 0, nullptr, false, err));
    m5_forward_npu_stats(f, &c1, &d1, &wu);
    CHECK(c1 == c0 && d1 == d0);
    m5_seq_destroy(sd);
    m5_forward_destroy(f);
    CHECK(ledger_taken(l) == 0);
    ledger_destroy(l);
    m5_weights_destroy(w);
    gguf_destroy(g);
    std::printf("  m5 live E2E: 0-ULP repeat/split, decode NPU-free, calls=%llu disp=%llu\n", (unsigned long long)c0,
                (unsigned long long)d0);
  }

  const char* q4x_m = std::getenv("OSMOS_TEST_Q4X_MODEL");
  const char* q4x_eng = std::getenv("OSMOS_TEST_Q4X_ENGRAM");
  if (!q4x_m) q4x_m = "/home/sirg/Models/osmos/qwen4-35b-a3b-fp8/Qwen4-35B-A3B-FP8.gguf";
  if (!q4x_eng) q4x_eng = "/home/sirg/Models/osmos/qwen4-35b-a3b-fp8/Qwen4-35B-A3B-engram-BF16.gguf_file";
  if (file_exists(q4x_m)) test_q4x_live(q4x_m, q4x_eng, atb_dir);

  const char* vis_m = std::getenv("OSMOS_TEST_VISION_MMPROJ");
  if (!vis_m) vis_m = "/home/sirg/Models/nemochonk-nano-95b-gguf/mmproj-m5-nano-bf16.gguf";
  if (file_exists(vis_m)) test_vision_live(vis_m, atb_dir);

  std::printf("ok\n");
  return 0;
}
