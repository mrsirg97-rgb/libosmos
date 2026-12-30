// DS4 boundary safety, input validation, and SCOPE.md regression tests (B2, B4, B5, B6, B8, B9, B11, H3, H5, H7).
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "state_stream.h"

extern "C" {
#include "../../src/ds4/ds4_impl.h"
#include "osmos/ds4/drafter.h"
#include "osmos/ds4/forward.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/model/engram.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include "osmos/model/weights.h"
#include "osmos/run/engine.h"
}
#include "test_model.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static void check_null_guards() {
  char err[OSMOS_ERR] = "";
  int32_t tok = 0;
  uint64_t a = 99, b = 99, c = 99, n[2] = {99, 99}, ns[2] = {99, 99};
  // H7: NULL forward accessors must not crash
  forward_probe(nullptr, nullptr, nullptr);
  CHECK(forward_stream(nullptr) == nullptr);
  CHECK(forward_logits(nullptr) == nullptr);
  forward_guesses(nullptr, &a, &b, &c);
  CHECK(a == 0 && b == 0 && c == 0);
  forward_waits(nullptr, n, ns);
  CHECK(n[0] == 0 && n[1] == 0 && ns[0] == 0 && ns[1] == 0);
  forward_npu_stats(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  CHECK(forward_recur_line(nullptr) != nullptr && forward_recur_line(nullptr)[0] == 0);
  // B9: NULL forward in forward_batch
  CHECK(!forward_batch(nullptr, nullptr, &tok, 1, err) && err[0]);
  std::printf("  H7/B9 NULL forward guards: ok\n");
}

static void check_geometry_bounds() {
  // B2: synthetic Weights violating each of the 6 geometry upper bounds must fail immediately at entry
  Weights w{};
  w.geo.n_layers = 1;
  w.geo.n_embd = 64;
  w.geo.n_vocab = 128;
  w.geo.hc = 4;
  w.geo.n_experts = 16;
  w.geo.n_used = 4;
  w.geo.window = 64;
  w.geo.ix_topk = 64;
  w.geo.o_groups = 4;
  w.geo.head_dim = 64;
  w.geo.n_heads = 4;
  w.geo.q_lora = 32;
  w.geo.o_lora = 32;
  w.geo.expert_ff = 64;
  w.n_files = 0;

  struct Case {
    const char* name;
    void (*mut)(Geometry*);
  } cases[] = {
      {"hc > OPS_MAX_HC", [](Geometry* g) { g->hc = OPS_MAX_HC + 1; }},
      {"n_experts > OPS_MAX_EXPERTS", [](Geometry* g) { g->n_experts = OPS_MAX_EXPERTS + 1; }},
      {"n_used > OPS_MAX_TOPK", [](Geometry* g) { g->n_used = OPS_MAX_TOPK + 1; }},
      {"window > OPS_MAX_WINDOW", [](Geometry* g) { g->window = OPS_MAX_WINDOW + 1; }},
      {"ix_topk > OPS_MAX_SELECT", [](Geometry* g) { g->ix_topk = OPS_MAX_SELECT + 1; }},
      {"o_groups > FWD_MAX_GROUPS", [](Geometry* g) { g->o_groups = 65; }},
  };
  for (const auto& cs : cases) {
    Weights bad = w;
    cs.mut(&bad.geo);
    ForwardOptions o{};
    o.n_layers = 1, o.max_ctx = 128, o.max_tokens = 16;
    char err[OSMOS_ERR] = "";
    CHECK(!forward_create_with(&bad, &o, err));
    CHECK(std::strstr(err, "bound") || std::strstr(err, "limit") || std::strstr(err, "geometry") ||
          std::strstr(err, "exceeds"));
  }
  std::printf("  B2 geometry upper-bound refusals (6/6): ok\n");
}

static uint32_t fbits_u32(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}

static void check_v0392_dot4_and_batching() {
  // 1. ops_index_score_dot4 + ops_index_score_dot4_runs (<1,1> and <8,4,8u>) 0-ULP vs ops_index_score_fp4_paged
  //    exercising both fast dp4a/v_dot4 path AND forced __noinline__ dot4_fallback_row (spread > 9).
  constexpr uint32_t H = 32, HD = 128, NR = 4, NKEYS = 512, STRIDE = 512;
  const uint64_t krb = kv_row_bytes(KV_FP4_POW2, HD);
  std::vector<float> hkf((size_t)NKEYS * HD);
  for (size_t i = 0; i < hkf.size(); i++) {
    uint32_t s = (uint32_t)i * 1664525u + 1013904223u;
    hkf[i] = ((int32_t)((s >> 8) & 0xFFFFu) - 32768) / 32768.0f;
  }
  // Force wide exponent spread on row 7 so dot4_fallback_row triggers deterministically
  hkf[7 * HD + 0] = 64.0f;
  hkf[7 * HD + 32] = 0.000244140625f;  // 2^-12 -> spread 18 > kDSpread(9)
  float *dkf = nullptr;
  uint8_t *dk = nullptr;
  CHECK(hipMalloc(&dkf, hkf.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dk, (size_t)NKEYS * krb) == hipSuccess);
  CHECK(hipMemcpy(dkf, hkf.data(), hkf.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(ops_fp4_round(dkf, (uint64_t)NKEYS * HD, KV_FP4_POW2_BLOCK, false, dk, HD, nullptr));
  CHECK(hipFree(dkf) == hipSuccess);

  for (uint32_t nt : {1u, 4u}) {
    std::vector<float> hq((size_t)NR * nt * H * HD), hw((size_t)NR * nt * H);
    std::vector<int32_t> hpos((size_t)NR * nt);
    for (size_t i = 0; i < hq.size(); i++) {
      uint32_t s = (uint32_t)i * 22695477u + 1u;
      hq[i] = ((int32_t)((s >> 8) & 0xFFFFu) - 32768) / 32768.0f;
    }
    // Inject extreme spread in run 0 token 0 head 0 to force fallback path
    hq[0] = 1024.0f;
    hq[32] = 0.0009765625f;
    for (size_t i = 0; i < hw.size(); i++) hw[i] = 0.03f * (float)((i % 7) + 1);
    for (uint32_t r = 0; r < NR; r++)
      for (uint32_t t = 0; t < nt; t++) hpos[r * nt + t] = (int32_t)(NKEYS - nt + t);

    float *dq = nullptr, *dw = nullptr, *dsc_ref = nullptr, *dsc_got = nullptr;
    int32_t *dpos = nullptr;
    uint32_t *dfall = nullptr;
    CHECK(hipMalloc(&dq, hq.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&dw, hw.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&dpos, hpos.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&dsc_ref, (size_t)NR * nt * STRIDE * 4) == hipSuccess);
    CHECK(hipMalloc(&dsc_got, (size_t)NR * nt * STRIDE * 4) == hipSuccess);
    CHECK(hipMalloc(&dfall, 4) == hipSuccess);
    CHECK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dw, hw.data(), hw.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dpos, hpos.data(), hpos.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(ops_fp4_round(dq, (uint64_t)NR * nt * H * HD, KV_FP4_POW2_BLOCK, false, nullptr, 0, nullptr));
    CHECK(hipMemset(dsc_ref, 0, (size_t)NR * nt * STRIDE * 4) == hipSuccess);
    CHECK(hipMemset(dsc_got, 0, (size_t)NR * nt * STRIDE * 4) == hipSuccess);
    CHECK(hipMemset(dfall, 0, 4) == hipSuccess);

    OpsIndexRun ir[NR] = {};
    for (uint32_t r = 0; r < NR; r++) {
      const float *qr = dq + (size_t)r * nt * H * HD;
      const float *wr = dw + (size_t)r * nt * H;
      const int32_t *pr = dpos + (size_t)r * nt;
      float *sr = dsc_ref + (size_t)r * nt * STRIDE;
      float *sg = dsc_got + (size_t)r * nt * STRIDE;
      CHECK(ops_index_score_fp4_paged(qr, dk, wr, pr, 1, NKEYS, H, HD, nt, sr, STRIDE, nullptr, nullptr, 0, nullptr));
      ir[r] = {qr, dk, wr, pr, nullptr, nullptr, sg, nt, NKEYS, nullptr, 0};
    }
    CHECK(ops_index_score_dot4_runs(ir, NR, 1, H, HD, STRIDE, dfall, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    uint32_t hfall = 0;
    CHECK(hipMemcpy(&hfall, dfall, 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hfall > 0);  // proves __noinline__ dot4_fallback_row actually executed!
    std::vector<float> sref((size_t)NR * nt * STRIDE), sgot((size_t)NR * nt * STRIDE);
    CHECK(hipMemcpy(sref.data(), dsc_ref, sref.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(sgot.data(), dsc_got, sgot.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (size_t i = 0; i < sref.size(); i++) CHECK(fbits_u32(sref[i]) == fbits_u32(sgot[i]));
    CHECK(hipFree(dq) == hipSuccess && hipFree(dw) == hipSuccess && hipFree(dpos) == hipSuccess);
    CHECK(hipFree(dsc_ref) == hipSuccess && hipFree(dsc_got) == hipSuccess && hipFree(dfall) == hipSuccess);
  }
  CHECK(hipFree(dk) == hipSuccess);

  // 2. fwd_mat_group's NULL guard (its bits: check_mat_group)
  CHECK(!fwd_mat_group(nullptr, nullptr, 0, 0, nullptr, 0, 0, false));
  std::printf("  v0.39.2 dot4_fallback_row (<1,1> & <8,4,8u>) 0-ULP + fwd_mat_group guard: ok\n");
}

// fwd_mat_group == each projection alone (fwd_mat_ready), bit for bit: q_a, kv, comp_kv, comp_gate, ix_proj's shapes over
// type mixes that take every route (mm_batch, mm_run2, mv_slabs, mv_strided), x16 written before or not
static void check_mat_group() {
  constexpr uint32_t D = 4096, N = 130, M = 5;
  const uint32_t rows[M] = {1024, 512, 512, 512, 64};
  const uint32_t mixes[][M] = {
      {QUANT_Q5_KR, QUANT_Q5_KR, QTYPE_BF16, QTYPE_BF16, QTYPE_BF16},
      {QTYPE_Q8_0, QTYPE_Q8_0, QTYPE_Q8_0, QTYPE_Q8_0, QTYPE_BF16},
      {QUANT_Q5_KR, QTYPE_Q8_0, QTYPE_BF16, QUANT_Q5_KR, QTYPE_BF16},
      {QTYPE_BF16, QTYPE_BF16, QTYPE_BF16, QTYPE_BF16, QTYPE_BF16}};
  uint32_t seed = 392u;
  const auto random = [&](size_t n, float k) {
    std::vector<float> h(n);
    for (float& v : h) {
      seed = seed * 1664525u + 1013904223u;
      v = ((int32_t)((seed >> 8) & 0xFFFFu) - 32768) / 32768.0f * k;
    }
    return h;
  };
  const auto down = [](const float* p, size_t n) {
    std::vector<uint32_t> h(n);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(h.data(), p, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
    return h;
  };
  const std::vector<float> hx = random((size_t)N * D, 0.35f);
  float *x = nullptr, *wf = nullptr;
  int32_t* ovf = nullptr;
  void* x16 = nullptr;
  CHECK(hipMalloc(&x, hx.size() * 4) == hipSuccess && hipMalloc(&wf, (size_t)rows[0] * D * 4) == hipSuccess);
  CHECK(hipMalloc(&ovf, 4) == hipSuccess && hipMemset(ovf, 0, 4) == hipSuccess);
  CHECK(hipMalloc(&x16, (size_t)(N + MM_TILE) * D * 2) == hipSuccess);
  CHECK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  uint32_t cases = 0;
  for (const auto& mix : mixes) {
    GgufTensor t[M] = {};
    Gguf g = {};
    g.tensors = t, g.n_tensors = M;
    Weights w = {};
    w.model = &g;
    uint32_t types[M];
    Forward f = {};
    f.w = &w, f.ttype = types, f.ovf_dev = ovf, f.max_tokens = N, f.b.x16 = (decltype(f.b.x16))x16;
    Ds4MatSpec specs[M];
    float* ref[M];
    void* wt[M];
    for (uint32_t i = 0; i < M; i++) {
      const size_t values = (size_t)rows[i] * D;
      types[i] = mix[i], t[i].type = mix[i] & 0xFFu;
      const std::vector<float> hw = random(values, 0.05f);
      CHECK(hipMalloc(&wt[i], values * 2) == hipSuccess);
      if (mix[i] == QTYPE_BF16) {
        std::vector<uint16_t> b(values);
        for (size_t j = 0; j < values; j++) b[j] = (uint16_t)(fbits_u32(hw[j]) >> 16);
        CHECK(hipMemcpy(wt[i], b.data(), values * 2, hipMemcpyHostToDevice) == hipSuccess);
      } else {
        CHECK(hipMemcpy(wf, hw.data(), values * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(mix[i] == QTYPE_Q8_0 ? quant_pack_q8_0(QTYPE_F32, wf, rows[i], D, wt[i], nullptr)
                                   : quant_pack_q5kr(QTYPE_F32, wf, rows[i], D, nullptr, wt[i], nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
      }
      float* y = nullptr;
      CHECK(hipMalloc(&ref[i], (size_t)N * rows[i] * 4) == hipSuccess && hipMalloc(&y, (size_t)N * rows[i] * 4) == hipSuccess);
      specs[i] = (Ds4MatSpec){&t[i], wt[i], rows[i], y, rows[i]};
    }
    for (uint32_t count = 2; count <= M; count++)
      for (uint32_t n : {1u, 2u, 7u, 8u, 9u, 16u, 17u, 33u, 64u, 65u, N})
        for (bool ready : {false, true}) {
          for (uint32_t i = 0; i < count; i++) {
            CHECK(fwd_mat_ready(&f, &t[i], wt[i], rows[i], D, x, D, n, ref[i], rows[i], false));
            CHECK(hipMemset(specs[i].y, 0x5A, (size_t)n * rows[i] * 4) == hipSuccess);
          }
          CHECK(ready ? mm_x16_whole(x, D, n, D, x16, ovf, nullptr)
                      : hipMemset(x16, 0x11, (size_t)N * D * 2) == hipSuccess);
          CHECK(fwd_mat_group(&f, specs, count, D, x, D, n, ready));
          for (uint32_t i = 0; i < count; i++)
            CHECK(down(ref[i], (size_t)n * rows[i]) == down(specs[i].y, (size_t)n * rows[i]));
          cases++;
        }
    for (uint32_t i = 0; i < M; i++)
      CHECK(hipFree(wt[i]) == hipSuccess && hipFree(ref[i]) == hipSuccess && hipFree(specs[i].y) == hipSuccess);
  }
  int32_t over = -1;
  CHECK(hipMemcpy(&over, ovf, 4, hipMemcpyDeviceToHost) == hipSuccess && over == 0);

  // W4A4 m = 5 (> W4A4_JOINT_MAX = 4): fwd_mat_group chunks into groups of 4 + 1, 0-ULP vs fwd_mat_ready
  {
    GgufTensor t[M] = {};
    Gguf g = {};
    g.tensors = t, g.n_tensors = M;
    Weights w = {};
    w.model = &g;
    uint32_t types[M];
    uint8_t* w4q = nullptr;
    float* w4sx = nullptr;
    CHECK(hipMalloc(&w4q, w4a4_act_q_bytes(N, D)) == hipSuccess);
    CHECK(hipMalloc(&w4sx, w4a4_act_sx_bytes(N, D)) == hipSuccess);
    Forward f = {};
    f.w = &w, f.ttype = types, f.ovf_dev = ovf, f.max_tokens = N, f.w4_x_q = w4q, f.w4_x_sx = w4sx;
    Ds4MatSpec specs[M];
    float* ref[M];
    void* wt[M];
    for (uint32_t i = 0; i < M; i++) {
      types[i] = DS4_TYPE_W4A4;
      const std::vector<float> hw = random((size_t)rows[i] * D, 0.05f);
      std::vector<uint16_t> hb(hw.size());
      for (size_t j = 0; j < hw.size(); j++) hb[j] = (uint16_t)(fbits_u32(hw[j]) >> 16);
      CHECK(hipMemcpy(wf, hb.data(), hb.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&wt[i], w4a4_mat_bytes(rows[i], D)) == hipSuccess);
      CHECK(w4a4_repack(QTYPE_BF16, wf, rows[i], D, wt[i], nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      float* y = nullptr;
      CHECK(hipMalloc(&ref[i], (size_t)N * rows[i] * 4) == hipSuccess && hipMalloc(&y, (size_t)N * rows[i] * 4) == hipSuccess);
      specs[i] = (Ds4MatSpec){&t[i], wt[i], rows[i], y, rows[i]};
    }
    for (uint32_t n : {1u, 8u, 33u}) {
      for (uint32_t i = 0; i < M; i++) {
        CHECK(fwd_mat_ready(&f, &t[i], wt[i], rows[i], D, x, D, n, ref[i], rows[i], false));
        CHECK(hipMemset(specs[i].y, 0x5A, (size_t)n * rows[i] * 4) == hipSuccess);
      }
      CHECK(fwd_mat_group(&f, specs, M, D, x, D, n, false));
      for (uint32_t i = 0; i < M; i++)
        CHECK(down(ref[i], (size_t)n * rows[i]) == down(specs[i].y, (size_t)n * rows[i]));
      cases++;
    }
    for (uint32_t i = 0; i < M; i++)
      CHECK(hipFree(wt[i]) == hipSuccess && hipFree(ref[i]) == hipSuccess && hipFree(specs[i].y) == hipSuccess);
    CHECK(hipFree(w4q) == hipSuccess && hipFree(w4sx) == hipSuccess);
  }

  // ds4_stage_seq_vram_bytes scales monotonically with layer count and drafter presence
  {
    Geometry geo = {};
    geo.head_dim = 576, geo.window = 2048;
    for (int l = 0; l < 40; l++) geo.kv_source[l] = (l % 2 == 0), geo.compress[l] = (l % 2 == 0) ? 4 : 0;
    Forward st = {};
    st.g = &geo, st.max_ctx = 32768, st.step = 1024, st.slots = 3072, st.n_layers = 40, st.n_rings = 40;
    st.layer_lo = 0, st.layer_hi = 20, st.is_primary = true;
    const uint64_t b20 = ds4_stage_seq_vram_bytes(&st);
    st.layer_hi = 40;
    const uint64_t b40 = ds4_stage_seq_vram_bytes(&st);
    st.drafter = (Drafter*)1;
    const uint64_t b40_d = ds4_stage_seq_vram_bytes(&st);
    CHECK(b20 > 0 && b40 > b20 && b40_d > b40);
  }

  CHECK(hipFree(x) == hipSuccess && hipFree(wf) == hipSuccess && hipFree(ovf) == hipSuccess && hipFree(x16) == hipSuccess);
  std::printf("  fwd_mat_group == each projection alone (+ W4A4 m=5 chunking & seq VRAM sizing), %u cases: 0-ULP\n", cases);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_ds4_safety_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_ds4_safety_gpu] skipped: no GPU\n");
    return 77;
  }
  check_null_guards();
  check_geometry_bounds();
  check_v0392_dot4_and_batching();
  check_mat_group();

  char path[512];
  const TestModel which = test_model(path, sizeof path);
  if (which == TestModel::kNone) {
    std::printf("[test_ds4_safety_gpu] model-backed checks skipped: no DS4 model\n");
    return 0;
  }
  Gguf *g = nullptr, *eg = nullptr;
  Weights* w = test_weights(path, which, &g, &eg);
  CHECK(w);
  char err[OSMOS_ERR] = "";

  // B11: prompt_split = true with path == NULL must be refused
  {
    ForwardOptions o{};
    o.n_layers = 1, o.max_ctx = 512, o.max_tokens = 32;
    o.recur.prompt_split = true;
    osmos_clear(err);
    CHECK(!forward_create_with(w, &o, err) && std::strstr(err, "recur"));
    std::printf("  B11 orphan recur.prompt_split refused: %s\n", err);
  }

  // H5: negative / NaN npu_share through Osmos engine must fail with share error, not default to OSMOS_NPU_SHARE_DS
  {
    const std::string egp = test_engram_path(path, which);
    OsmosFiles files = {path, egp.empty() ? nullptr : egp.c_str(), nullptr, nullptr};
    OsmosModel* m = osmos_open(&files, err);
    CHECK(m);
    for (float bad_share : {-0.25f, (float) NAN}) {
      OsmosOptions o{};
      o.max_ctx = 512, o.max_tokens = 32, o.budget = 0, o.no_guess = true;
      o.npu = "/nonexistent_npu_dir", o.npu_share = bad_share;
      osmos_clear(err);
      CHECK(!osmos_create(m, &o, err) && std::strstr(err, "share"));
    }
    osmos_close(m);
    std::printf("  H5 negative/NaN npu_share refused cleanly: ok\n");
  }

  // B4: partial forward (n_layers = 4 <= cand_source = 20) where a compressed layer before cand_source exceeds
  // cand_block * cand_blocks must NOT fail select_rows
  {
    Weights w_sub = *w;
    w_sub.geo.cand_block = 4;
    w_sub.geo.cand_blocks = 1;
    ForwardOptions o{};
    o.n_layers = 4, o.max_ctx = 64, o.max_tokens = 32, o.no_guess = true;
    osmos_clear(err);
    Forward* f = forward_create_with(&w_sub, &o, err);
    CHECK(f);
    Seq* s = seq_create(f, err);
    CHECK(s);
    std::vector<Seq*> ss(16, s);
    std::vector<int32_t> toks(16, 100);
    osmos_clear(err);
    // 16 tokens at ratio 2 -> 8 compressed rows -> 2 blocks > cand_blocks (1), while cand_source (20) >= n_layers (4)
    CHECK(forward_batch(f, ss.data(), toks.data(), 16, err));
    seq_destroy(s);
    forward_destroy(f);
    std::printf("  B4 partial forward select_rows (n_layers <= cand_source): ok\n");
  }

  // B5 + B9 + H3 on a tiny 1-layer forward (kv_tokens = 512 -> 1 page)
  {
    ForwardOptions o{};
    o.n_layers = 1, o.max_ctx = 1024, o.max_tokens = 32, o.no_guess = true, o.kv_tokens = 512;
    osmos_clear(err);
    Forward* f = forward_create_with(w, &o, err);
    CHECK(f);
    Seq* s = seq_create(f, err);
    CHECK(s);
    int32_t tok = 100;
    // B9: NULL seqs / NULL tokens / n == 0 / n > max_tokens must fail cleanly
    CHECK(!forward_batch(f, nullptr, &tok, 1, err));
    CHECK(!forward_batch(f, &s, nullptr, 1, err));
    CHECK(!forward_batch(f, &s, &tok, 0, err));
    CHECK(!forward_batch(f, &s, &tok, 33, err));
    std::printf("  B9 forward_batch invalid args refused: ok\n");

    // Step 1 token, save state & mark, test H3 cross-field header tamper
    CHECK(forward_step(f, s, tok, err));
    std::vector<uint8_t> st(seq_state_bytes(s));
    CHECK(save_buf(seq_save_to, s, st.data(), st.size(), err));
    std::vector<uint8_t> mk(seq_mark_bytes(s));
    CHECK(seq_mark_save(s, mk.data(), mk.size(), err));
    // Header layout: magic(0), version(4), identity(8), pos(16), prompt_end(20), dec_from(24), n_last(28)
    auto tamper_state = [&](size_t off, int32_t val) {
      std::vector<uint8_t> bad = st;
      std::memcpy(bad.data() + off, &val, 4);
      const uint64_t sum = state_parts_hash(bad.data(), bad.size() - 8);
      std::memcpy(bad.data() + bad.size() - 8, &sum, 8);
      osmos_clear(err);
      CHECK(!load_buf(seq_load_from, s, bad.data(), bad.size(), err));
    };
    tamper_state(24, 2);  // dec_from > pos (1)
    tamper_state(28, 2);  // n_last > pos (1)
    CHECK(load_buf(seq_load_from, s, st.data(), st.size(), err));
    auto tamper_mark = [&](size_t off, int32_t val) {
      std::vector<uint8_t> bad = mk;
      std::memcpy(bad.data() + off, &val, 4);
      osmos_clear(err);
      CHECK(!seq_mark_load(s, bad.data(), bad.size(), err));  // raw tamper: checksum mismatch
      const uint64_t sum = state_parts_hash(bad.data(), bad.size() - 8);
      std::memcpy(bad.data() + bad.size() - 8, &sum, 8);
      osmos_clear(err);
      CHECK(!seq_mark_load(s, bad.data(), bad.size(), err));  // checksum-updated tamper: header check
    };
    tamper_mark(24, 2);  // dec_from > pos
    tamper_mark(28, 2);  // n_last > pos
    tamper_mark(32 + (ENGRAM_MAX_NGRAM + SEQ_MAX_BACK) * 4, 1);  // has_dring == 1 on forward without drafter
    // pos == 0 with has_dring == 1 (offset: 32 + 24*4 = 128)
    {
      CHECK(seq_reset(s, err));
      std::vector<uint8_t> mk0(seq_mark_bytes(s));
      CHECK(seq_mark_save(s, mk0.data(), mk0.size(), err));
      uint32_t one = 1;
      std::memcpy(mk0.data() + 32 + (ENGRAM_MAX_NGRAM + SEQ_MAX_BACK) * 4, &one, 4);
      const uint64_t sum = state_parts_hash(mk0.data(), mk0.size() - 8);
      std::memcpy(mk0.data() + mk0.size() - 8, &sum, 8);
      osmos_clear(err);
      CHECK(!seq_mark_load(s, mk0.data(), mk0.size(), err));
    }
    std::printf("  H3 cross-field state/mark header + checksum tampering refused: ok\n");

    // B5: fill the 1-page pool with seq s2, trigger kv_full, then verify non-KV failures clear forward_kv_full
    Seq* s2 = seq_create(f, err);
    CHECK(s2 && seq_reset(s, err));
    CHECK(forward_step(f, s2, tok, err));  // takes the 1 page
    osmos_clear(err);
    CHECK(!forward_step(f, s, tok, err) && forward_kv_full(f));
    // Now fail forward_batch with NULL args -> kv_full MUST clear!
    CHECK(!forward_batch(f, nullptr, &tok, 1, err) && !forward_kv_full(f));
    // Re-trigger kv_full, then fail seq_load_from with truncated buffer -> kv_full MUST clear!
    CHECK(!forward_step(f, s, tok, err) && forward_kv_full(f));
    CHECK(!load_buf(seq_load_from, s, st.data(), 4, err) && !forward_kv_full(f));
    seq_destroy(s2);
    seq_destroy(s);
    forward_destroy(f);
    std::printf("  B5 stale kv_full cleared on early failures: ok\n");
  }

  // Exact max_tokens preservation (> FWD_MAX_BATCH must not round up to 4096)
  {
    ForwardOptions o{};
    o.n_layers = 1, o.max_ctx = 4096, o.max_tokens = 2500, o.no_guess = true, o.kv_tokens = 512;
    osmos_clear(err);
    Forward* f = forward_create_with(w, &o, err);
    CHECK(f);
    Seq* s = seq_create(f, err);
    CHECK(s);
    std::vector<Seq*> ss(2501, s);
    std::vector<int32_t> toks(2501, 100);
    osmos_clear(err);
    CHECK(!forward_batch(f, ss.data(), toks.data(), 2501, err) && std::strstr(err, "max_tokens"));
    seq_destroy(s);
    forward_destroy(f);
    std::printf("  exact max_tokens=2500 preserved (2501 refused): ok\n");
  }

  // B6 + B8: drafter validation (straddling target layers & mismatched tensor dims)
  const std::string ddir = test_dspark_dir(path, which);
  if (!ddir.empty()) {
    char tmp[] = "/tmp/test_ds4_safety_XXXXXX";
    CHECK(mkdtemp(tmp));
    const std::string tdir = tmp;
    CHECK(symlink((ddir + "/dspark.bin").c_str(), (tdir + "/dspark.bin").c_str()) == 0);
    std::FILE* in = std::fopen((ddir + "/dspark.json").c_str(), "rb");
    CHECK(in);
    std::string body;
    for (int c; (c = std::fgetc(in)) != EOF;) body.push_back((char) c);
    std::fclose(in);
    // B8: target_layers [19, 20, 21] straddles f->dec (20) on a weights copy whose GGUF target list is cleared
    {
      Weights w_notgt = *w;
      std::memset(w_notgt.geo.dspark_target, 0, sizeof w_notgt.geo.dspark_target);
      std::string sbody = body;
      const size_t pos = sbody.find("\"target_layers\"");
      CHECK(pos != std::string::npos);
      const size_t lb = sbody.find('[', pos), rb = sbody.find(']', lb);
      sbody.replace(lb, rb - lb + 1, "[19, 20, 21]");
      std::FILE* out = std::fopen((tdir + "/dspark.json").c_str(), "wb");
      CHECK(out && std::fwrite(sbody.data(), 1, sbody.size(), out) == sbody.size());
      std::fclose(out);
      ForwardOptions o{};
      o.n_layers = w->geo.n_layers, o.max_ctx = 512, o.max_tokens = 32, o.no_guess = true, o.drafter = tdir.c_str();
      osmos_clear(err);
      CHECK(!forward_create_with(&w_notgt, &o, err) && (std::strstr(err, "decoder") || std::strstr(err, "straddl")));
      std::printf("  B8 drafter target layers straddling f->dec refused: %s\n", err);
    }
    // B6: DRAFTER_NOISE >= n_vocab refused at plan time
    {
      Weights w_smallv = *w;
      w_smallv.geo.n_vocab = DRAFTER_NOISE;  // DRAFTER_NOISE out of range [0, n_vocab)
      ForwardOptions o{};
      o.n_layers = w->geo.n_layers, o.max_ctx = 512, o.max_tokens = 32, o.no_guess = true, o.drafter = ddir.c_str();
      osmos_clear(err);
      CHECK(!forward_create_with(&w_smallv, &o, err));
      std::printf("  B6 DRAFTER_NOISE >= n_vocab refused: %s\n", err);
    }
    CHECK(std::system(("rm -rf " + tdir).c_str()) == 0);
  }

  weights_destroy(w);
  gguf_destroy(g);
  gguf_destroy(eg);
  std::printf("[test_ds4_safety_gpu] ok\n");
  return 0;
}
