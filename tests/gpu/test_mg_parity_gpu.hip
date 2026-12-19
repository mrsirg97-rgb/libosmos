// Real-checkpoint GPU parity, KLD (W4A8 vs W4A16, Q4_1/Q8_0 KV vs F16 KV), 0-ULP determinism, rollback,
// state save/load, SWA-wrap mark restore, and throughput smoke test for Muse-Glimmer-1.5-30B-INT4.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

extern "C" {
#include "osmos/err.h"
#include "osmos/mg/forward.h"
#include "osmos/mg/weights.h"
#include "osmos/model/gguf.h"
#include "osmos/text/tokenizer.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static double now_s() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static double kl_div(const float* p_logits, const float* q_logits, uint32_t V) {
  float mp = -INFINITY, mq = -INFINITY;
  for (uint32_t i = 0; i < V; i++) {
    if (p_logits[i] > mp) mp = p_logits[i];
    if (q_logits[i] > mq) mq = q_logits[i];
  }
  double sp = 0.0, sq = 0.0;
  for (uint32_t i = 0; i < V; i++) {
    sp += std::exp((double) p_logits[i] - (double) mp);
    sq += std::exp((double) q_logits[i] - (double) mq);
  }
  const double lzp = (double) mp + std::log(sp), lzq = (double) mq + std::log(sq);
  double kl = 0.0;
  for (uint32_t i = 0; i < V; i++) {
    const double lp = (double) p_logits[i] - lzp;
    const double lq = (double) q_logits[i] - lzq;
    const double p = std::exp(lp);
    if (p > 1e-12) kl += p * (lp - lq);
  }
  return kl;
}

static int32_t argmax_f(const float* x, uint32_t V) {
  int32_t best = 0;
  float bv = x[0];
  for (uint32_t i = 1; i < V; i++) {
    if (x[i] > bv) bv = x[i], best = (int32_t) i;
  }
  return best;
}

struct VecSink {
  std::vector<uint8_t> buf;
  size_t off = 0;
};
static bool vec_sink(void* ctx, const void* data, size_t n) {
  auto* v = (VecSink*) ctx;
  const auto* p = (const uint8_t*) data;
  v->buf.insert(v->buf.end(), p, p + n);
  return true;
}
static bool vec_src(void* ctx, void* data, size_t n) {
  auto* v = (VecSink*) ctx;
  if (v->off + n > v->buf.size()) return false;
  std::memcpy(data, v->buf.data() + v->off, n);
  v->off += n;
  return true;
}

static void run_prompt_logits(const MgWeights* w, bool no_w4a8, MgKvType kv_type, const std::vector<int32_t>& prompt,
                              std::vector<float>& out_logits, std::vector<int32_t>& gen_toks, double* ms_prefill,
                              double* ms_decode) {
  char err[OSMOS_ERR] = "";
  const uint32_t V = (uint32_t) w->geo.n_vocab;
  MgOptions opt{};
  opt.max_tokens = 256;
  opt.max_ctx = 4096;
  opt.logit_rows = 64;
  opt.kv_type = kv_type;
  opt.no_w4a8 = no_w4a8;
  MgForward* f = mg_forward_create(w, &opt, err);
  if (!f) {
    std::fprintf(stderr, "mg_forward_create failed: %s\n", err);
    std::exit(1);
  }
  MgSeq* s = mg_seq_create(f, err);
  CHECK(s != nullptr);

  const uint32_t pn = (uint32_t) prompt.size();
  const uint32_t keep_n = pn < 16u ? pn : 16u;
  const double t0 = now_s();
  CHECK(mg_step(f, s, prompt.data(), pn, keep_n, err));
  const double t1 = now_s();
  *ms_prefill = (t1 - t0) * 1e3;

  out_logits.resize((size_t) keep_n * V);
  std::memcpy(out_logits.data(), mg_logits(f), out_logits.size() * sizeof(float));

  gen_toks.clear();
  int32_t cur = argmax_f(out_logits.data() + (size_t) (keep_n - 1u) * V, V);
  gen_toks.push_back(cur);
  const double d0 = now_s();
  for (int i = 0; i < 31; i++) {
    uint32_t one = 1;
    CHECK(mg_step_runs(f, &s, &one, 1, &cur, err));
    CHECK(mg_greedy(f, 0, 1, &cur, err));
    gen_toks.push_back(cur);
  }
  const double d1 = now_s();
  *ms_decode = (d1 - d0) * 1e3 / 31.0;

  mg_seq_destroy(s);
  mg_forward_destroy(f);
}

int main() {
  std::printf("[test_mg_parity_gpu] start\n");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no GPU, skipped\n");
    return 77;
  }
  const char* path = std::getenv("MG_MODEL");
  if (!path) path = "/home/sirg/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_create(path, err);
  if (!g) {
    std::printf("model not found at %s (%s), skipped\n", path, err);
    return 77;
  }
  MgWeights* w = mg_weights_create(g, err);
  CHECK(w != nullptr);
  Tokenizer* tok = tokenizer_create(g, err);
  if (!tok) std::fprintf(stderr, "tokenizer_create failed: %s\n", err);
  CHECK(tok != nullptr);

  // Encode a real Muse ATEM prompt (BOS + start/user/assistant)
  const char* text =
      "<|begin_of_text|><|start|>user<|message|>What is the capital of France? Answer in one short sentence.<|eot|>"
      "<|start|>assistant<|message|><|start|>to=user<|message|>";
  std::vector<int32_t> prompt(256);
  const int64_t pn = tokenizer_encode(tok, text, std::strlen(text), true, prompt.data(), prompt.size());
  CHECK(pn > 8 && pn <= (int64_t) prompt.size());
  prompt.resize((size_t) pn);
  std::printf("  encoded prompt: %lld tokens\n", (long long) pn);

  // 1. Golden baseline: W4A16 + F16 global KV
  std::vector<float> logits_ref, logits_w4a8_f16, logits_w4a8_q41, logits_w4a8_q80;
  std::vector<int32_t> gen_ref, gen_w4a8_f16, gen_w4a8_q41, gen_w4a8_q80;
  double pf_ref = 0, dec_ref = 0, pf_a8 = 0, dec_a8 = 0, pf_q41 = 0, dec_q41 = 0, pf_q80 = 0, dec_q80 = 0;

  std::printf("  [1/4] W4A16 + F16 KV (golden)...\n");
  run_prompt_logits(w, true, MG_KV_F16, prompt, logits_ref, gen_ref, &pf_ref, &dec_ref);

  std::printf("  [2/4] W4A8  + F16 KV...\n");
  run_prompt_logits(w, false, MG_KV_F16, prompt, logits_w4a8_f16, gen_w4a8_f16, &pf_a8, &dec_a8);

  std::printf("  [3/4] W4A8  + Q4_1 KV (default)...\n");
  run_prompt_logits(w, false, MG_KV_Q4_1, prompt, logits_w4a8_q41, gen_w4a8_q41, &pf_q41, &dec_q41);

  std::printf("  [4/4] W4A8  + Q8_0 KV...\n");
  run_prompt_logits(w, false, MG_KV_Q8_0, prompt, logits_w4a8_q80, gen_w4a8_q80, &pf_q80, &dec_q80);

  const uint32_t V = (uint32_t) w->geo.n_vocab;
  const uint32_t keep_n = (uint32_t) (logits_ref.size() / V);
  auto report_ab = [&](const char* label, const std::vector<float>& lg, const std::vector<int32_t>& gen, double pf,
                       double dec) {
    double kl_sum = 0.0, kl_max = 0.0;
    int top1_eq = 0;
    for (uint32_t r = 0; r < keep_n; r++) {
      const double kl = kl_div(logits_ref.data() + (size_t) r * V, lg.data() + (size_t) r * V, V);
      kl_sum += kl;
      if (kl > kl_max) kl_max = kl;
      if (argmax_f(logits_ref.data() + (size_t) r * V, V) == argmax_f(lg.data() + (size_t) r * V, V)) top1_eq++;
    }
    std::string out_txt;
    for (int32_t id : gen) {
      char piece[TOKENIZER_PIECE_MAX];
      int k = tokenizer_piece(tok, id, true, piece);
      if (k > 0) out_txt.append(piece, (size_t) k);
    }
    std::printf("  %-16s: mean_KLD=%.6f max_KLD=%.6f top1=%d/%u prefill=%.1fms (%.0f tok/s) decode=%.2fms (%.2f tok/s)\n",
                label, kl_sum / keep_n, kl_max, top1_eq, keep_n, pf, pn * 1e3 / pf, dec, 1e3 / dec);
    std::printf("    gen: %s\n", out_txt.c_str());
    CHECK(kl_sum / keep_n < 0.05);
  };
  report_ab("W4A16 + F16 KV", logits_ref, gen_ref, pf_ref, dec_ref);
  report_ab("W4A8  + F16 KV", logits_w4a8_f16, gen_w4a8_f16, pf_a8, dec_a8);
  report_ab("W4A8  + Q4_1 KV", logits_w4a8_q41, gen_w4a8_q41, pf_q41, dec_q41);
  report_ab("W4A8  + Q8_0 KV", logits_w4a8_q80, gen_w4a8_q80, pf_q80, dec_q80);

  // 2. Strict 0-ULP invariance: M=1 decode == chunked prefill == S=2 concurrent == rollback == save/load == mark restore
  std::printf("  verifying 0-ULP determinism (prefill, decode, concurrent, rollback, state, mark)...\n");
  MgOptions opt{};
  opt.max_tokens = 128;
  opt.max_ctx = 4096;
  opt.logit_rows = 64;
  opt.kv_type = MG_KV_Q4_1;
  opt.no_w4a8 = false;
  MgForward* f = mg_forward_create(w, &opt, err);
  CHECK(f != nullptr);
  CHECK(mg_forward_w4a8(f));
  MgSeq* s1 = mg_seq_create(f, err);
  MgSeq* s2 = mg_seq_create(f, err);
  CHECK(s1 && s2);

  // Reference: whole prompt in one step
  CHECK(mg_step(f, s1, prompt.data(), (uint32_t) pn, 1, err));
  std::vector<float> ref_last(V);
  std::memcpy(ref_last.data(), mg_logits(f), V * sizeof(float));

  // Token-by-token on s2 -> MUST BE 0-ULP IDENTICAL!
  for (int i = 0; i < pn; i++) {
    CHECK(mg_step(f, s2, &prompt[i], 1, 1, err));
  }
  CHECK(std::memcmp(mg_logits(f), ref_last.data(), V * sizeof(float)) == 0);
  std::printf("    0-ULP prefill == M=1 decode: EXACT\n");

  // Save state & mark at pos=pn, advance 6 tokens, rollback 6 tokens -> MUST BE 0-ULP IDENTICAL!
  VecSink state_buf;
  CHECK(mg_seq_save_to(s1, vec_sink, &state_buf, err));
  std::vector<uint8_t> mark_buf((size_t) mg_seq_mark_bytes(s1));
  CHECK(mg_seq_mark_save(s1, mark_buf.data(), mark_buf.size(), err));

  // Next token logits from s1
  const int32_t nxt = gen_w4a8_q41[0];
  std::vector<int32_t> extra = {nxt, gen_w4a8_q41[1], gen_w4a8_q41[2], gen_w4a8_q41[3], gen_w4a8_q41[4], gen_w4a8_q41[5]};
  CHECK(mg_step(f, s1, &nxt, 1, 1, err));
  std::vector<float> ref_next(V);
  std::memcpy(ref_next.data(), mg_logits(f), V * sizeof(float));

  // Rollback 1, advance 6, rollback 6, then step nxt -> 0-ULP!
  CHECK(mg_seq_rollback(s1, 1));
  CHECK(mg_step(f, s1, extra.data(), (uint32_t) extra.size(), 1, err));
  CHECK(mg_seq_rollback(s1, (uint32_t) extra.size()));
  CHECK(mg_step(f, s1, &nxt, 1, 1, err));
  CHECK(std::memcmp(mg_logits(f), ref_next.data(), V * sizeof(float)) == 0);
  std::printf("    0-ULP rollback: EXACT\n");

  // Mark restore after advancing -> 0-ULP!
  CHECK(mg_seq_mark_load(s1, mark_buf.data(), mark_buf.size(), err));
  CHECK(mg_step(f, s1, &nxt, 1, 1, err));
  CHECK(std::memcmp(mg_logits(f), ref_next.data(), V * sizeof(float)) == 0);
  std::printf("    0-ULP mark save/load: EXACT\n");

  // Full state load onto reset s2 -> 0-ULP!
  CHECK(mg_seq_reset(s2, err));
  state_buf.off = 0;
  CHECK(mg_seq_load_from(s2, state_buf.buf.size(), vec_src, &state_buf, err));
  CHECK(mg_step(f, s2, &nxt, 1, 1, err));
  CHECK(std::memcmp(mg_logits(f), ref_next.data(), V * sizeof(float)) == 0);
  std::printf("    0-ULP state save/load: EXACT\n");

  // Concurrent S=2 step -> 0-ULP!
  CHECK(mg_seq_rollback(s1, 1));
  CHECK(mg_seq_rollback(s2, 1));
  MgSeq* seqs[2] = {s1, s2};
  uint32_t lens[2] = {1, 1};
  int32_t toks[2] = {nxt, nxt};
  CHECK(mg_step_runs(f, seqs, lens, 2, toks, err));
  std::vector<float> c0(V), c1(V);
  CHECK(hipMemcpy(c0.data(), mg_row_logits(f, 0), V * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(c1.data(), mg_row_logits(f, 1), V * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(c0.data(), ref_next.data(), V * sizeof(float)) == 0);
  CHECK(std::memcmp(c1.data(), ref_next.data(), V * sizeof(float)) == 0);
  std::printf("    0-ULP concurrent S=2: EXACT\n");

  // 3. Measure M=16 (DFlash-2 B=16 verify!) and M=128 (prefill!) throughput on W4A8
  std::vector<int32_t> tok128(128, 100);
  uint32_t lens16 = 16;
  CHECK(mg_seq_reset(s1, err));
  double v16_t0 = now_s();
  for (int i = 0; i < 4; i++) CHECK(mg_step_runs(f, &s1, &lens16, 1, tok128.data(), err));
  double v16_ms = (now_s() - v16_t0) * 1e3 / 4.0;
  CHECK(mg_seq_reset(s1, err));
  CHECK(mg_seq_prompt(s1, 4096));
  uint32_t len128 = 128;
  double p128_t0 = now_s();
  for (int i = 0; i < 4; i++) CHECK(mg_step_runs(f, &s1, &len128, 1, tok128.data(), err));
  double p128_ms = (now_s() - p128_t0) * 1e3 / 4.0;
  std::printf("  W4A8 batch latency: M=16 verify=%.2fms (%.0f tok/s), M=128 prefill=%.1fms (%.0f tok/s)\n", v16_ms,
              16e3 / v16_ms, p128_ms, 128e3 / p128_ms);

  mg_seq_destroy(s1);
  mg_seq_destroy(s2);
  mg_forward_destroy(f);
  tokenizer_destroy(tok);
  mg_weights_destroy(w);
  gguf_destroy(g);
  std::printf("[test_mg_parity_gpu] ok\n");
  return 0;
}
