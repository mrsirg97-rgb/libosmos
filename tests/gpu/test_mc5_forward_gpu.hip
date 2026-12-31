// MiniCPM5's forward (osmos/mc5/forward.h) against transformers' own (oracle/mc5_forward.py: modeling_minicpm5_moe.py
// in F32 on the GGUF's own values, K and V through Q8_0 as osmos's cache): its ids through one step - every layer's
// output at the reference's kept rows, the last rows' logits (KL against the reference's, its top-1) - then the same
// ids in uneven read steps (the last rows' logits the same bits), a decode's math within the bounds, two sequences in
// one step each its own bits, a rollback and a state's save and load the same bits, a mark. OpenBMB's Q8_0
// (OSMOS_TEST_MC5) and ~/osmos-oracle/mc5_forward_2048_kvq8.bin (OSMOS_TEST_MC5_REF; else the 64-id one); skipped (77)
// without.
extern "C" {
#include "osmos/err.h"
#include "osmos/mc5/forward.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/gguf.h"
}

#include "oracle_fixture.h"

// the bounds, measured (2026-12-03, the shipped Q8_0 on its own values' reference, K and V Q8_0 as the cache's: 2,048
// ids read 1.9e-3, max 0.018, top-1 63 of 64, a decode's 2.0e-3, max 0.017, 62 of 64, a layer's streams 0.0066 of the
// largest; first on Q4_K_M, not shipped): a read 64 ids KL mean
// 2.2e-3, max 0.019, top-1 63 of 64; 2,048 ids 4.1e-3, 0.030, 62 of 64 - a decode's 2.8e-3 / 4.3e-3, max 0.015 /
// 0.049, 62 / 63 of 64; a layer's streams 0.031 / 0.019 of the largest at the last layer. what that spread is: each
// layer run by the reference on osmos's own input (oracle/mc5_forward.py --check-layer, layers 0, 1, 2, 5, 13, 27) is
// within 6.6e-4 of its largest, no row past 1e-3 - the attention core's f16 products (one kernel for both maths: 16
// query heads a key head) - and 27 MoE layers' top-16-of-160 picks flip on near-ties, every later row moved (Hy4's
// spread the same way: test_hy4_forward_gpu). the bounds about twice the measurements; a wrong term (the gate's halves,
// the bias in the weights, the shared expert dropped) lands far past them - see the mutation checks in DESIGN.md
constexpr double kTolLayer = 0.06, kKlMean = 0.01, kKlMax = 0.1;
constexpr uint32_t kTop1Miss = 4;

struct Taps {
  std::vector<int32_t> rows;
  std::vector<float> got;  // [layer][row][D]
  uint32_t layers = 0, dim = 0;
};

static void tap(void* arg, int layer, const float* dev, uint32_t n, uint32_t dim) {
  Taps* t = (Taps*) arg;
  if (n < (uint32_t) t->rows.back() + 1) return;
  t->dim = dim;
  if (t->got.empty()) t->got.resize((size_t) t->layers * t->rows.size() * dim);
  for (size_t r = 0; r < t->rows.size(); r++)
    CHECK(hipMemcpy(t->got.data() + ((size_t) layer * t->rows.size() + r) * dim, dev + (size_t) t->rows[r] * dim,
                    dim * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
}

static double kl(const float* p, const float* q, uint32_t V) {  // KL(reference || ours), nats
  double mp = -INFINITY, mq = -INFINITY;
  for (uint32_t i = 0; i < V; i++) mp = std::fmax(mp, p[i]), mq = std::fmax(mq, q[i]);
  double zp = 0, zq = 0;
  for (uint32_t i = 0; i < V; i++) zp += std::exp(p[i] - mp), zq += std::exp(q[i] - mq);
  double k = 0;
  for (uint32_t i = 0; i < V; i++) {
    const double lp = p[i] - mp - std::log(zp), lq = q[i] - mq - std::log(zq);
    k += std::exp(lp) * (lp - lq);
  }
  return k;
}

static uint32_t argmax(const float* x, uint32_t V) {
  uint32_t b = 0;
  for (uint32_t i = 1; i < V; i++) b = x[i] > x[b] ? i : b;
  return b;
}

struct Saved {
  std::vector<uint8_t> b;
  size_t at = 0;
};
static bool sink(void* ctx, const void* p, uint64_t n) {
  Saved* s = (Saved*) ctx;
  s->b.insert(s->b.end(), (const uint8_t*) p, (const uint8_t*) p + n);
  return true;
}
static bool source(void* ctx, void* p, uint64_t n) {
  Saved* s = (Saved*) ctx;
  if (s->at + n > s->b.size()) return false;
  std::memcpy(p, s->b.data() + s->at, n), s->at += n;
  return true;
}

static void noop_probe(const char* step, int layer, int head, void* dev, uint64_t n, bool ints, void* arg) {
  (void) step; (void) layer; (void) head; (void) dev; (void) n; (void) ints;
  (*(uint32_t*) arg)++;
}

static void mutate_head_probe(const char* step, int layer, int head, void* dev, uint64_t n, bool ints, void* arg) {
  (void) layer; (void) head; (void) ints;
  if (std::strcmp(step, "head_x") == 0 && n > 0) {
    float v = 0.0f;
    CHECK(hipMemcpy(&v, dev, 4, hipMemcpyDeviceToHost) == hipSuccess);
    v += 2.0f;
    CHECK(hipMemcpy(dev, &v, 4, hipMemcpyHostToDevice) == hipSuccess);
    (*(uint32_t*) arg)++;
  }
}

// the next token's logits of a sequence after `toks` (a decode's step, its one row kept), into out
static void decode(Mc5Forward* f, Mc5Seq* s, const int32_t* toks, uint32_t n, std::vector<float>& out, uint32_t V) {
  char err[OSMOS_ERR] = "";
  Mc5Seq* const one[1] = {s};
  const uint32_t len[1] = {n};
  CHECK(mc5_seq_prompt(s, (uint32_t) mc5_seq_position(s) + n));
  if (!mc5_step_runs(f, one, len, 1, toks, err)) std::printf("  decode refused: %s\n", err);
  const float* d = mc5_row_logits(f, n - 1);
  out.resize(V);
  CHECK(d && hipMemcpy(out.data(), d, (size_t) V * 4, hipMemcpyDeviceToHost) == hipSuccess);
}

int main() {
  const char* home = getenv("HOME") ? getenv("HOME") : "";
  char model_path[512], ref_path[512], err[OSMOS_ERR] = "", gerr[OSMOS_ERR] = "";
  std::snprintf(model_path, sizeof model_path, "%s", getenv("OSMOS_TEST_MC5") ? getenv("OSMOS_TEST_MC5") : "");
  if (!model_path[0])
    std::snprintf(model_path, sizeof model_path, "%s/Models/minicpm5/q8_0/MiniCPM5-15B-A2.5B-Q8_0.gguf", home);
  std::snprintf(ref_path, sizeof ref_path, "%s", getenv("OSMOS_TEST_MC5_REF") ? getenv("OSMOS_TEST_MC5_REF") : "");
  if (!ref_path[0]) {
    std::snprintf(ref_path, sizeof ref_path, "%s/osmos-oracle/mc5_forward_2048_kvq8.bin", home);
    if (FILE* rf = std::fopen(ref_path, "rb"))
      std::fclose(rf);
    else
      std::snprintf(ref_path, sizeof ref_path, "%s/osmos-oracle/mc5_forward_64_kvq8.bin", home);
  }
  int devs = 0;
  Gguf* g = nullptr;
  if (hipGetDeviceCount(&devs) != hipSuccess || !devs || !load(ref_path) || !(g = gguf_create(model_path, gerr))) {
    std::printf("[test_mc5_forward_gpu] skipped: no GPU, no %s (oracle/mc5_forward.py) or no model (%s)\n", ref_path,
                gerr);
    return 77;
  }
  osmos_clear(err);
  Mc5Weights* w = mc5_weights_create(g, err);
  if (!w) std::printf("  refused: %s\n", err);
  CHECK(w);
  const std::vector<float>& fid = A("ids");
  const uint32_t T = (uint32_t) fid.size(), V = (uint32_t) w->geo.n_vocab, last = 64 < T ? 64 : T;
  std::vector<int32_t> ids(T);
  for (uint32_t t = 0; t < T; t++) ids[t] = (int32_t) fid[t];
  Mc5Options o = {};
  o.max_tokens = T, o.max_ctx = T + 64, o.logit_rows = T, o.budget = FIT_BUDGET_NOW;
  o.kv_tokens = 8 * (T + 64 + KV_PAGE_TOKENS);  // the test's sequences at once, each its own pages
  osmos_clear(err);
  Mc5Forward* f = mc5_forward_create(w, &o, err);
  if (!f) std::printf("  refused: %s\n", err);
  CHECK(f && mc5_forward_whole(f));
  mc5_forward_kv_shuffle(f, 0x5c0230ULL);  // pages out of order: a page table read wrong lands on another's rows
  std::printf("[test_mc5_forward_gpu] %u ids, %d layers; the last %u rows' logits\n", T, w->geo.n_layers, last);

  Taps taps;
  for (float r : A("rows")) taps.rows.push_back((int32_t) r);
  taps.layers = (uint32_t) w->geo.n_layers;
  mc5_forward_tap(f, tap, &taps);
  osmos_clear(err);
  Mc5Seq* s = mc5_seq_create(f, err);
  CHECK(s);
  if (!mc5_step(f, s, ids.data(), T, last, err)) std::printf("  step refused: %s\n", err);
  CHECK(mc5_seq_position(s) == (int32_t) T);
  mc5_forward_tap(f, nullptr, nullptr);
  const std::vector<float>& ref_taps = A("taps");
  CHECK(taps.got.size() == ref_taps.size());
  const size_t per_layer = taps.rows.size() * taps.dim;
  double worst = 0;
  for (uint32_t l = 0; l < taps.layers; l++) {
    double e = 0, top = 0;
    for (size_t i = 0; i < per_layer; i++) {
      const double r = ref_taps[l * per_layer + i];
      e = std::fmax(e, std::fabs(taps.got[l * per_layer + i] - r)), top = std::fmax(top, std::fabs(r));
    }
    worst = std::fmax(worst, e / top);
    if (l % 6 == 0 || l + 1 == taps.layers || e > kTolLayer * top)
      std::printf("  layer %2u's output: max error %.3g of %.4g (%.2g)\n", l, e, top, e / top);
  }
  const std::vector<float> got(mc5_logits(f), mc5_logits(f) + (size_t) last * V);
  const std::vector<float>& ref = A("logits");
  const size_t ref_rows = taps.rows.size();
  double kl_sum = 0, kl_max = 0;
  uint32_t same = 0;
  for (uint32_t r = 0; r < last; r++) {
    const float* p = ref.data() + (ref_rows - last + r) * (size_t) V;
    const double k = kl(p, got.data() + (size_t) r * V, V);
    kl_sum += k, kl_max = std::fmax(kl_max, k), same += argmax(p, V) == argmax(got.data() + (size_t) r * V, V);
  }
  std::printf("  the last %u rows' logits (a read): KL mean %.3g, max %.3g nats; top-1 the reference's %u of %u "
              "(layers' worst %.2g)\n", last, kl_sum / last, kl_max, same, last, worst);
  CHECK(worst <= kTolLayer && kl_sum / last <= kKlMean && kl_max <= kKlMax && same + kTop1Miss >= last);

  // the bits a token's own: the ids in three reads - the last step's rows the one step's, bit for bit
  {
    osmos_clear(err);
    Mc5Seq* s2 = mc5_seq_create(f, err);
    CHECK(s2);
    const uint32_t a = T / 3, b = T / 3, c = T - a - b, tail = c < last ? c : last;
    CHECK(a > MC5_MV_TOKENS && b > MC5_MV_TOKENS && c > MC5_MV_TOKENS);
    CHECK(mc5_step(f, s2, ids.data(), a, 1, err) && mc5_step(f, s2, ids.data() + a, b, 1, err));
    CHECK(mc5_step(f, s2, ids.data() + a + b, c, tail, err));
    CHECK(std::memcmp(mc5_logits(f), got.data() + (size_t) (last - tail) * V, (size_t) tail * V * 4) == 0);
    std::printf("  in read steps of %u, %u and %u: the last %u rows the one step's, bit for bit\n", a, b, c, tail);
    mc5_seq_destroy(s2);
  }

  // a decode's math (mc5_step_runs: the matvecs, int8 experts) over the same ids: within the bounds
  {
    osmos_clear(err);
    Mc5Seq* d = mc5_seq_create(f, err);
    CHECK(d && mc5_seq_prompt(d, T - last + 1));
    Mc5Seq* const one[1] = {d};
    const uint32_t len1[1] = {T};
    CHECK(mc5_step_runs(f, one, len1, 1, ids.data(), err));
    std::vector<float> row(V);
    double ks = 0, km = 0;
    uint32_t agree = 0;
    for (uint32_t r = 0; r < last; r++) {
      const float* dv = mc5_row_logits(f, T - last + r);
      CHECK(dv && hipMemcpy(row.data(), dv, V * 4, hipMemcpyDeviceToHost) == hipSuccess);
      const float* p = ref.data() + (ref_rows - last + r) * (size_t) V;
      const double k = kl(p, row.data(), V);
      ks += k, km = std::fmax(km, k), agree += argmax(p, V) == argmax(row.data(), V);
    }
    std::printf("  a decode's math: KL mean %.3g, max %.3g; top-1 the reference's %u of %u\n", ks / last, km, agree,
                last);
    CHECK(ks / last <= kKlMean && km <= kKlMax && agree + kTop1Miss >= last);
    mc5_seq_destroy(d);
  }

  // two sequences in one decode step, each the bits of its own step alone; then a rollback, a state and a mark
  {
    const uint32_t P = T / 4 > 8 ? T / 4 : 8;
    osmos_clear(err);
    Mc5Seq *a1 = mc5_seq_create(f, err), *b1 = mc5_seq_create(f, err), *a2 = mc5_seq_create(f, err),
           *b2 = mc5_seq_create(f, err);
    CHECK(a1 && b1 && a2 && b2);
    std::vector<float> alone, alone_b, x, xb, y;
    decode(f, a2, ids.data(), P, alone, V);          // a's prompt alone
    decode(f, b2, ids.data() + 7, P, alone_b, V);    // b's prompt alone
    std::vector<int32_t> both(ids.begin(), ids.begin() + P);
    both.insert(both.end(), ids.begin() + 7, ids.begin() + 7 + P);
    CHECK(mc5_seq_prompt(a1, P) && mc5_seq_prompt(b1, P));
    Mc5Seq* const pair[2] = {a1, b1};
    const uint32_t lens[2] = {P, P};
    CHECK(mc5_step_runs(f, pair, lens, 2, both.data(), err));
    x.resize(V);
    xb.resize(V);
    CHECK(hipMemcpy(x.data(), mc5_row_logits(f, P - 1), V * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(xb.data(), mc5_row_logits(f, 2 * P - 1), V * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(x.data(), alone.data(), V * 4) == 0);
    CHECK(std::memcmp(xb.data(), alone_b.data(), V * 4) == 0);
    int32_t gid[1] = {-1};
    CHECK(mc5_greedy(f, 2 * P - 1, 1, gid, err) && (uint32_t) gid[0] == argmax(alone_b.data(), V));
    std::printf("  two sequences in one step: both lanes' rows their own step's, bit for bit (+ greedy ok)\n");

    // a rollback: 4 more tokens, 3 dropped and run again - the same bits
    decode(f, a2, ids.data() + P, 4, x, V);
    CHECK(mc5_seq_reach(a2) >= 4 && mc5_seq_rollback(a2, 3) && mc5_seq_position(a2) == (int32_t) P + 1);
    CHECK(!mc5_seq_rollback(a2, MC5_MAX_BACK + 1));
    decode(f, a2, ids.data() + P + 1, 3, y, V);
    CHECK(std::memcmp(x.data(), y.data(), V * 4) == 0);
    std::printf("  a rollback of 3 and the tokens again: the same bits\n");

    // the state saved and loaded into another sequence: its next step the same bits; a damaged one refused
    CHECK(mc5_seq_rollback(a2, 4) && mc5_seq_position(a2) == (int32_t) P);
    Saved saved;
    CHECK(mc5_seq_save_to(a2, sink, &saved, err) && saved.b.size() == mc5_seq_state_bytes(a2));
    Mc5Seq* c = mc5_seq_create(f, err);
    CHECK(c && mc5_seq_load_from(c, saved.b.size(), source, &saved, err) && mc5_seq_position(c) == (int32_t) P);
    decode(f, c, ids.data() + P, 4, y, V);
    CHECK(std::memcmp(x.data(), y.data(), V * 4) == 0);
    saved.at = 0, saved.b[saved.b.size() / 2] ^= 1;
    CHECK(!mc5_seq_load_from(c, saved.b.size(), source, &saved, err) && mc5_seq_position(c) == 0);
    std::printf("  a state saved and loaded: its next step the same bits; damaged, refused (%s)\n", err);

    // a mark: the position alone - back to it, the tokens again the same bits; corruption & forward-mark refused
    Mc5Seq* m = mc5_seq_create(f, err);
    std::vector<float> z;
    decode(f, m, ids.data(), P, z, V);
    std::vector<uint8_t> mark(mc5_seq_mark_bytes(m));
    CHECK(mark.size() == 48);  // the head and its sum: no drafter here, so none of its rows
    CHECK(mc5_seq_mark_save(m, mark.data(), mark.size(), err));
    decode(f, m, ids.data() + 1, 8, z, V);
    std::vector<uint8_t> mark_hi(mc5_seq_mark_bytes(m));
    CHECK(mc5_seq_mark_save(m, mark_hi.data(), mark_hi.size(), err));
    std::vector<uint8_t> mark_bad = mark;
    mark_bad[mark_bad.size() - 1] ^= 0x55;
    CHECK(!mc5_seq_mark_load(m, mark_bad.data(), mark_bad.size(), err));
    CHECK(mc5_seq_mark_load(m, mark.data(), mark.size(), err) && mc5_seq_position(m) == (int32_t) P);
    CHECK(!mc5_seq_mark_load(m, mark_hi.data(), mark_hi.size(), err));  // forward mark refused
    decode(f, m, ids.data() + P, 4, y, V);
    CHECK(std::memcmp(x.data(), y.data(), V * 4) == 0);
    std::printf("  a mark loaded past 8 other tokens: same bits; damaged & forward marks refused\n");

    // broken sequence refusal, draft_ready, prompt_end refusal in mc5_step, and reset recovery
    mc5_seq_fail(m);
    CHECK(!mc5_seq_draft_ready(m));
    CHECK(!mc5_seq_mark_save(m, mark.data(), mark.size(), err));
    CHECK(!mc5_seq_mark_load(m, mark.data(), mark.size(), err));
    Mc5Seq* const m1[1] = {m};
    const uint32_t ml1[1] = {1};
    CHECK(!mc5_step_runs(f, m1, ml1, 1, ids.data(), err));
    CHECK(mc5_seq_reset(m, err) && mc5_seq_position(m) == 0 && mc5_seq_draft_ready(m));
    CHECK(mc5_seq_prompt(m, P + 4));
    CHECK(!mc5_step(f, m, ids.data(), P, 4, err));  // C5: requested rows suppressed by prompt_end
    CHECK(mc5_seq_reset(m, err));
    decode(f, m, ids.data(), P, z, V);
    CHECK(std::memcmp(z.data(), alone.data(), V * 4) == 0);
    std::printf("  broken seq refusal, prompt_end refusal, and reset recovery ok\n");

    // probe read-only 0-ULP invariance (decode + read) and write-through contract (head_x mutation)
    uint32_t seen_cnt = 0;
    mc5_forward_probe(f, noop_probe, &seen_cnt);
    CHECK(mc5_seq_reset(m, err));
    decode(f, m, ids.data(), P, z, V);
    CHECK(seen_cnt > 0 && std::memcmp(z.data(), alone.data(), V * 4) == 0);
    uint32_t mut_cnt = 0;
    mc5_forward_probe(f, mutate_head_probe, &mut_cnt);
    CHECK(mc5_seq_reset(m, err));
    decode(f, m, ids.data(), P, y, V);
    mc5_forward_probe(f, nullptr, nullptr);
    CHECK(mut_cnt == 1 && std::memcmp(y.data(), alone.data(), V * 4) != 0);
    std::printf("  probe read-only 0-ULP invariance (%u hooks) & write-through mutation ok\n", seen_cnt);

    for (Mc5Seq* q : {a1, b1, a2, b2, c, m}) mc5_seq_destroy(q);
  }

  mc5_seq_destroy(s);
  mc5_forward_destroy(f);
  mc5_weights_destroy(w);
  gguf_destroy(g);
  std::printf("[test_mc5_forward_gpu] ok\n");
  return 0;
}
