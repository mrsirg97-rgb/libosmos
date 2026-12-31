// a drafter's saved context (osmos/dflash/dflash_state.h): what is saved and what is refused, on a drafter's shape
// alone; then osmos1.7b's state between an engine with its drafter and one without (skipped without the pack).
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "small_packs.h"

extern "C" {
#include "osmos/dflash/dflash_state.h"
#include "osmos/gpu/q4x_ops.h"
}

static char err[OSMOS_ERR] = "";
#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s (%s)\n", __FILE__, __LINE__, #x, err); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr uint32_t kRing = 64, kWindow = 48;

static void heads() {
  static uint8_t mem[4];
  Q4xDflash df = {};
  df.geo.n_layers = 2, df.geo.n_heads = 8, df.geo.n_kv_heads = 2, df.geo.head_dim = Q4X_DF_HEAD, df.geo.window = kWindow;
  float *k[2] = {(float*) mem, (float*) mem}, *v[2] = {(float*) mem, (float*) mem};
  DfOvfTracker ovf = {};
  const DfStateView w = {&df, 7u, kRing, kWindow, k, v, &ovf}, none = {nullptr, 0u, 0u, 0u, k, v, &ovf};
  DfCursor c = {};
  df_cursor_reset(&c, 0, 1);
  CHECK(!df_state_fill(&w, &c, 0).drafter);
  df_cursor_seed(&c, kRing, 0, 100);
  const DfStateHead h = df_state_fill(&w, &c, 100);
  CHECK(h.drafter == 7u && h.lo == 100 - (int32_t) kWindow && !df_state_check(&w, &h, 100));
  // nothing saved: the drafter behind the sequence, or its last seed overflowed
  CHECK(!df_state_fill(&w, &c, 101).drafter && !df_state_fill(&none, &c, 100).drafter);
  df_ovf_mark_seeded(&ovf, &c.seed_gen), df_ovf_record_overflow(&ovf);
  const DfStateHead e = df_state_fill(&w, &c, 100);
  CHECK(!e.drafter && !e.lo && !df_state_check(&w, &e, 100) && !df_state_check(&none, &e, 100));
  // refused: another drafter's, none here, rows out of range, a head part empty
  DfStateHead b = h;
  b.drafter = 8u;
  CHECK(df_state_check(&w, &b, 100) && df_state_check(&none, &h, 100));
  for (int32_t lo : {-1, 100, 101, 100 - (int32_t) kWindow - 1}) {
    b = h, b.lo = lo;
    CHECK(df_state_check(&w, &b, 100));
  }
  b = {0u, 5, 0u};
  CHECK(df_state_check(&w, &b, 100));
  b = h, b.pad = 1;
  CHECK(df_state_check(&w, &b, 100));
  // rows [52, 100) wrap the ring at 64: two slices a ring, one where they do not; no room for them
  StatePart p[16];
  CHECK(df_state_parts(&w, &h, 100, p, 0, 16) == 8 && p[1].bytes == 3 * p[0].bytes);
  CHECK(df_state_parts(&w, &h, 100, p, 0, 7) == -1 && df_state_parts(&w, &e, 100, p, 3, 16) == 3);
  const DfStateHead flat = {7u, 10, 0u};
  CHECK(df_state_parts(&w, &flat, 40, p, 0, 16) == 4);
  df_state_commit(&h, &c, 100, 9);
  CHECK(c.lo == h.lo && c.pos == 100 && c.hi == 100 && !c.seed_gen);
  df_state_commit(&e, &c, 100, 10);
  CHECK(c.lo == 100 && c.pos == 100);
  std::printf("  a drafter's head: empty where nothing can be kept, eight bad ones refused: ok\n");
}

static OsmosSeq* read(Osmos* e, uint32_t n, bool seed) {
  OsmosSeq* s = oseq_create(e, err);
  std::vector<int32_t> t(n);
  std::vector<OsmosSeq*> ss(n, s);
  for (uint32_t i = 0; i < n; i++) t[i] = (int32_t) (300 + 13 * i);
  CHECK(s && oseq_prompt(s, n) && osmos_read(e, ss.data(), t.data(), n, err) && (!seed || oseq_seed(s, 0, (int32_t) n, err)));
  return s;
}

static std::vector<uint8_t> state(OsmosSeq* s) {
  std::vector<uint8_t> b(oseq_state_bytes(s));
  CHECK(!b.empty() && oseq_save(s, b.data(), b.size(), err));
  return b;
}

static void engines() {
  const char* home = std::getenv("HOME");
  const std::string dir = std::string(home ? home : "") + "/Models/osmos1.7b/v-r20/", path = dir + "osmos1.7b-Q8_0.gguf",
                    dp = dir + "osmos1.7b-dflash2-Q4_0-QAT.gguf";
  if (access(path.c_str(), R_OK) || access(dp.c_str(), R_OK)) return (void) std::printf("  osmos1.7b: no pack, skipped\n");
  OsmosFiles files = {path.c_str(), nullptr, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m);
  OsmosOptions o = small_pack_options(m, 1024);
  Osmos* plain = osmos_create(m, &o, err);
  o.drafter = dp.c_str();
  Osmos* drafts = osmos_create(m, &o, err);
  CHECK(plain && drafts && osmos_identity(plain) == osmos_identity(drafts));
  OsmosSeq *a = read(drafts, 200, true), *b = read(plain, 200, false);
  const std::vector<uint8_t> with = state(a), without = state(b);
  CHECK(with.size() > without.size());
  CHECK(!oseq_load(b, with.data(), with.size(), err) && err[0] && oseq_position(b) == 0);
  std::printf("  drafted, into an engine without the drafter: refused (%s)\n", err);
  CHECK(oseq_load(a, without.data(), without.size(), err) && oseq_position(a) == 200);
  // a drafter behind its sequence saves as if there were none
  OsmosSeq* c = read(drafts, 200, false);
  CHECK(state(c).size() == without.size());
  std::printf("  plain, into an engine with it: loaded, the drafter's context empty\n");
  oseq_destroy(a), oseq_destroy(b), oseq_destroy(c), osmos_destroy(plain), osmos_destroy(drafts), osmos_close(m);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_df_state_gpu] start\n");
  heads(), engines();
  std::printf("[test_df_state_gpu] ok\n");
  return 0;
}
