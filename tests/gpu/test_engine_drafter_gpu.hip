// a drafter's context is its sequence's (osmos/run/engine.h: a conversation set aside and taken back reads on as the
// one never set aside): the drafts and their confidences, bit for bit, of a sequence never disturbed against one saved
// and loaded into another sequence, and one gone back to its mark after a reply that wrote over the drafter's ring.
// each pack here with a drafter whose context a later token overwrites (a ring); 77 if none.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "small_packs.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s (%s)\n", __FILE__, __LINE__, #x, err); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

struct DraftPack : SmallPack {
  const char* table;  // under $HOME: the family's n-gram table, or nullptr
};
static const DraftPack kPacks[] = {
    {{"osmos1.7b", "/Models/osmos1.7b/v-r20/osmos1.7b-Q8_0.gguf", "/Models/osmos1.7b/v-r20/osmos1.7b-dflash2-Q4_0-QAT.gguf"},
     nullptr},
    {kSmallPacks[2], nullptr},
    {{"muse-glimmer-1.5", "/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
     "/Models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"}, nullptr},
    {kSmallPacks[1], nullptr},
    {{"inkling-2-mini, DFlash2", kSmallPacks[1].path, "/Models/inkling2-mini/osmos/ink2-mini-dflash2-q8.gguf"}, nullptr},
    {{"qwen4-35b, DFlash2", "/Models/qwen4-35b-a3b-fp8/Qwen4-35B-A3B-FP8.gguf",
      "/Models/qwen4-35b-a3b/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"},
     "/Models/osmos/qwen4-35b-a3b/Qwen4-35B-A3B-engram-BF16.gguf_file"},
};
constexpr uint32_t kCtx = 12288, kStep = 1024, kReply = 2304, kFar = 8192;  // a reply longer than a 2048 window's ring
static char err[OSMOS_ERR] = "";

struct Drafts {
  int n = 0;
  int32_t t[OSMOS_MAX_BLOCK] = {};
  float c[OSMOS_MAX_BLOCK] = {};
  bool operator==(const Drafts& o) const {
    return n == o.n && !std::memcmp(t, o.t, n * sizeof *t) && !std::memcmp(c, o.c, n * sizeof *c);
  }
};

// a phrase over and over (an MTP head's floor drops a draft it cannot tell); salt: another conversation's phrase
static int32_t token(uint32_t at, uint32_t salt) { return (int32_t) (300 + at % 37u * 2654435761u % 9973u * (salt + 1) % 20000u); }

static void read(Osmos* e, OsmosSeq* s, uint32_t n, uint32_t salt) {
  CHECK(oseq_prompt(s, (uint32_t) oseq_position(s) + n));
  for (uint32_t at = 0; at < n;) {
    const uint32_t k = n - at < kStep ? n - at : kStep, p0 = (uint32_t) oseq_position(s);
    std::vector<int32_t> t(k);
    std::vector<OsmosSeq*> ss(k, s);
    for (uint32_t i = 0; i < k; i++) t[i] = token(p0 + i, salt);
    CHECK(osmos_read(e, ss.data(), t.data(), k, err) && oseq_seed(s, (int32_t) p0, (int32_t) (p0 + k), err));
    at += k;
  }
}

static Drafts draft(OsmosSeq* s) {
  Drafts d;
  d.n = oseq_draft(s, token((uint32_t) oseq_position(s), 0), 0.0f, 0.0f, d.t, d.c, err);
  CHECK(d.n > 0);
  return d;
}

static int one(const DraftPack& p, int* bad) {
  const std::string path = small_pack_path(p), dp = small_pack_drafter(p);
  if (!small_pack_here(p) || access(dp.c_str(), R_OK)) return std::printf("  %s: no pack, skipped\n", p.name), 0;
  const std::string table = p.table ? std::string(std::getenv("HOME")) + p.table : std::string();
  OsmosFiles files = {path.c_str(), p.table ? table.c_str() : nullptr, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m);
  OsmosOptions o = small_pack_options(m, kCtx);
  o.drafter = dp.c_str(), o.max_tokens = kStep, o.kv_tokens = 2 * kCtx, o.stream_ngram = p.table != nullptr;
  Osmos* e = osmos_create(m, &o, err);
  CHECK(e);
  OsmosSeq *a = oseq_create(e, err), *b = oseq_create(e, err);
  CHECK(a && b);
  const uint32_t W = osmos_seed_window(e) < kFar ? osmos_seed_window(e) : kFar;  // (an MTP head's: every position)
  // under a window, at one, and past it where the ring has wrapped
  for (uint32_t n : {600u, 2048u, W + 700u}) {
    CHECK(oseq_reset(a, err) && oseq_reset(b, err));
    read(e, a, n, 0);
    const Drafts want = draft(a);
    std::vector<uint8_t> st(oseq_state_bytes(a)), mk(oseq_mark_bytes(a));
    CHECK(oseq_save(a, st.data(), st.size(), err) && oseq_mark_save(a, mk.data(), mk.size(), err));
    read(e, b, 900, 7);
    CHECK(oseq_load(b, st.data(), st.size(), err));
    const bool loaded = oseq_draft_ready(b) && draft(b) == want;
    read(e, a, kReply, 3);
    CHECK(oseq_mark_load(a, mk.data(), mk.size(), err));
    const bool marked = oseq_draft_ready(a) && draft(a) == want;
    std::printf("  %s, %u tokens (window %u): state %.1f MiB %s, mark %.1f MiB %s\n", p.name, n, W, st.size() / 1048576.0,
                loaded ? "same drafts" : "OTHER DRAFTS", mk.size() / 1048576.0, marked ? "same drafts" : "OTHER DRAFTS");
    *bad += !loaded + !marked;
  }
  oseq_destroy(a), oseq_destroy(b), osmos_destroy(e), osmos_close(m);
  return 1;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_engine_drafter_gpu] start\n");
  int ran = 0, bad = 0;
  const char* only = argc > 1 ? argv[1] : "";  // a pack's name's start: that one alone
  for (const DraftPack& p : kPacks)
    if (!std::strncmp(p.name, only, std::strlen(only))) ran += one(p, &bad);
  if (!ran) return std::printf("[test_engine_drafter_gpu] skipped: no pack here\n"), 77;
  std::printf("[test_engine_drafter_gpu] %s\n", bad ? "FAILED" : "ok");
  return bad ? 1 : 0;
}
