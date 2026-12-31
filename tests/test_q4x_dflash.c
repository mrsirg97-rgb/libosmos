/* DFlash2's drafter (osmos/q4x/dflash.h) for Qwen3.8 UD-IQ3_XXS: its geometry as its metadata says (5 layers, 32 / 8
   heads of 128, a block of 8, the taps 5 .. 45), then its file edited in memory - a key past its kernels or another
   model's, a tensor missing, of another shape or type, one no role takes - each refused, its cause named. needs the
   Qwen set and ~/Models/qwen38/DFlash2/dflash2-Q8_0.gguf (tools/convert/dflash2_gguf.py); skipped without */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"
#include "osmos/q4x/weights.h"

#define QWEN "%s/Models/qwen38/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf"
#define DRAFT "%s/Models/qwen38/DFlash2/dflash2-Q8_0.gguf"
#define INK2_DF "%s/Models/inkling2-mini/osmos/ink2-mini-dflash2-q8.gguf"
#define QWEN4 "%s/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
#define QWEN4_DF "%s/Models/qwen4/DFlash2/qwen4-dflash2-q8_0.gguf" /* OSMOS_TEST_Q4_DFLASH2 another path */
#define T_F32 0
#define T_BF16 30

static Gguf *draft;
static Q4xWeights *target;

static GgufKv *kv(const char *key)
{
  GgufKv *k = (GgufKv *)gguf_kv(draft, key);
  assert(k);
  return k;
}

static GgufTensor *tensor(const char *name)
{
  GgufTensor *t = (GgufTensor *)gguf_tensor(draft, name);
  assert(t);
  return t;
}

static void refused(const char *what, const char *needle)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create(draft, target, err);
  if (d || !strstr(err, needle))
  {
    printf("  %s: %s (err \"%s\", wanted \"%s\")\n", what, d ? "ACCEPTED" : "wrong reason", err, needle);
    exit(1);
  }
  printf("    %-40s -> %s\n", what, err);
}

static void accepted(void)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create(draft, target, err);
  if (!d)
    printf("  refused: %s\n", err), exit(1);
  q4x_dflash_destroy(d);
}

/* a scalar key set to v, refused for it, then back */
static void key(const char *name, uint64_t v, const char *needle)
{
  GgufKv *k = kv(name);
  const uint64_t old = k->v.u;
  k->v.u = v;
  refused(name, needle);
  k->v.u = old;
  accepted();
}

static void ink2_mini_dflash(const char *home)
{
  char path[512], gerr[OSMOS_ERR] = "", err[OSMOS_ERR] = "";
  snprintf(path, sizeof path, INK2_DF, home);
  Gguf *df = gguf_create(path, gerr);
  if (!df)
  {
    printf("  Inkling-2-Mini DFlash2: not on this machine, skipped (%s)\n", gerr);
    return;
  }
  const Q4xDflashTarget t = {2304, 201024, 48, 200058, true, false};
  Q4xDflash *d = q4x_dflash_create_for(df, &t, err);
  if (!d)
    printf("  ink2 dflash refused: %s\n", err), exit(1);
  const Q4xDflashGeometry *g = &d->geo;
  assert(g->n_layers == 5 && g->n_embd == 2304 && g->n_heads == 32 && g->n_kv_heads == 8 && g->head_dim == 128);
  assert(g->ff == 6912 && g->n_vocab == 201024 && g->valid_vocab == 200058 && g->window == 2048 && g->block == 8);
  assert(g->mask_token == 200056 && g->n_taps == 4 && g->taps[0] == 5 && g->taps[3] == 48);
  assert(g->softcap == 30.0f && g->softcap_after && g->final_tap);
  q4x_dflash_destroy(d);

  /* final_tap == false refuses tap == n_layers (48) */
  Q4xDflashTarget no_final = t;
  no_final.final_tap = false;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &no_final, err) && strstr(err, "tap"));

  /* valid_vocab > n_vocab refused; mask_token >= valid_vocab refused */
  Q4xDflashTarget bad_v = t;
  bad_v.valid_vocab = 201025;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &bad_v, err));
  bad_v.valid_vocab = 200056;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &bad_v, err) && strstr(err, "vocabulary"));

  /* final_tap == true requires last tap == n_layers */
  GgufKv *taps = (GgufKv *)gguf_kv(df, "dflash2.target_layers");
  int32_t *tl = (int32_t *)taps->v.items, t3 = tl[3];
  tl[3] = 47;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "tap"));
  tl[3] = t3;

  /* invalid softcap & unknown selector_softcap_mode refused */
  GgufKv *cap = (GgufKv *)gguf_kv(df, "dflash2.final_logit_softcapping");
  assert(cap);
  const float old_cap = cap->v.f;
  cap->v.f = -1.0f;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "softcapping"));
  cap->v.f = old_cap;

  /* rope.freq_base <= 1.0 or subnormal overflow refused */
  GgufKv *rb = (GgufKv *)gguf_kv(df, "dflash2.rope.freq_base");
  assert(rb);
  const float old_rb = rb->v.f;
  rb->v.f = 0.5f;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "rope"));
  rb->v.f = 1e-35f;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "rope"));
  rb->v.f = old_rb;

  GgufKv *mode = (GgufKv *)gguf_kv(df, "dflash2.selector_softcap_mode");
  assert(mode);
  char m0 = mode->v.s[0];
  mode->v.s[0] = 'x';
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "selector_softcap_mode"));
  mode->v.s[0] = m0;

  /* H11: target->n_embd <= 0 or n_layers <= 0 refused; non-Q8_0 DFlash2 selector codebook refused */
  Q4xDflashTarget bad_t = t;
  bad_t.n_embd = 0;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &bad_t, err) && err[0]);
  bad_t = t;
  bad_t.n_layers = 0;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &bad_t, err) && err[0]);
  GgufTensor *sp = (GgufTensor *)gguf_tensor(df, "sel_pred.weight");
  assert(sp);
  const uint32_t sp_ty = sp->type;
  const uint64_t sp_bytes = sp->bytes;
  sp->type = 12; /* Q4_K: in QTYPE_EMBED, but select_kernel hardcodes Q8_0 */
  sp->bytes = (sp->dims[0] / 256) * 144 * sp->dims[1];
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && (strstr(err, "type") || strstr(err, "Q8_0")));
  sp->type = sp_ty, sp->bytes = sp_bytes;

  /* a drafter stating hc_mixed (general.name's entry made dflash2.target_feature) for a target that captures no mixed
     taps (Ink2's): refused, not read as the streams' mean */
  GgufKv *name = (GgufKv *)gguf_kv(df, "general.name");
  assert(name && name->type == GGUF_STRING);
  char *name_key = name->key;
  char *name_v = name->v.s;
  name->key = (char *)"dflash2.target_feature", name->v.s = (char *)"hc_mixed";
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "no mixed taps"));
  name->key = name_key, name->v.s = name_v;

  osmos_clear(err);
  d = q4x_dflash_create_for(df, &t, err);
  assert(d);
  q4x_dflash_destroy(d);
  gguf_destroy(df);
  printf("  Inkling-2-Mini DFlash2: 5 layers, taps [5..48], valid_vocab 200058/201024, post-softcap 30: ok\n");
}

/* Qwen4-35B-A3B's DFlash2 (RadixArk's, dflash2_gguf.py --target-block-count 40 --target-feature hc_mixed, Q8_0): causal,
   its taps hc_mixed at the checkpoint's ids 19 .. 35; the two keys' values each refused by name, absent = today's */
static void qwen4_dflash(const char *home)
{
  char path[512], gerr[OSMOS_ERR] = "", err[OSMOS_ERR] = "";
  snprintf(path, sizeof path, QWEN4, home);
  Gguf *model = gguf_create(path, gerr);
  if (getenv("OSMOS_TEST_Q4_DFLASH2"))
    snprintf(path, sizeof path, "%s", getenv("OSMOS_TEST_Q4_DFLASH2"));
  else
    snprintf(path, sizeof path, QWEN4_DF, home);
  Gguf *df = model ? gguf_create(path, gerr) : NULL;
  if (!model || !df)
  {
    gguf_destroy(model);
    printf("  Qwen4 UD-IQ4_XS or its converted DFlash2: not on this machine, skipped (%s)\n", gerr);
    return;
  }
  Q4xWeights *w = q4x_weights_create(model, NULL, err);
  if (!w)
    printf("  Qwen4 target refused: %s\n", err), exit(1);
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create(df, w, err);
  if (!d)
    printf("  Qwen4 DFlash2 refused: %s\n", err), exit(1);
  const Q4xDflashGeometry *g = &d->geo;
  assert(g->n_layers == 5 && g->n_embd == 2048 && g->n_heads == 16 && g->n_kv_heads == 2 && g->head_dim == 128);
  assert(g->ff == 6144 && g->n_vocab == 248320 && g->window == 2048 && g->block == 8 && g->mask_token == 248077);
  assert(g->n_taps == 5 && g->taps[0] == 19 && g->taps[4] == 35 && g->conv_group == 16 && g->sel_rank == 256);
  assert(g->causal && g->feature == Q4X_DF_FEATURE_HC_MIXED && !g->final_tap);
  q4x_dflash_destroy(d);

  /* dflash2.attention.causal: another type refused; false read as false */
  GgufKv *c = (GgufKv *)gguf_kv(df, "dflash2.attention.causal");
  assert(c && c->type == GGUF_BOOL);
  c->type = GGUF_UINT32, osmos_clear(err);
  assert(!q4x_dflash_create(df, w, err) && strstr(err, "dflash2.attention.causal"));
  c->type = GGUF_BOOL, c->v.u = 0, osmos_clear(err);
  d = q4x_dflash_create(df, w, err);
  assert(d && !d->geo.causal), q4x_dflash_destroy(d), c->v.u = 1;
  /* dflash2.target_feature: another word refused by name; mean read as mean */
  GgufKv *f = (GgufKv *)gguf_kv(df, "dflash2.target_feature");
  assert(f && f->type == GGUF_STRING && !strcmp(f->v.s, "hc_mixed"));
  char f0 = f->v.s[0];
  f->v.s[0] = 'x', osmos_clear(err);
  assert(!q4x_dflash_create(df, w, err) && strstr(err, "dflash2.target_feature") && strstr(err, "mean or hc_mixed"));
  f->v.s[0] = f0;
  char *keep = f->v.s;
  f->v.s = (char *)"mean", osmos_clear(err);
  d = q4x_dflash_create(df, w, err);
  assert(d && d->geo.feature == Q4X_DF_FEATURE_MEAN), q4x_dflash_destroy(d), f->v.s = keep;
  /* hc_mixed with a tap at the last layer: no layer after it */
  GgufKv *taps = (GgufKv *)gguf_kv(df, "dflash2.target_layers");
  int32_t *tl = (int32_t *)taps->v.items, t4 = tl[4];
  tl[4] = 39, osmos_clear(err);
  assert(!q4x_dflash_create(df, w, err) && strstr(err, "hc_mixed"));
  tl[4] = t4;
  /* both keys absent (renamed): today's - both ways, the streams' mean */
  char c0 = ((char *)c->key)[0];
  ((char *)c->key)[0] = 'x', ((char *)f->key)[0] = 'x', osmos_clear(err);
  d = q4x_dflash_create(df, w, err);
  assert(d && !d->geo.causal && d->geo.feature == Q4X_DF_FEATURE_MEAN), q4x_dflash_destroy(d);
  ((char *)c->key)[0] = c0, ((char *)f->key)[0] = c0;
  osmos_clear(err);
  d = q4x_dflash_create(df, w, err);
  assert(d && d->geo.causal && d->geo.feature == Q4X_DF_FEATURE_HC_MIXED), q4x_dflash_destroy(d);
  q4x_weights_destroy(w);
  gguf_destroy(df), gguf_destroy(model);
  printf("  Qwen4 DFlash2: 5 layers, 16 / 2 heads, taps 19 .. 35 hc_mixed, causal; the keys refused by name: ok\n");
}

static void df_cursor_tests(void)
{
  DfCursor c;
  uint64_t g = 0;
  const uint32_t ring = 2056;
  /* 1. What a rewind costs the drafter: rows of the window before the new position overwritten or never seeded */
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, ring, 0, 4000);
  assert(df_cursor_lost(&c, ring, 2048, 4000) == 0 && df_cursor_lost(&c, ring, 2048, 3992) == 0);
  assert(df_cursor_lost(&c, ring, 2048, 3900) == 92); /* 100 back, 8 of slack */
  assert(df_cursor_lost(&c, ring, 2048, 1000) == 1000); /* every row of [0, 1000) gone */
  assert(df_cursor_lost(&c, ring, 2048, 4001) == 2048); /* not seeded to there */
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, ring, 0, 500);
  assert(df_cursor_lost(&c, ring, 2048, 100) == 0);

  /* 2. Single seed larger than ring clamps lo to to - ring */
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, ring, 0, 4096);
  assert(c.lo == 4096 - (int32_t)ring && c.pos == 4096 && c.hi == 4096);

  /* 3. Rollback above df.pos (normal rejected drafts) does NOT bump gen; rollback below df.pos DOES bump gen */
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, ring, 0, 100);
  const uint64_t g_pre = c.gen;
  assert(!df_cursor_rewind(&c, ring, 105, g + 1)); /* rejected unseeded drafts: pos 105 > df.pos 100 */
  assert(c.gen == g_pre && c.lo == 0 && c.pos == 100);
  assert(df_cursor_rewind(&c, ring, 94, ++g)); /* explicit rollback discarding [94, 100) */
  assert(c.gen != g_pre && c.lo == 0 && c.pos == 94 && c.hi == 94);

  /* 4. INT32_MAX boundary (no signed overflow) */
  df_cursor_reset(&c, INT32_MAX - 100, ++g);
  df_cursor_seed(&c, ring, INT32_MAX - 100, INT32_MAX);
  assert(c.lo == INT32_MAX - 100 && c.pos == INT32_MAX && c.hi == INT32_MAX);

  /* 5. Deep rollback past df_ring (Muse-Glimmer max_tokens >= 16384: 9031 -> 400 -> seed [400, 1000)) must reset hi so
     subsequent seeds accumulate context instead of clamping lo == pos permanently, and clear seed_gen when emptied */
  const uint32_t mg_ring = 2065;
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, mg_ring, 0, 9031);
  c.seed_gen = 42;
  assert(c.lo == 9031 - (int32_t)mg_ring && c.pos == 9031 && c.hi == 9031);
  assert(df_cursor_rewind(&c, mg_ring, 400, ++g));
  assert(c.lo == 400 && c.pos == 400 && c.hi == 400 && c.seed_gen == 0);
  df_cursor_seed(&c, mg_ring, 400, 1000);
  assert(c.lo == 400 && c.pos == 1000 && c.hi == 1000);
  df_cursor_seed(&c, mg_ring, 1000, 1016);
  assert(c.lo == 400 && c.pos == 1016 && c.hi == 1016);

  /* 8. Shallow rewind preserves unoverwritten ring slots & seed_gen, survives chained rewind + new seeds, and exact
     ring-slot model agrees with DfCursor [lo, pos) across deep/shallow rewinds */
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, mg_ring, 0, 3000);
  c.seed_gen = 7;
  assert(df_cursor_rewind(&c, mg_ring, 2500, ++g));
  assert(c.lo == 3000 - (int32_t)mg_ring && c.pos == 2500 && c.hi == 2500 && c.seed_gen == 7);
  assert(df_cursor_rewind(&c, mg_ring, 1500, ++g));
  assert(c.lo == 3000 - (int32_t)mg_ring && c.pos == 1500 && c.hi == 1500 && c.seed_gen == 7);
  df_cursor_seed(&c, mg_ring, 1500, 2000);
  assert(c.lo == 3000 - (int32_t)mg_ring && c.pos == 2000 && c.hi == 2000);
  df_cursor_seed(&c, mg_ring, 2000, 3200);
  assert(c.lo == 3200 - (int32_t)mg_ring && c.pos == 3200 && c.hi == 3200);
  {
    /* Property check against an explicit ring-slot ownership array */
    const uint32_t small_ring = 32;
    int32_t slot_pos[32];
    uint64_t slot_branch[32];
    for (int32_t hi0 = 10; hi0 <= 120; hi0 += 22)
    {
      for (int32_t rw = 0; rw < hi0; rw += 13)
      {
        uint64_t branch = 1;
        for (uint32_t s = 0; s < small_ring; s++)
          slot_pos[s] = -1, slot_branch[s] = 0;
        df_cursor_reset(&c, 0, ++g);
        const int32_t f0 = df_seed_clamp_from(0, hi0, small_ring);
        for (int32_t p = f0; p < hi0; p++)
          slot_pos[(uint32_t)p % small_ring] = p, slot_branch[(uint32_t)p % small_ring] = branch;
        df_cursor_seed(&c, small_ring, f0, hi0);
        assert(df_cursor_rewind(&c, small_ring, rw, ++g));
        assert(c.lo <= c.pos && c.pos == rw && c.hi == rw);
        for (int32_t p = c.lo; p < c.pos; p++)
          assert(slot_pos[(uint32_t)p % small_ring] == p && slot_branch[(uint32_t)p % small_ring] == branch);
        const uint64_t old_branch = branch;
        branch++;
        const int32_t to2 = rw + 20;
        const int32_t f2 = df_seed_clamp_from(rw, to2, small_ring);
        for (int32_t p = f2; p < to2; p++)
          slot_pos[(uint32_t)p % small_ring] = p, slot_branch[(uint32_t)p % small_ring] = branch;
        df_cursor_seed(&c, small_ring, f2, to2);
        assert(c.lo <= rw && c.pos == to2 && c.hi == to2 && c.pos - c.lo <= (int32_t)small_ring);
        for (int32_t p = c.lo; p < c.pos; p++)
        {
          const uint32_t s = (uint32_t)p % small_ring;
          assert(slot_pos[s] == p);
          assert(p < rw ? slot_branch[s] == old_branch : slot_branch[s] == branch);
        }
      }
    }
  }
  printf("  DfCursor ring preservation, wrap, rollback, and lineage isolation: ok\n");
}

int main(void)
{
  printf("[test_q4x_dflash] start\n");
  char err[OSMOS_ERR] = "", path[512], gerr[OSMOS_ERR] = "";
  const char *home = getenv("HOME") ? getenv("HOME") : "";
  osmos_clear(err);
  assert(!q4x_dflash_create(NULL, NULL, err) && err[0]);
  q4x_dflash_destroy(NULL);
  df_cursor_tests();
  ink2_mini_dflash(home);
  qwen4_dflash(home);
  snprintf(path, sizeof path, QWEN, home);
  Gguf *model = gguf_create(path, gerr);
  snprintf(path, sizeof path, DRAFT, home);
  draft = model ? gguf_create(path, gerr) : NULL;
  if (!model || !draft)
  {
    gguf_destroy(model); /* (the model whole but no drafter: its shards freed - 0.7.3, a leak under ASan) */
    printf("  Qwen3.8 UD-IQ3_XXS or the converted DFlash2: not on this machine, skipped (%s)\n", gerr);
    printf("[test_q4x_dflash] ok\n");
    return 0;
  }
  osmos_clear(err);
  target = q4x_weights_create(model, NULL, err);
  assert(target);

  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create(draft, target, err);
  if (!d)
    printf("  refused: %s\n", err), exit(1);
  const Q4xDflashGeometry *g = &d->geo;
  assert(g->n_layers == 5 && g->n_embd == 2560 && g->n_heads == 32 && g->n_kv_heads == 8 && g->head_dim == 128);
  assert(g->ff == 7680 && g->n_vocab == 248320 && g->window == 2048 && g->block == 8 && g->mask_token == 248077);
  assert(g->n_taps == 5 && g->taps[0] == 5 && g->taps[4] == 45 && g->conv_group == 16);
  assert(g->sel_rank == 256 && g->sel_top_k == 16 && g->eps > 0 && g->eps < 1e-5f && g->rope_base == 10000.0f);
  assert(d->fc && d->sel_pred && d->layer[4].ffn_conv_proj && d->layer[0].attn_conv);
  q4x_dflash_destroy(d);
  printf("  DFlash2: 5 layers, 32 / 8 heads of 128, ff 7680, a block of 8, window 2048, taps 5 .. 45\n");

  printf("  its keys, each past its kernels or another model's:\n");
  key("dflash2.embedding_length", 2048, "the target's");
  key("dflash2.vocab_size", 248000, "the target's");
  key("dflash2.target_block_count", 47, "the target's");
  key("dflash2.attention.key_length", 64, "head dim");
  key("dflash2.attention.head_count_kv", 7, "multiple");
  key("dflash2.conv.kernel", 3, "taps");
  key("dflash2.conv.group", 7, "divide");
  key("dflash2.selector.top_k", 17, "candidates");
  key("dflash2.block_size", Q4X_DFLASH_BLOCK_MAX + 1, "block");
  key("dflash2.mask_token_id", 248320, "vocabulary");
  key("dflash2.attention.sliding_window", Q4X_DFLASH_WINDOW_MAX + 1, "window");
  key("dflash2.block_count", Q4X_DFLASH_MAX_LAYERS + 1, "layers");
  key("dflash2.block_count", 4, "no role"); /* its fifth layer's tensors left over: refused, not ignored */
  GgufKv *taps = kv("dflash2.target_layers");
  int32_t *tl = (int32_t *)taps->v.items, t4 = tl[4], t1 = tl[1];
  tl[4] = 48, refused("a tap past the target's layers", "tap"), tl[4] = t4;
  tl[1] = 2, refused("taps out of order", "tap"), tl[1] = t1;
  char *arch = kv("general.architecture")->v.s, a0 = arch[0];
  arch[0] = 'x', refused("another architecture", "architecture"), arch[0] = a0;

  printf("  its tensors:\n");
  GgufTensor *q = tensor("blk.2.attn_q.weight");
  char n0 = q->name[0];
  q->name[0] = 'x', refused("a tensor missing (and one no role takes)", "blk.2.attn_q.weight"), q->name[0] = n0;
  const uint64_t d1 = q->dims[1];
  q->dims[1] = 2048, refused("a tensor of another shape", "shape"), q->dims[1] = d1;
  const uint32_t ty = q->type;
  q->type = T_BF16, refused("a matrix the matmul does not read", "type"), q->type = ty;
  GgufTensor *cv = tensor("blk.0.attn_conv.weight");
  cv->type = 8, refused("a conv kernel not F32", "type"), cv->type = T_F32;
  accepted();
  printf("  each refused, its cause named; the file as it was accepted again\n");
  q4x_weights_destroy(target);
  gguf_destroy(draft), gguf_destroy(model);
  printf("[test_q4x_dflash] ok\n");
  return 0;
}
