/* LFM3's weights (osmos/lfm3/forward.h) on osmos1.7b's Q4_0 and BF16 files: the geometry its metadata says, each
   layer's kind its tensors, every matrix the file's one type; then the Q4_0 file edited in memory - another
   architecture, a role's tensor missing, of another shape or type, one matrix of another type than the rest, a
   convolution past the kernel's taps, a layer the metadata calls a convolution with attention's tensors - each
   refused, its cause named. OSMOS_TEST_LFM3 / OSMOS_TEST_LFM3_BF16 (default ~/Models/osmos1.7b's); skipped without
   (said, then 0) */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define model gw_model
#include "gguf_writer.h"
#undef model
#include "osmos/err.h"
#include "osmos/lfm3/forward.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"

#define Q4_0_FILE "Models/osmos1.7b/osmos1.7b-Q4_0.gguf"
#define BF16_FILE "Models/osmos1.7b/osmos1.7b-BF16.gguf"
#define T_F32 0
#define T_Q4_0 2
#define T_Q8_0 8
#define T_BF16 30

static Gguf *model;

static GgufTensor *tensor(const char *name)
{
  GgufTensor *t = (GgufTensor *)gguf_tensor(model, name);
  assert(t);
  return t;
}

static GgufKv *kv(const char *key)
{
  GgufKv *k = (GgufKv *)gguf_kv(model, key);
  assert(k);
  return k;
}

static void refused(const char *what, const char *needle)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Lfm3Weights *w = lfm3_weights_create(model, err);
  if (w || !strstr(err, needle))
  {
    printf("  %s: %s (err \"%s\", wanted \"%s\")\n", what, w ? "ACCEPTED" : "wrong reason", err, needle);
    exit(1);
  }
  printf("    %-52s -> %s\n", what, err);
}

static Gguf *open_file(const char *env, const char *fallback)
{
  char home[512];
  snprintf(home, sizeof home, "%s/%s", getenv("HOME") ? getenv("HOME") : "", fallback);
  const char *path = getenv(env) ? getenv(env) : home;
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(path, err);
  if (!g)
    printf("  %s: not on this machine, skipped (%s)\n", path, err);
  return g;
}

/* the file's own facts, read here apart from lfm3_geometry: the layers' kinds by head_count_kv and the window
   pattern, the rotated pairs by rope_freqs */
static void test_geometry(const Lfm3Weights *w)
{
  const Lfm3Geometry *g = &w->geo;
  assert(g->n_layers == 24 && g->n_embd == 2048 && g->n_ff == 7680 && g->n_vocab == 128000);
  assert(g->n_heads == 16 && g->n_kv_heads == 4 && g->head_dim == 128);
  assert(g->conv_taps == 7 && g->window == 256 && g->rope_pairs == 32 && g->native_ctx == 262144);
  assert(fabsf(g->rms_eps - 1e-5f) < 1e-9f && g->rope_base == 1e6f && g->rope_base_swa == 1e4f);
  int conv = 0, full = 0, sliding = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    const Lfm3Kind want = l % 4 == 2 ? LFM3_FULL : l % 4 == 0 && l ? LFM3_SLIDING : LFM3_CONV;
    assert(g->kind[l] == want);
    conv += want == LFM3_CONV, full += want == LFM3_FULL, sliding += want == LFM3_SLIDING;
  }
  assert(conv == 13 && full == 6 && sliding == 5);
  printf("  geometry: 24 layers (13 conv, 6 full, 5 sliding), D 2048, ff 7680, 16 / 4 heads of 128, conv 7 taps, "
         "window 256, 32 of 64 pairs rotated\n");
}

/* each layer's tensors its kind's, the other kind's NULL; every matrix `type`; the head the embedding (tied, BF16) */
static void test_roles(const Lfm3Weights *w, uint32_t type)
{
  const Lfm3Geometry *g = &w->geo;
  assert(w->embd && w->out_norm && w->rope_freqs && w->embd->type == T_BF16);
  for (int l = 0; l < g->n_layers; l++)
  {
    const Lfm3Layer *L = &w->layer[l];
    assert(L->attn_norm && L->post_attn_norm && L->ffn_norm && L->post_ffn_norm && L->ffn_gate && L->ffn_up &&
           L->ffn_down);
    const bool conv = g->kind[l] == LFM3_CONV;
    assert(conv == !!L->in_proj && conv == !!L->conv && conv == !!L->out_proj);
    assert(!conv == !!L->q && !conv == !!L->k && !conv == !!L->v && !conv == !!L->q_norm && !conv == !!L->k_norm &&
           !conv == !!L->gate && !conv == !!L->out);
    const GgufTensor *m[] = {L->ffn_gate, L->ffn_up, L->ffn_down, conv ? L->in_proj : L->q,
                             conv ? L->out_proj : L->out, conv ? L->out_proj : L->k, conv ? L->out_proj : L->gate};
    for (size_t i = 0; i < sizeof m / sizeof *m; i++)
      assert(m[i]->type == type);
  }
  printf("  roles: each layer its kind's tensors, the other's none; every matrix type %u; the head the embedding\n",
         type);
}

static void test_refusals(void)
{
  GgufKv *arch = kv("general.architecture");
  arch->v.s[3] = '2';
  refused("another architecture (lfm2)", "architecture");
  arch->v.s[3] = '3';

  GgufTensor *t = tensor("blk.2.attn_gate.weight");
  t->name[0] = 'X';
  refused("a role's tensor missing (blk.2.attn_gate)", "blk.2.attn_gate.weight");
  t->name[0] = 'b';

  t = tensor("blk.4.attn_k.weight");
  const uint64_t d1 = t->dims[1];
  t->dims[1] = d1 / 2;
  refused("a matrix of another shape (blk.4.attn_k)", "blk.4.attn_k.weight");
  t->dims[1] = d1;

  t = tensor("blk.0.ffn_norm.weight");
  t->type = T_BF16;
  refused("a norm not F32 (blk.0.ffn_norm)", "blk.0.ffn_norm.weight");
  t->type = T_F32;

  t = tensor("blk.6.ffn_down.weight");
  t->type = T_Q8_0;
  refused("one matrix of another type than the rest (blk.6.ffn_down)", "blk.6.ffn_down.weight");
  t->type = T_Q4_0;

  GgufKv *taps = kv("lfm3.shortconv.l_cache");
  const uint64_t taps0 = taps->v.u;
  taps->v.u = 9;
  refused("a convolution past the kernel's taps (9)", "taps");
  taps->v.u = taps0;

  GgufKv *heads_kv = kv("lfm3.attention.head_count_kv");
  if (heads_kv->type == GGUF_ARRAY)
  {
    int32_t *items = heads_kv->v.items;
    const int32_t old = items[2];
    items[2] = 0;
    refused("layer 2 called a convolution, attention's tensors", "blk.2.");
    items[2] = old;
  }

  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Lfm3Weights *w = lfm3_weights_create(model, err);
  if (!w)
  {
    printf("  restored file refused: %s\n", err);
    exit(1);
  }
  lfm3_weights_destroy(w);
}

static void test_synthetic_f16_and_embed(void)
{
  assert(mkdtemp(dir) != NULL);
  const uint64_t D = 64, FF = 64, V = 64, H = 2, KV = 2, HD = LFM3_HEAD_DIM, TAPS = 4;
  Buf kvs = {0};
  int nk = 0;
  /* minimal 1-layer attention LFM3 model with F16 matrices + variable embedding qtype */
  str(&kvs, "general.architecture"), u32(&kvs, GGUF_STRING), str(&kvs, "lfm3"), nk++;
  str(&kvs, "lfm3.block_count"), u32(&kvs, GGUF_UINT32), u32(&kvs, 1), nk++;
  str(&kvs, "lfm3.embedding_length"), u32(&kvs, GGUF_UINT32), u32(&kvs, (uint32_t)D), nk++;
  str(&kvs, "lfm3.feed_forward_length"), u32(&kvs, GGUF_UINT32), u32(&kvs, (uint32_t)FF), nk++;
  str(&kvs, "lfm3.context_length"), u32(&kvs, GGUF_UINT32), u32(&kvs, 4096), nk++;
  str(&kvs, "lfm3.attention.head_count"), u32(&kvs, GGUF_UINT32), u32(&kvs, (uint32_t)H), nk++;
  str(&kvs, "lfm3.attention.key_length"), u32(&kvs, GGUF_UINT32), u32(&kvs, (uint32_t)HD), nk++;
  str(&kvs, "lfm3.attention.value_length"), u32(&kvs, GGUF_UINT32), u32(&kvs, (uint32_t)HD), nk++;
  str(&kvs, "lfm3.rope.dimension_count"), u32(&kvs, GGUF_UINT32), u32(&kvs, (uint32_t)HD), nk++;
  str(&kvs, "lfm3.attention.head_count_kv"), u32(&kvs, GGUF_ARRAY), u32(&kvs, GGUF_UINT32), u64(&kvs, 1),
      u32(&kvs, (uint32_t)KV), nk++;
  str(&kvs, "lfm3.attention.sliding_window"), u32(&kvs, GGUF_UINT32), u32(&kvs, 256), nk++;
  str(&kvs, "lfm3.attention.sliding_window_pattern"), u32(&kvs, GGUF_ARRAY), u32(&kvs, GGUF_BOOL), u64(&kvs, 1),
      put(&kvs, (const uint8_t[]){0}, 1), nk++;
  str(&kvs, "lfm3.shortconv.l_cache"), u32(&kvs, GGUF_UINT32), u32(&kvs, (uint32_t)TAPS), nk++;
  uint32_t fbits = 0;
  float fv = 1e-5f;
  memcpy(&fbits, &fv, 4);
  str(&kvs, "lfm3.attention.layer_norm_rms_epsilon"), u32(&kvs, GGUF_FLOAT32), u32(&kvs, fbits), nk++;
  fv = 1e6f, memcpy(&fbits, &fv, 4);
  str(&kvs, "lfm3.rope.freq_base"), u32(&kvs, GGUF_FLOAT32), u32(&kvs, fbits), nk++;
  fv = 1e4f, memcpy(&fbits, &fv, 4);
  str(&kvs, "lfm3.rope.freq_base_swa"), u32(&kvs, GGUF_FLOAT32), u32(&kvs, fbits), nk++;

  Spec ts[20];
  int nt = 0;
#define ADD(nm, ty, nd, a, b)                                                                                          \
  ts[nt++] = (Spec){nm, ty, nd, {a, b, 0, 0}, gguf_bytes(ty, (a) * ((nd) > 1 ? (b) : 1))}
  ADD("token_embd.weight", QTYPE_F16, 2, D, V);
  ADD("output_norm.weight", QTYPE_F32, 1, D, 0);
  ADD("rope_freqs.weight", QTYPE_F32, 1, HD / 2, 0);
  ADD("blk.0.attn_norm.weight", QTYPE_F32, 1, D, 0);
  ADD("blk.0.post_attention_norm.weight", QTYPE_F32, 1, D, 0);
  ADD("blk.0.ffn_norm.weight", QTYPE_F32, 1, D, 0);
  ADD("blk.0.post_ffw_norm.weight", QTYPE_F32, 1, D, 0);
  ADD("blk.0.ffn_gate.weight", QTYPE_F16, 2, D, FF);
  ADD("blk.0.ffn_up.weight", QTYPE_F16, 2, D, FF);
  ADD("blk.0.ffn_down.weight", QTYPE_F16, 2, FF, D);
  ADD("blk.0.attn_q.weight", QTYPE_F16, 2, D, H * HD);
  ADD("blk.0.attn_k.weight", QTYPE_F16, 2, D, KV * HD);
  ADD("blk.0.attn_v.weight", QTYPE_F16, 2, D, KV * HD);
  ADD("blk.0.attn_q_norm.weight", QTYPE_F32, 1, HD, 0);
  ADD("blk.0.attn_k_norm.weight", QTYPE_F32, 1, HD, 0);
  ADD("blk.0.attn_gate.weight", QTYPE_F16, 2, D, H);
  ADD("blk.0.attn_output.weight", QTYPE_F16, 2, H * HD, D);
#undef ADD

  Buf b = gw_model(ts, nt, 32, 0, 0, &kvs, (uint64_t)nk);
  char path[512];
  snprintf(path, sizeof path, "%s", write_file("lfm3_synth.gguf", &b));
  free(kvs.b), free(b.b);

  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(path, err);
  assert(g != NULL);
  /* write valid rope_freqs = 1.0f into the backing file at rope_freqs.weight offset */
  const GgufTensor *rf = gguf_tensor(g, "rope_freqs.weight");
  assert(rf != NULL);
  FILE *fp = fopen(path, "r+b");
  assert(fp != NULL);
  assert(fseek(fp, (long)rf->offset, SEEK_SET) == 0);
  float ones[LFM3_HEAD_DIM / 2];
  for (int i = 0; i < LFM3_HEAD_DIM / 2; i++)
    ones[i] = 1.0f;
  assert(fwrite(ones, sizeof ones, 1, fp) == 1);
  fclose(fp);

  /* F16 matrices + F16, Q4_0, Q6_K, F32 embeddings accepted via QTYPE_EMBED */
  GgufTensor *emb = (GgufTensor *)gguf_tensor(g, "token_embd.weight");
  assert(emb != NULL);
  const uint32_t ok_types[] = {QTYPE_F16, QTYPE_Q4_0, QTYPE_F32, QTYPE_IQ4_NL, QTYPE_BF16, QTYPE_Q8_0};
  for (size_t i = 0; i < sizeof ok_types / sizeof *ok_types; i++)
  {
    emb->type = ok_types[i];
    emb->bytes = gguf_bytes(ok_types[i], D * V);
    osmos_clear(err);
    Lfm3Weights *w = lfm3_weights_create(g, err);
    if (!w)
    {
      fprintf(stderr, "synthetic lfm3 embed type %u refused: %s\n", ok_types[i], err);
      exit(1);
    }
    lfm3_weights_destroy(w);
  }
  /* Non-QTYPE_EMBED types (NVFP4, I32) refused on token_embd.weight */
  const uint32_t bad_types[] = {QTYPE_NVFP4, QTYPE_I32};
  for (size_t i = 0; i < sizeof bad_types / sizeof *bad_types; i++)
  {
    emb->type = bad_types[i];
    emb->bytes = gguf_bytes(bad_types[i], D * V);
    osmos_clear(err);
    Lfm3Weights *w = lfm3_weights_create(g, err);
    assert(w == NULL && err[0] != '\0');
  }
  gguf_destroy(g);
  unlink(path);
  rmdir(dir);
  printf("  synthetic lfm3 F16 matrices + QTYPE_EMBED (F16/Q4_0/F32/IQ4_NL/BF16/Q8_0) ok\n");
}

int main(void)
{
  printf("[test_lfm3_weights] start\n");
  {
    char nerr[OSMOS_ERR] = "";
    Lfm3Geometry g;
    assert(!lfm3_geometry(NULL, &g, nerr) && nerr[0]);
    assert(!lfm3_geometry(NULL, NULL, NULL));
    osmos_clear(nerr);
    assert(!lfm3_weights_create(NULL, nerr) && nerr[0]);
    assert(!lfm3_weights_create(NULL, NULL));
  }
  test_synthetic_f16_and_embed();
  model = open_file("OSMOS_TEST_LFM3", Q4_0_FILE);
  if (!model)
    return printf("[test_lfm3_weights] ok\n"), 0; /* a host test's skip: its runner takes 0 alone (test_ink2_weights') */
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Lfm3Weights *w = lfm3_weights_create(model, err);
  if (!w)
  {
    printf("  refused: %s\n", err);
    return 1;
  }
  test_geometry(w);
  test_roles(w, T_Q4_0);
  lfm3_weights_destroy(w);
  test_refusals();
  gguf_destroy(model);

  model = open_file("OSMOS_TEST_LFM3_BF16", BF16_FILE);
  if (model)
  {
    osmos_clear(err);
    w = lfm3_weights_create(model, err);
    if (!w)
    {
      printf("  BF16 refused: %s\n", err);
      return 1;
    }
    test_geometry(w);
    test_roles(w, T_BF16);
    lfm3_weights_destroy(w);
    gguf_destroy(model);
  }
  printf("[test_lfm3_weights] ok\n");
  return 0;
}
