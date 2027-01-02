/* LFM3's weights (osmos/lfm3/forward.h): every tensor in a role (name, shape, type, byte size), none left over */
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf_meta.h"
#include "osmos/err.h"
#include "osmos/lfm3/forward.h"
#include "osmos/model/qtype.h"

#define ARCH "lfm3"
#define UNROTATED 1e30f /* rope_freqs' factor on a pair the full layers leave unrotated (the zero tail) */

typedef struct Find
{
  const Gguf *g;
  bool *taken;
  char *err;
  bool has_matrix_type;
  uint32_t matrix_type; /* the file's matrices' one type: the first matrix's */
} Find;

/* a tensor by name, its ggml dims (cols first; d1 0: a vector) as asked; a matrix (matrix) the file's one matrix type
   and one the matvec takes (excluding NVFP4 which requires separate tensor scales), else F32 */
static bool find(Find *f, const char *name, uint64_t d0, uint64_t d1, bool matrix, const GgufTensor **t)
{
  const uint64_t want[2] = {d0, d1};
  const int nd = d1 ? 2 : 1;
  const uint32_t path = matrix ? QTYPE_MV : 0u;
  const uint64_t mask = matrix ? 0ull : (1ull << QTYPE_F32);
  const GgufTensor *x = gguf_claim_tensor(f->g, f->taken, name, want, nd, path, mask, f->err);
  if (!x)
    return false;
  if (matrix)
  {
    if (x->type == QTYPE_NVFP4)
      return osmos_fail(f->err, "%s: NVFP4 matrices require tensor scales (not supported by LFM3)", name);
    if (!f->has_matrix_type)
      f->has_matrix_type = true, f->matrix_type = x->type;
    if (x->type != f->matrix_type)
      return osmos_fail(f->err, "%s: of another type than the file's other matrices", name);
  }
  *t = x;
  return true;
}

static bool pread_all(int fd, void *buf, size_t n, off_t off)
{
  uint8_t *p = buf;
  size_t done = 0;
  while (done < n)
  {
    const ssize_t r = pread(fd, p + done, n - done, off + (off_t)done);
    if (r < 0)
    {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (r == 0)
      return false;
    done += (size_t)r;
  }
  return true;
}

/* rope_freqs: the rotated pairs (a factor 1) first, then the unrotated (finite and at least UNROTATED) */
static bool rope_pairs(Find *f, const GgufTensor *t, int *pairs)
{
  float v[LFM3_HEAD_DIM / 2];
  const int fd = open(f->g->paths[t->file], O_RDONLY);
  const bool got = fd >= 0 && pread_all(fd, v, sizeof v, (off_t)t->offset);
  if (fd >= 0)
    close(fd);
  if (!got)
    return osmos_fail(f->err, "%s: %s", t->name, "not read");
  int p = 0;
  while (p < LFM3_HEAD_DIM / 2 && v[p] == 1.0f)
    p++;
  for (int i = p; i < LFM3_HEAD_DIM / 2; i++)
    if (!isfinite(v[i]) || !(v[i] >= UNROTATED))
      return osmos_fail(f->err, "%s: %s", t->name, "a factor neither 1 (rotated) nor finite unrotated (>= 1e30)");
  *pairs = p;
  return p > 0 || osmos_fail(f->err, "%s: %s", t->name, "no pair rotated");
}

Lfm3Weights *lfm3_weights_create(const Gguf *model, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!model)
    return osmos_fail(err, "%s: no model", ARCH), NULL;
  Lfm3Weights *w = calloc(1, sizeof *w);
  bool *taken = model->n_tensors ? calloc(model->n_tensors, sizeof *taken) : NULL;
  if (!w || (model->n_tensors && !taken))
    return free(w), free(taken), osmos_fail(err, "%s: %s", ARCH, "out of memory"), NULL;
  w->model = model;
  Lfm3Geometry *g = &w->geo;
  Find f = {model, taken, err, false, 0};
  bool ok = lfm3_geometry(model, g, err);
  const uint64_t D = (uint64_t)g->n_embd, ff = (uint64_t)g->n_ff, hd = (uint64_t)g->head_dim;
  const uint64_t H = (uint64_t)g->n_heads, q = H * hd, kv = (uint64_t)g->n_kv_heads * hd;
  if (ok)
  {
    const GgufTensor *e = gguf_tensor(model, "token_embd.weight");
    const uint64_t edims[2] = {D, 1};
    if (!e)
      ok = osmos_fail(err, "token_embd.weight: not in the model");
    else if (e->n_dims == 2 && e->dims[1] > INT_MAX)
      ok = osmos_fail(err, "token_embd.weight: invalid shape (expected %llu x [1..INT_MAX])", (unsigned long long)D);
    else if (!gguf_check_tensor(e, "token_embd.weight", edims, 2, 1, "vocabulary is empty", QTYPE_EMBED, 0ull, err))
      ok = false;
    else
      g->n_vocab = (int)e->dims[1], w->embd = e, taken[e - model->tensors] = true;
  }
  ok = ok && find(&f, "output_norm.weight", D, 0, false, &w->out_norm) &&
       find(&f, "rope_freqs.weight", hd / 2, 0, false, &w->rope_freqs) && rope_pairs(&f, w->rope_freqs, &g->rope_pairs);
  char n[96];
#define T(name, d0, d1, matrix, field) (snprintf(n, sizeof n, "blk.%d." name, l), find(&f, n, d0, d1, matrix, &L->field))
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    Lfm3Layer *L = &w->layer[l];
    ok = T("attn_norm.weight", D, 0, false, attn_norm) && T("post_attention_norm.weight", D, 0, false, post_attn_norm) &&
         T("ffn_norm.weight", D, 0, false, ffn_norm) && T("post_ffw_norm.weight", D, 0, false, post_ffn_norm) &&
         T("ffn_gate.weight", D, ff, true, ffn_gate) && T("ffn_up.weight", D, ff, true, ffn_up) &&
         T("ffn_down.weight", ff, D, true, ffn_down);
    if (ok && g->kind[l] == LFM3_CONV)
      ok = T("shortconv.in_proj.weight", D, 3 * D, true, in_proj) &&
           T("shortconv.conv.weight", (uint64_t)g->conv_taps, D, false, conv) &&
           T("shortconv.out_proj.weight", D, D, true, out_proj);
    else if (ok)
      ok = T("attn_q.weight", D, q, true, q) && T("attn_k.weight", D, kv, true, k) && T("attn_v.weight", D, kv, true, v) &&
           T("attn_q_norm.weight", hd, 0, false, q_norm) && T("attn_k_norm.weight", hd, 0, false, k_norm) &&
           T("attn_gate.weight", D, H, true, gate) && T("attn_output.weight", q, D, true, out);
  }
#undef T
  ok = ok && gguf_check_unclaimed(model, taken, NULL, NULL, "a tensor no role takes", err);
  free(taken);
  if (!ok)
    return free(w), NULL;
  return w;
}

void lfm3_weights_destroy(Lfm3Weights *w) { free(w); }
