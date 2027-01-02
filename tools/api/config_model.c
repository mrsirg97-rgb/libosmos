/* Build a Config directly from a GGUF file + minimal --model companion flags (config.h) */
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config_impl.h"
#include "dialect.h"
#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/run/engine.h"
#include "osmos/text/cascade_limits.h"

#define MODEL_CTX_MIN 4096u
#define MODEL_CTX_MAX 1048576u
#define MODEL_CTX_FALLBACK 32768u
#define SHARD_DIGITS_MAX 6u

static bool copy_opt(const char *src, char *dst, size_t cap, const char *flag, char *err)
{
  if (!src || !src[0])
    return osmos_fail(err, "%s: non-empty path required", flag);
  const size_t n = strlen(src);
  if (n >= cap)
    return osmos_fail(err, "%s: path too long", flag);
  memcpy(dst, src, n + 1);
  return true;
}

static bool parse_parallel(const char *s, unsigned *out, char *err)
{
  if (!s || s[0] < '0' || s[0] > '9')
    return osmos_fail(err, "--parallel: an integer from 1 to %d", OSMOS_MAX_LANES);
  errno = 0;
  char *end = NULL;
  const long v = strtol(s, &end, 10);
  if (errno || *end || v < 1 || v > OSMOS_MAX_LANES)
    return osmos_fail(err, "--parallel: an integer from 1 to %d", OSMOS_MAX_LANES);
  *out = (unsigned)v;
  return true;
}

static bool is_digits(const char *s, size_t n)
{
  if (!n || n > SHARD_DIGITS_MAX)
    return false;
  for (size_t i = 0; i < n; i++)
    if (s[i] < '0' || s[i] > '9')
      return false;
  return true;
}

/* strip trailing "-NNNNN-of-NNNNN" shard suffix from a GGUF stem when present */
static size_t strip_shard_suffix(const char *s, size_t len)
{
  size_t b = len;
  while (b > 0 && s[b - 1] >= '0' && s[b - 1] <= '9')
    b--;
  if (!is_digits(s + b, len - b) || b < 4 || memcmp(s + b - 4, "-of-", 4) != 0)
    return len;
  const size_t end_a = b - 4;
  size_t a = end_a;
  while (a > 0 && s[a - 1] >= '0' && s[a - 1] <= '9')
    a--;
  if (!is_digits(s + a, end_a - a) || a == 0 || s[a - 1] != '-')
    return len;
  return a - 1;
}

static void derive_pack(const char *path, const char *arch, char out[64])
{
  const char *sl = strrchr(path, '/');
  const char *base = sl ? sl + 1 : path;
  size_t len = strlen(base);
  if (len > 5 && tolower((unsigned char)base[len - 5]) == '.' && tolower((unsigned char)base[len - 4]) == 'g' &&
      tolower((unsigned char)base[len - 3]) == 'g' && tolower((unsigned char)base[len - 2]) == 'u' &&
      tolower((unsigned char)base[len - 1]) == 'f')
    len -= 5;
  len = strip_shard_suffix(base, len);

  size_t n = 0;
  bool prev_dash = false;
  for (size_t i = 0; i < len && n + 1 < 64; i++)
  {
    const unsigned char ch = (unsigned char)base[i];
    const bool safe = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
                      ch == '.' || ch == '_' || ch == '-';
    if (safe)
    {
      if ((ch == '-' || ch == '.') && n == 0)
        continue;
      if (ch == '-' && prev_dash)
        continue;
      out[n++] = (char)ch;
      prev_dash = (ch == '-');
    }
    else if (n > 0 && !prev_dash)
    {
      out[n++] = '-';
      prev_dash = true;
    }
  }
  while (n > 0 && (out[n - 1] == '-' || out[n - 1] == '.'))
    n--;
  out[n] = '\0';
  if (!out[0])
    snprintf(out, 64, "%.63s", arch);
}

static unsigned read_context_length(const Gguf *g, const char *arch, bool is_cascade3)
{
  char key[128];
  int64_t v = 0;
  snprintf(key, sizeof key, "%s.context_length", arch);
  if (!gguf_int(gguf_kv(g, key), 0, &v) || v <= 0)
  {
    snprintf(key, sizeof key, "%s.rope.scaling.original_context_length", arch);
    if (!gguf_int(gguf_kv(g, key), 0, &v) || v <= 0)
      v = (int64_t)MODEL_CTX_FALLBACK;
  }
  const unsigned hi = is_cascade3 ? CASCADE_MAX_CONTEXT : MODEL_CTX_MAX;
  if (v < (int64_t)MODEL_CTX_MIN)
    return MODEL_CTX_MIN;
  if (v > (int64_t)hi)
    return hi;
  return (unsigned)v;
}

bool config_from_model(const ConfigModelOpts *opts, Config *c, char err[OSMOS_ERR])
{
  memset(c, 0, sizeof *c);
  c->parallel = 1, c->top_p = 1;
  if (!opts || !copy_opt(opts->model, c->model, sizeof c->model, "--model", err))
    return false;
  if (opts->q8_dense && opts->q5k_dense)
    return osmos_fail(err, "--q8-dense and --q5k-dense cannot both be set");
  if (opts->int4 && opts->int4_dense)
    return osmos_fail(err, "--int4 and --int4-dense cannot both be set");
  if (opts->kv_q8 && opts->kv_q4)
    return osmos_fail(err, "--kv-q8 and --kv-q4 cannot both be set");
  if (opts->parallel_arg && !parse_parallel(opts->parallel_arg, &c->parallel, err))
    return false;
  if (opts->served_name &&
      !config_set_served_name(c, opts->served_name, strlen(opts->served_name), "--served-name", err))
    return false;
  if (opts->engram && !copy_opt(opts->engram, c->engram, sizeof c->engram, "--engram", err))
    return false;
  if (opts->drafter && !copy_opt(opts->drafter, c->drafter, sizeof c->drafter, "--drafter", err))
    return false;
  if (opts->overlay && !copy_opt(opts->overlay, c->overlay, sizeof c->overlay, "--overlay", err))
    return false;
  if (opts->vision && !copy_opt(opts->vision, c->vision_mmproj, sizeof c->vision_mmproj, "--vision", err))
    return false;
  if (opts->stream_ngram)
    c->stream_ngram = true, c->stream_ngram_set = true;
  if (opts->q8_dense)
    c->dense_quant = OSMOS_DQ_Q8;
  else if (opts->q5k_dense)
    c->dense_quant = OSMOS_DQ_Q5K;
  if (opts->int4)
    c->int4 = true;
  else if (opts->int4_dense)
    c->int4 = true, c->int4_dense = true;
  c->kv_q8 = opts->kv_q8;
  c->kv_q4 = opts->kv_q4;

  Gguf *g = gguf_header(c->model, err);
  if (!g)
    return false;
  const char *arch = gguf_arch(g);
  const GgufKv *tmpl = gguf_kv(g, "tokenizer.chat_template");
  const GgufKv *pre = gguf_kv(g, "tokenizer.ggml.pre");
  DialectStore d_store;
  const Dialect *d = arch ? dialect_resolve(arch, pre && pre->type == GGUF_STRING ? pre->v.s : NULL,
                                            tmpl && tmpl->type == GGUF_STRING ? tmpl->v.s : NULL, &d_store)
                          : NULL;
  if (!d)
  {
    osmos_fail(err,
               "model %.128s: unsupported architecture %.64s "
               "(supported: deepseek41, qwen4exp, lfm3, minicpm5_moe, inkling2, inkling2_loop, hy_v4_flash, "
               "mistral5, muse-glimmer, nemotron_h_moe)",
               c->model, arch ? arch : "(none)");
    gguf_destroy(g);
    return false;
  }
  const bool is_c3 = !strcmp(d->arch, "nemotron_h_moe");
  c->max_context = read_context_length(g, arch, is_c3);
  /* Default --no-slots for direct GGUF serving so read-only / shared model folders are never written to; Cascade 3
     has no disk slots and refuses slots_off. */
  c->slots_off = !is_c3;
  derive_pack(c->model, arch, c->pack);
  gguf_destroy(g);
  return true;
}
