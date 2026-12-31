#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "chat_parse_impl.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/err.h"

/* a completion's blocks read back (osmos/text/chat_ink2.h): the markers read in shape, the bytes taken from text */

const char *const ichat_refused[] = {"<|endoftext|>",         "<|begin_of_text|>",    "<|message_user|>",
                                     "<|message_system|>",    "<|message_tool|>",     "<|content_xml|>",
                                     "<|content_tool_error|>", "<|content_image|>",    ICHAT_CALL_TEXT,
                                     ICHAT_MODEL,             ICHAT_THINKING,         ICHAT_TEXT,
                                     ICHAT_CALL,              NULL};

long ichat_header(const char *p, size_t n, IchatBlock *kind)
{
  if (!n)
    return ICHAT_HOLD;
  if (!p || !kind)
    return 0;
  size_t ws = 0;
  while (ws < n && cspan_is_ws(p[ws]))
    ws++;
  if (ws == n)
    return ICHAT_HOLD;
  const char *q = p + ws;
  const size_t rem = n - ws;
  static const struct
  {
    const char *lit;
    IchatBlock kind;
  } heads[] = {{ICHAT_MODEL ICHAT_THINKING, ICHAT_BLOCK_THINKING}, {ICHAT_MODEL ICHAT_TEXT, ICHAT_BLOCK_TEXT}};
  for (size_t i = 0; i < 2; i++)
  {
    if (cspan_starts_at(q, rem, heads[i].lit))
      return *kind = heads[i].kind, (long)(ws + strlen(heads[i].lit));
    if (cspan_begins(q, rem, heads[i].lit))
      return ICHAT_HOLD;
  }
  if (cspan_starts_at(q, rem, ICHAT_EOS) || cspan_begins(q, rem, ICHAT_EOS))
    return cspan_starts_at(q, rem, ICHAT_EOS) ? (*kind = ICHAT_BLOCK_END, 0) : ICHAT_HOLD;
  if (cspan_starts_at(q, rem, ICHAT_MODEL) && rem > strlen(ICHAT_MODEL)) /* a call's header: its kind, a name before it */
  {
    const size_t arem = rem - strlen(ICHAT_MODEL);
    const char *after = q + strlen(ICHAT_MODEL), *mark = memmem(after, arem, "<|", 2);
    const size_t left = mark ? arem - (size_t)(mark - after) : 0;
    const bool call = mark && (cspan_starts_at(mark, left, ICHAT_CALL) || cspan_starts_at(mark, left, ICHAT_CALL_TEXT));
    return *kind = call ? ICHAT_BLOCK_CALL : ICHAT_BLOCK_OTHER, 0;
  }
  if (cspan_starts_at(q, rem, ICHAT_MODEL) || cspan_begins(q, rem, ICHAT_MODEL))
    return ICHAT_HOLD;
  return *kind = ICHAT_BLOCK_OTHER, 0;
}

/* any special token's text in [p, p + n) of shape: a real one (the plain pieces' spellings defused) */
static bool special_in(const char *p, size_t n)
{
  static const char *const structural[] = {ICHAT_EOS, ICHAT_END};
  for (int k = 0; ichat_refused[k]; k++)
    if (memmem(p, n, ichat_refused[k], strlen(ichat_refused[k])))
      return true;
  for (int k = 0; k < 2; k++)
    if (memmem(p, n, structural[k], strlen(structural[k])))
      return true;
  return false;
}

static Span trim_spaces(Span s)
{
  while (s.n && *s.p == ' ')
    s.p++, s.n--;
  while (s.n && s.p[s.n - 1] == ' ')
    s.n--;
  return s;
}

/* validate and emit one tool call body {"name": ..., ["args": {...}|null]} matching header name */
static bool parse_call_json(const char *name, size_t name_n, const char *body, size_t body_n, JsonBuf *calls,
                            size_t *n_calls, bool *oom_out, char err[OSMOS_ERR])
{
  const Span hn = trim_spaces((Span){name, name_n});
  if (!chat_name_clean(hn.p, hn.n))
    return osmos_fail(err, "a call's header name holds control chars or '<'/'>'");
  char jerr[OSMOS_ERR] = "";
  Json *v = json_parse_within(body, body_n, CHAT_ARGS_BUDGET, NULL, jerr);
  if (!v)
  {
    if (oom_out && strstr(jerr, "out of memory"))
      *oom_out = true;
    return osmos_fail(err, "%s", strstr(jerr, "out of memory") ? "out of memory" : "a call's JSON does not parse");
  }
  const Json *nm_v = json_get(v, "name"), *args = json_get(v, "args");
  const Span jn = nm_v && nm_v->type == JSON_STRING ? trim_spaces((Span){nm_v->s, nm_v->len}) : (Span){"", 0};
  const bool args_ok = !args ? (v->n == 1) : (v->n == 2 && (args->type == JSON_OBJECT || args->type == JSON_NULL));
  if (v->type != JSON_OBJECT || !nm_v || nm_v->type != JSON_STRING || !args_ok || jn.n != hn.n ||
      memcmp(jn.p, hn.p, hn.n))
    return json_free(v), osmos_fail(err, "a call's JSON not {name, args} of its header's name");
  JsonBuf a = {0};
  if (args && args->type == JSON_OBJECT)
    json_dump(&a, args);
  else
    json_puts(&a, "{}");
  json_free(v);
  if (a.oom)
  {
    if (oom_out)
      *oom_out = true;
    return free(a.p), osmos_fail(err, "out of memory");
  }
  json_puts(calls, (*n_calls)++ ? ", " : "");
  chat_emit_call(calls, hn.p, hn.n, a.p, a.n);
  free(a.p);
  if (calls->oom && oom_out)
    *oom_out = true;
  return !calls->oom || osmos_fail(err, "out of memory");
}

bool ichat_parse_shaped(const char *text, const char *shape, size_t len, JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return osmos_fail(err, "no completion or output");
  const size_t ne = strlen(ICHAT_EOS), nm = strlen(ICHAT_MODEL);
  if (len < ne || memcmp(shape + len - ne, ICHAT_EOS, ne))
    return osmos_fail(err, "no end of turn");
  const size_t end = len - ne;
  JsonBuf reasoning = {0}, content = {0}, calls = {0};
  json_puts(&calls, "[");
  size_t at = 0, n_calls = 0;
  bool ok = true, called = false;
  while (ok && at < end)
  {
    while (at < end && cspan_is_ws(shape[at]) && cspan_is_ws(text[at]))
      at++;
    if (at == end)
      break;
    if (!cspan_starts_at(shape + at, end - at, ICHAT_MODEL))
    {
      ok = osmos_fail(err, "a block without its header");
      break;
    }
    at += nm;
    const char *k = memmem(shape + at, end - at, "<|content_", 10);
    if (!k)
    {
      ok = osmos_fail(err, "a block without its kind");
      break;
    }
    const size_t name0 = at, name_n = (size_t)(k - (shape + at));
    at = (size_t)(k - shape);
    const char *kinds[3] = {ICHAT_THINKING, ICHAT_TEXT, ICHAT_CALL};
    int kind = -1;
    for (int i = 0; i < 3; i++)
      if (cspan_starts_at(shape + at, end - at, kinds[i]))
        kind = i;
    if (kind < 0)
    {
      ok = osmos_fail(err, "a block of a kind the model does not write");
      break;
    }
    at += strlen(kinds[kind]);
    const char *e = memmem(shape + at, end - at, ICHAT_END, strlen(ICHAT_END));
    if (!e)
    {
      ok = osmos_fail(err, "a block without its end");
      break;
    }
    const size_t body0 = at, body_n = (size_t)(e - (shape + at));
    at = body0 + body_n + strlen(ICHAT_END);
    if (special_in(shape + body0, body_n) || special_in(shape + name0, name_n))
      ok = osmos_fail(err, "a special token in the text");
    else if ((kind == 2) != (name_n > 0))
      ok = osmos_fail(err, "a call's header names it; no other block's does");
    else if (called && kind != 2)
      continue; /* the stream stops at the first call: text past it reaches neither reply, the calls reach both */
    else if (kind == 0)
      json_put(&reasoning, text + body0, body_n);
    else if (kind == 1)
      json_put(&content, text + body0, body_n);
    else
      ok = parse_call_json(text + name0, name_n, text + body0, body_n, &calls, &n_calls, NULL, err), called = true;
  }
  if (ok)
  {
    json_puts(&calls, "]");
    chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
    ok = !(out->oom || reasoning.oom || content.oom || calls.oom) || osmos_fail(err, "out of memory");
  }
  free(reasoning.p), free(content.p), free(calls.p);
  return ok;
}

bool ichat_parse(const char *text, size_t len, JsonBuf *out, char err[OSMOS_ERR])
{
  return ichat_parse_shaped(text, text, len, out, err);
}

void ichat_loose(const char *text, const char *shape, size_t len, JsonBuf *out)
{
  if (!out)
    return;
  if (!text || !shape)
  {
    out->oom = true;
    return;
  }
  JsonBuf reasoning = {0}, content = {0}, calls = {0};
  json_puts(&calls, "[");
  const size_t ne = strlen(ICHAT_EOS), nm = strlen(ICHAT_MODEL), nc = strlen(ICHAT_CALL), nend = strlen(ICHAT_END);
  if (len >= ne && !memcmp(shape + len - ne, ICHAT_EOS, ne))
    len -= ne;
  size_t at = 0, n_calls = 0;
  bool oom = false;
  while (at < len)
  {
    IchatBlock kind;
    const long h = ichat_header(shape + at, len - at, &kind);
    if (h <= 0 || (kind != ICHAT_BLOCK_THINKING && kind != ICHAT_BLOCK_TEXT))
      break;
    at += (size_t)h;
    const char *e = memmem(shape + at, len - at, ICHAT_END, nend);
    const size_t n = e ? (size_t)(e - (shape + at)) : len - at;
    json_put(kind == ICHAT_BLOCK_THINKING ? &reasoning : &content, text + at, n);
    at += n + (e ? nend : 0);
  }
  while (at < len)
  {
    while (at < len && cspan_is_ws(shape[at]) && cspan_is_ws(text[at]))
      at++;
    if (at >= len)
      break;
    IchatBlock kind;
    const long h = ichat_header(shape + at, len - at, &kind);
    if (h > 0 && (kind == ICHAT_BLOCK_THINKING || kind == ICHAT_BLOCK_TEXT))
    {
      /* a block past a call: dropped, as in ichat_parse_shaped */
      const char *e = memmem(shape + at + h, len - at - (size_t)h, ICHAT_END, nend);
      if (!e || special_in(shape + at + h, (size_t)(e - (shape + at + h))))
        break;
      at = (size_t)(e - shape) + nend;
      continue;
    }
    if (h != 0 || kind != ICHAT_BLOCK_CALL)
      break;
    if (!cspan_starts_at(shape + at, len - at, ICHAT_MODEL))
      break;
    const size_t name0 = at + nm;
    const char *k = memmem(shape + name0, len - name0, "<|content_", 10);
    if (!k)
      break;
    const size_t name_n = (size_t)(k - (shape + name0));
    const size_t kpos = (size_t)(k - shape);
    if (!name_n || !cspan_starts_at(shape + kpos, len - kpos, ICHAT_CALL))
      break;
    const size_t body0 = kpos + nc;
    const char *e = memmem(shape + body0, len - body0, ICHAT_END, nend);
    if (!e)
      break;
    const size_t body_n = (size_t)(e - (shape + body0));
    if (special_in(shape + body0, body_n) || special_in(shape + name0, name_n))
      break;
    char ignored[OSMOS_ERR] = "";
    if (!parse_call_json(text + name0, name_n, text + body0, body_n, &calls, &n_calls, &oom, ignored))
      break;
    at = body0 + body_n + nend;
  }
  json_puts(&calls, "]");
  if (reasoning.oom || content.oom || calls.oom || oom)
    out->oom = true;
  else
    chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
  free(reasoning.p), free(content.p), free(calls.p);
}
