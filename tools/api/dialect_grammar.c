/* Per-dialect constrained decoding grammar driver & tool extraction (dialect_grammar.h) */
#include "dialect_grammar_impl.h"

#include "chat_common.h"
#include "chat_impl.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/text/chat_lfm3.h"
#include "osmos/text/chat_m5.h"
#include "osmos/text/chat_mc5.h"
#include "osmos/text/chat_muse.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/text/schema_grammar.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DG_TAG_MAX 32 /* tokens in a tag */

static bool family_of(const Dialect *d, FamilyKind *out)
{
  if (!d || !d->arch)
    return false;
  if (!strcmp(d->arch, "hy_v4_flash"))
    return *out = FAM_HY4, true;
  if (!strcmp(d->arch, "qwen4exp") || !strcmp(d->arch, "lfm3"))
    return *out = FAM_QWEN, true;
  if (!strcmp(d->arch, "deepseek41"))
    return *out = FAM_DS4, true;
  if (!strcmp(d->arch, "minicpm5_moe"))
    return *out = FAM_MC5, true;
  if (!strcmp(d->arch, "mistral5"))
    return *out = FAM_M5, true;
  if (!strcmp(d->arch, "inkling2") || !strcmp(d->arch, "inkling2_loop"))
    return *out = FAM_INK2, true;
  if (!strcmp(d->arch, "muse-glimmer"))
    return *out = FAM_MUSE, true;
  return false;
}

/* ---- Normalized Tool Extraction ---- */

static void tool_list_free(ToolList *tl)
{
  if (!tl)
    return;
  for (size_t i = 0; i < tl->n; i++)
    free(tl->items[i].owned_name);
  free(tl->items);
  tl->items = NULL;
  tl->n = 0;
}

static bool tool_list_push(ToolList *tl, const char *name, char *owned_name, const Json *params, bool strict)
{
  ToolSpec *ni = realloc(tl->items, (tl->n + 1u) * sizeof *ni);
  if (!ni)
    return free(owned_name), false;
  tl->items = ni;
  tl->items[tl->n++] = (ToolSpec){name, owned_name, params, strict};
  return true;
}

/* Validate a tool name against the dialect parser's syntax & reserved-recipient rules (fail closed -> HTTP 400) */
static bool tool_name_ok(FamilyKind fam, const char *s, size_t n)
{
  if (!n || s[0] == ' ' || s[n - 1u] == ' ')
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const unsigned char c = (unsigned char)s[i];
    if (c < 0x20u || c == 0x7Fu)
      return false;
    switch (fam)
    {
    case FAM_HY4:
      if (c == '<')
        return false;
      break;
    case FAM_QWEN:
    case FAM_INK2:
      if (c == '<' || c == '>')
        return false;
      break;
    case FAM_DS4:
    case FAM_MC5:
      if (c == '"' || c == '<' || c == '>')
        return false;
      break;
    case FAM_M5:
      if (c == '[' || c == '<')
        return false;
      break;
    case FAM_MUSE:
      if (c == '"' || c == '<' || c == '>' || c == '&')
        return false;
      break;
    }
  }
  if (fam == FAM_DS4)
  {
    size_t colons = 0;
    for (size_t i = 0; i + 1u < n; i++)
      if (s[i] == ':' && s[i + 1u] == ':')
      {
        if (i == 0 || i + 2u == n || ++colons > 1u)
          return false;
        i++;
      }
  }
  if (fam == FAM_MUSE)
  {
    if (n > 256u)
      return false;
    if ((n == 4u && (!memcmp(s, "self", 4) || !memcmp(s, "user", 4) || !memcmp(s, "tool", 4))) ||
        (n == 10u && !memcmp(s, "commentary", 10)))
      return false;
  }
  return true;
}

/* fn's tool, named ns sep name where ns is given */
static bool add_tool(ToolList *tl, FamilyKind fam, const Json *fn, const Json *ns, const char *sep, const Json *strict,
                     char err[OSMOS_ERR])
{
  const Json *nm = json_get(fn, "name");
  if (!nm || nm->type != JSON_STRING || !nm->len)
    return true;
  if (memchr(nm->s, '\0', nm->len) || (ns && memchr(ns->s, '\0', ns->len)))
    return osmos_fail(err, "tools: tool name contains embedded NUL"), false;
  char *owned = NULL;
  const char *full = nm->s;
  size_t full_len = nm->len;
  if (ns)
  {
    const size_t n = ns->len + strlen(sep) + nm->len + 1u;
    owned = malloc(n);
    if (!owned)
      return osmos_fail(err, "grammar: out of memory"), false;
    snprintf(owned, n, "%s%s%s", ns->s, sep, nm->s);
    full = owned, full_len = n - 1u;
  }
  if (!tool_name_ok(fam, full, full_len))
    return free(owned),
           osmos_fail(err, "tools: tool name '%.64s' cannot be used with this model's tool call format", full), false;
  if (!tool_list_push(tl, full, owned, json_get(fn, "parameters"), strict && strict->type == JSON_TRUE))
    return osmos_fail(err, "grammar: out of memory"), false;
  return true;
}

static const Json *tool_strict_field(const Json *fn, const Json *outer)
{
  const Json *sv = json_get(fn, "strict");
  if (!sv || sv->type == JSON_NULL)
    sv = json_get(outer, "strict");
  return sv;
}

static bool extract_tools(const Json *tools, FamilyKind fam, ToolList *out, char err[OSMOS_ERR])
{
  bool ok = true;
  *out = (ToolList){0};
  for (size_t i = 0; ok && tools && tools->type == JSON_ARRAY && i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (!t || t->type != JSON_OBJECT)
      continue;
    /* Muse namespace wrapper: { "type": "namespace", "name": "ns", "tools": [ ... ] } */
    if (fam == FAM_MUSE && is_jstr(json_get(t, "type"), "namespace"))
    {
      const Json *ns = json_get(t, "name"), *sub = json_get(t, "tools");
      for (size_t k = 0; ok && ns && ns->type == JSON_STRING && sub && sub->type == JSON_ARRAY && k < sub->n; k++)
      {
        const Json *fn = chat_fn_obj(sub->item[k]);
        ok = add_tool(out, fam, fn, ns, ".", tool_strict_field(fn, sub->item[k]), err);
      }
      continue;
    }
    const Json *fn = chat_fn_obj(t), *ns = NULL;
    if (fam == FAM_DS4)
    {
      ns = json_get(t, "namespace");
      if (!ns || ns->type == JSON_NULL)
        ns = json_get(fn, "namespace");
      if (ns && ns->type == JSON_OBJECT)
        ns = json_get(ns, "name");
    }
    const char *name = json_str(fn, "name");
    const bool named = ns && ns->type == JSON_STRING && ns->len && name && !strstr(name, "::");
    ok = add_tool(out, fam, fn, named ? ns : NULL, "::", tool_strict_field(fn, t), err);
  }
  if (!ok)
    tool_list_free(out);
  return ok;
}

bool dialect_tools_have_name(const Dialect *d, const Json *tools, const char *name, size_t nlen)
{
  if (!tools || tools->type != JSON_ARRAY || !name || !nlen)
    return false;
  FamilyKind fam = FAM_HY4;
  if (!family_of(d, &fam))
    return false;
  ToolList tl = {0};
  char err[OSMOS_ERR] = "";
  if (!extract_tools(tools, fam, &tl, err))
    return false;
  bool found = false;
  for (size_t i = 0; i < tl.n; i++)
    if (strlen(tl.items[i].name) == nlen && !memcmp(tl.items[i].name, name, nlen))
    {
      found = true;
      break;
    }
  tool_list_free(&tl);
  return found;
}

static bool any_strict_tool(const Json *tools)
{
  if (!tools || tools->type != JSON_ARRAY)
    return false;
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (!t || t->type != JSON_OBJECT)
      continue;
    if (is_jstr(json_get(t, "type"), "namespace"))
    {
      if (any_strict_tool(json_get(t, "tools")))
        return true;
      continue;
    }
    const Json *fn = chat_fn_obj(t);
    const Json *sv = tool_strict_field(fn, t);
    if (sv && sv->type == JSON_TRUE)
      return true;
  }
  return false;
}

bool dialect_constraint_active(const DialectConstraint *c)
{
  if (!c)
    return false;
  if (c->rf_kind != RF_NONE)
    return true;
  if (c->tool_choice == TC_REQUIRED || c->tool_choice == TC_NAMED)
    return true;
  const bool has_tools = c->tools && c->tools->type == JSON_ARRAY && c->tools->n > 0;
  if (has_tools && (c->tool_choice == TC_NONE || c->disable_parallel_tools || any_strict_tool(c->tools)))
    return true;
  return false;
}

/* ---- Shared Grammar Builder Helpers ---- */

int32_t dg_open(BuildCtx *bc)
{
  const int32_t r = gram_build_rule(bc->b);
  gram_build_alt(bc->b, r);
  return r;
}

void dg_rule(BuildCtx *bc, int32_t to, int32_t rule) { gram_build_put(bc->b, to, gram_elem_rule(rule)); }

void dg_text(BuildCtx *bc, int32_t to, const char *text)
{
  if (*text)
    gram_build_put(bc->b, to, gram_build_text(bc->b, text));
}

/* tag's tokens, 0 where no special token is in it */
static int64_t tag_ids(const BuildCtx *bc, const char *tag, int32_t ids[DG_TAG_MAX])
{
  const int64_t n = dg_tag_has_special(bc, tag) ? tokenizer_encode(bc->tok, tag, strlen(tag), true, ids, DG_TAG_MAX) : 0;
  if (n < 0)
    return gram_build_fail(bc->b, "grammar: out of memory"), 0;
  if (n <= DG_TAG_MAX)
    return n;
  gram_build_fail(bc->b, "grammar: more than %d tokens in the tag '%s'", DG_TAG_MAX, tag);
  return 0;
}

void dg_tag(BuildCtx *bc, int32_t to, const char *tag)
{
  int32_t ids[DG_TAG_MAX];
  const int64_t n = tag_ids(bc, tag, ids);
  const char *run = tag, *at = tag; /* [run, at): text since the last special token */
  for (int64_t i = 0; i < n; i++)
  {
    char piece[TOKENIZER_PIECE_MAX];
    const int len = tokenizer_piece(bc->tok, ids[i], true, piece);
    if (len > 0 && tokenizer_special(bc->tok, ids[i]))
    {
      if (at > run)
        gram_build_put(bc->b, to, gram_build_lit(bc->b, run, (size_t)(at - run)));
      gram_build_put(bc->b, to, gram_elem_tok(ids[i]));
      run = at + len;
    }
    at += len > 0 ? len : 0;
  }
  if (n && at != tag + strlen(tag))
    gram_build_fail(bc->b, "grammar: the tokenizer does not spell '%s' back", tag);
  else
    dg_text(bc, to, run);
}

bool dg_tag_has_special(const BuildCtx *bc, const char *tag)
{
  return bc->tok && tokenizer_has_special(bc->tok, tag, strlen(tag));
}

/* tag cannot be written: its special token banned, else its text forbidden */
static void ban_tag(BuildCtx *bc, const char *tag)
{
  int32_t ids[DG_TAG_MAX];
  const int64_t n = tag_ids(bc, tag, ids);
  int64_t i = 0;
  while (i < n && !tokenizer_special(bc->tok, ids[i]))
    i++;
  if (i < n)
    gram_build_add_ban(bc->b, ids[i]);
  else
    gram_build_add_forbid(bc->b, tag, strlen(tag));
}

/* text up to where tag, which is not in it, would begin */
static int32_t free_until(BuildCtx *bc, const char *tag)
{
  const int32_t r = dg_open(bc);
  const GramByteClass any = gram_text_any();
  gram_build_put(bc->b, r, dg_tag_has_special(bc, tag)
                               ? gram_elem_utf8_star(gram_build_add_class(bc->b, &any))
                               : gram_elem_forbid_star(gram_build_add_forbid(bc->b, tag, strlen(tag))));
  return r;
}

/* thinking, and the tag that ends it */
static int32_t think_until(BuildCtx *bc, const char *tag)
{
  const int32_t r = dg_open(bc), id = bc->tok ? tokenizer_find(bc->tok, tag) : -1;
  if (id >= 0 && tokenizer_special(bc->tok, id))
    gram_build_put(bc->b, r, gram_elem_until_tok(id));
  else
  {
    gram_build_put(bc->b, r, gram_elem_forbid_star(gram_build_add_forbid(bc->b, tag, strlen(tag))));
    dg_text(bc, r, tag);
  }
  return r;
}

static void add_stops(BuildCtx *bc)
{
  const char *const eos[] = {bc->d->eos, bc->d->eos2};
  for (int i = 0; i < 2; i++)
  {
    const int32_t id = bc->tok && eos[i] ? tokenizer_find(bc->tok, eos[i]) : -1;
    if (id >= 0)
      gram_build_add_stop(bc->b, id);
  }
}

/* the prompt ends inside the thinking: the grammar begins after it (a test without a tokenizer writes it as text) */
static bool thinks_first(const BuildCtx *bc, const DialectConstraint *c)
{
  return bc->d->think_start && bc->d->think_end && c->prompt_opened_think;
}

static void set_trigger(BuildCtx *bc, const DialectConstraint *c, bool ban_stops)
{
  if (!thinks_first(bc, c) || !bc->tok)
    return;
  const int32_t id = tokenizer_find(bc->tok, bc->d->think_end);
  if (id < 0)
    gram_build_fail(bc->b, "grammar: dialect think_end token '%s' not in vocabulary", bc->d->think_end);
  gram_build_set_trigger(bc->b, GRAM_TRIG_AFTER_SEQ, &id, 1, ban_stops);
}

/* Ban every parser-refused special token (except EOS and optionally think_end) so thinking/free phases never emit
   tokens that cause HTTP 500 in the strict dialect parser */
static void ban_refused_specials(BuildCtx *bc, bool skip_think_end)
{
  const Dialect *d = bc->d;
  for (size_t i = 0; bc->tok && d->refused && d->refused[i]; i++)
  {
    const char *t = d->refused[i];
    if (!strcmp(t, d->eos) || (d->eos2 && !strcmp(t, d->eos2)))
      continue;
    if (skip_think_end && d->think_end && !strcmp(t, d->think_end))
      continue;
    const int32_t id = tokenizer_find(bc->tok, t);
    if (id >= 0 && tokenizer_special(bc->tok, id))
      gram_build_add_ban(bc->b, id);
  }
}

/* ---- tool_choice "none", any answer ---- */

/* a model kept from a call may write another token its parse refuses (a second end of thinking): those too */
static void ban_calls(BuildCtx *bc)
{
  ban_tag(bc, bc->d->calls_open);
  ban_refused_specials(bc, false);
}

/* ---- What a completion may be, by dialect ---- */

typedef struct Parts
{
  const DialectConstraint *c;
  int32_t json, calls; /* -1: none */
  bool answer;         /* an answer may be all there is */
} Parts;

/* the answer, or the calls, or both where the answer is text */
static int32_t body(BuildCtx *bc, const Parts *p)
{
  const int32_t r = gram_build_rule(bc->b), ws = bc->r_ws;
  if (p->answer && p->json < 0)
  {
    const GramElem text = gram_elem_rule(free_until(bc, bc->d->calls_open));
    GRAM_ALT(bc->b, r, text);
    if (p->calls >= 0)
      GRAM_ALT(bc->b, r, text, gram_elem_rule(p->calls));
    return r;
  }
  if (p->answer)
    GRAM_ALT(bc->b, r, gram_elem_rule(p->json));
  if (p->calls >= 0 && bc->fam == FAM_DS4) /* its calls bring their own blank line */
    GRAM_ALT(bc->b, r, gram_elem_rule(p->calls));
  else if (p->calls >= 0)
    GRAM_ALT(bc->b, r, gram_elem_rule(ws), gram_elem_rule(p->calls));
  return r;
}

/* (ws [THINK] thinking [/THINK])? body */
static int32_t m5_root(BuildCtx *bc, const Parts *p)
{
  const int32_t rest = body(bc, p), r = dg_open(bc);
  dg_rule(bc, r, rest);
  if (p->c->forbid_thinking)
    return r;
  gram_build_alt(bc->b, r);
  dg_rule(bc, r, bc->r_ws), dg_tag(bc, r, M5CHAT_THINK), dg_rule(bc, r, think_until(bc, M5CHAT_THINK_END));
  dg_rule(bc, r, rest);
  return r;
}

/* (ws <|message_model|><|content_thinking|> thinking <|end_message|>)* ws (text block, calls) ws */
static int32_t ink2_root(BuildCtx *bc, const Parts *p)
{
  GrammarBuilder *b = bc->b;
  const int32_t think = dg_open(bc), rest = gram_build_rule(b), r = dg_open(bc);
  if (!p->c->forbid_thinking)
  {
    gram_build_alt(b, think);
    dg_rule(bc, think, bc->r_ws), dg_tag(bc, think, ICHAT_MODEL ICHAT_THINKING);
    dg_rule(bc, think, think_until(bc, ICHAT_END)), dg_rule(bc, think, think);
  }
  if (p->answer)
  {
    const int32_t text = dg_open(bc);
    dg_tag(bc, text, ICHAT_MODEL ICHAT_TEXT), dg_rule(bc, text, p->json >= 0 ? p->json : free_until(bc, ICHAT_END));
    dg_tag(bc, text, ICHAT_END);
    GRAM_ALT(b, rest, gram_elem_rule(text));
    if (p->calls >= 0 && p->json < 0) /* text, then the calls it announces */
      GRAM_ALT(b, rest, gram_elem_rule(text), gram_elem_rule(bc->r_ws), gram_elem_rule(p->calls));
  }
  if (p->calls >= 0)
    GRAM_ALT(b, rest, gram_elem_rule(p->calls));
  dg_rule(bc, r, think), dg_rule(bc, r, bc->r_ws), dg_rule(bc, r, rest), dg_rule(bc, r, bc->r_ws);
  return r;
}

/* a message to `to`: its recipient, then text and what is after it */
static void muse_message(BuildCtx *bc, int32_t rule, const char *to, int32_t text, int32_t then)
{
  gram_build_alt(bc->b, rule);
  dg_text(bc, rule, to), dg_tag(bc, rule, MUSECHAT_MSG), dg_rule(bc, rule, text);
  if (then >= 0)
    dg_rule(bc, rule, then);
}

/* " to=" message, where message ::= self, then the next one | commentary, then calls | user [eom?] | calls */
static int32_t muse_root(BuildCtx *bc, const Parts *p)
{
  const int32_t first = dg_open(bc), next = dg_open(bc), message = gram_build_rule(bc->b);
  const int32_t text = think_until(bc, MUSECHAT_EOM);
  dg_text(bc, first, " to="), dg_rule(bc, first, message);
  dg_tag(bc, next, MUSECHAT_START), dg_text(bc, next, "assistant to="), dg_rule(bc, next, message);
  muse_message(bc, message, "self", text, next);
  if (p->answer)
  {
    const int32_t opt_eom = dg_open(bc);
    gram_build_alt(bc->b, opt_eom), dg_tag(bc, opt_eom, MUSECHAT_EOM);
    muse_message(bc, message, "user", p->json >= 0 ? p->json : free_until(bc, MUSECHAT_EOT), opt_eom);
  }
  if (p->answer && p->calls >= 0)
  {
    if (p->json < 0)
      muse_message(bc, message, "commentary", text, next);
    else
    {
      /* When response_format is set, commentary is only valid before tool calls (never merged into JSON to=user) */
      const int32_t next_calls = dg_open(bc), call_msg = gram_build_rule(bc->b);
      dg_tag(bc, next_calls, MUSECHAT_START), dg_text(bc, next_calls, "assistant to="), dg_rule(bc, next_calls, call_msg);
      muse_message(bc, call_msg, "self", text, next_calls);
      GRAM_ALT(bc->b, call_msg, gram_elem_rule(p->calls));
      muse_message(bc, message, "commentary", text, next_calls);
    }
  }
  if (p->calls >= 0)
    GRAM_ALT(bc->b, message, gram_elem_rule(p->calls));
  return first;
}

static int32_t root(BuildCtx *bc, const Parts *p)
{
  if (bc->fam == FAM_M5)
    return m5_root(bc, p);
  if (bc->fam == FAM_INK2)
    return ink2_root(bc, p);
  if (bc->fam == FAM_MUSE)
    return muse_root(bc, p);
  if (bc->tok || !thinks_first(bc, p->c))
    return body(bc, p);
  const int32_t r = dg_open(bc);
  dg_rule(bc, r, think_until(bc, bc->d->think_end)), dg_rule(bc, r, body(bc, p));
  return r;
}

/* ---- Main Builder Entry Point ---- */

/* a family without a grammar: the request's field that needs one, named */
static bool unheld(const Dialect *d, const DialectConstraint *c, char err[OSMOS_ERR])
{
  const char *family = !d->arch ? "this model" : !strcmp(d->arch, "nemotron_h_moe") ? "Cascade 3" : d->arch;
  const char *field = c->rf_kind != RF_NONE             ? "response_format:"
                      : c->tool_choice == TC_REQUIRED   ? "tool_choice: 'required' is"
                      : c->tool_choice == TC_NAMED      ? "tool_choice: a named tool is"
                      : c->tool_choice == TC_NONE       ? "tool_choice: 'none' is"
                      : c->disable_parallel_tools       ? "parallel_tool_calls: false is"
                                                        : "tools: strict is";
  return osmos_fail(err, "%s not supported by %s", field, family);
}

GrammarIr *dialect_grammar_build(const Dialect *d, const Tokenizer *tok, const DialectConstraint *c,
                                 char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!d || !c)
    return osmos_fail(err, "grammar: null dialect or constraint"), NULL;
  if (!dialect_constraint_active(c))
    return NULL;

  FamilyKind fam;
  if (!family_of(d, &fam))
    return unheld(d, c, err), NULL;

  /* Validate tool_choice against tools before building */
  ToolList tl = {0};
  if (!extract_tools(c->tools, fam, &tl, err))
    return NULL;

  const bool answer = c->tool_choice == TC_AUTO || c->tool_choice == TC_NONE;
  const char *only = c->tool_choice == TC_NAMED ? c->tool_name : NULL;
  bool ok = true;
  if (c->tool_choice == TC_REQUIRED && !tl.n)
    ok = osmos_fail(err, "tool_choice 'required' requires at least one tool in 'tools'");
  if (c->tool_choice == TC_NAMED && (!only || !only[0]))
    ok = osmos_fail(err, "tool_choice function name is empty");
  int32_t *sel = calloc(tl.n + 1u, sizeof *sel); /* the tools it may call */
  size_t n_sel = 0;
  for (size_t i = 0; ok && sel && c->tool_choice != TC_NONE && i < tl.n; i++)
    if (!only || (!n_sel && !strcmp(tl.items[i].name, only)))
      sel[n_sel++] = (int32_t)i;
  if (ok && only && sel && !n_sel)
    ok = osmos_fail(err, "tool_choice names unknown tool '%s'", only);
  if (ok && !answer && c->rf_kind == RF_JSON_SCHEMA)
  {
    /* Always validate response_format schema even when tool_choice forces a tool call */
    GrammarIr *rf_check = schema_compile_ir(c->rf_schema, false, NULL, 0, err);
    if (!rf_check)
      ok = false;
    else
      grammar_ir_destroy(rf_check);
  }
  GrammarBuilder *b = ok ? gram_build_create() : NULL;
  if (ok && (!sel || !b))
    ok = osmos_fail(err, "grammar: out of memory");

  GrammarIr *ir = NULL;
  if (ok)
  {
    BuildCtx bc = {.d = d, .tok = tok, .b = b, .fam = fam, .err = err, .r_ws = -1, .r_any_params = -1};
    add_stops(&bc);
    if (c->tool_choice == TC_NONE && c->rf_kind == RF_NONE && fam != FAM_MUSE && fam != FAM_INK2 && fam != FAM_M5)
    {
      /* written freely, but for what the dialect says opens a call or its parse refuses. Muse, Inkling2, and Mistral5
         are block/tag-shaped: their CFG root handles optional thinking, forbid_thinking, and zero calls cleanly */
      gram_build_set_mode(b, GRAM_MODE_BAN, 0);
      set_trigger(&bc, c, false);
      ban_calls(&bc);
    }
    else
    {
      bc.r_ws = gram_build_ws(b);
      Parts p = {.c = c, .json = -1, .calls = -1, .answer = answer};
      set_trigger(&bc, c, true);
      ban_refused_specials(&bc, true);
      if (answer && c->rf_kind != RF_NONE)
      {
        p.json = dg_open(&bc);
        dg_rule(&bc, p.json, bc.r_ws);
        dg_rule(&bc, p.json, c->rf_kind == RF_JSON_OBJECT ? schema_compile_json_object_into(b, err)
                                                          : schema_compile_into(b, c->rf_schema, err));
        dg_rule(&bc, p.json, bc.r_ws);
      }
      if (n_sel)
        p.calls = dg_compile_calls_block(&bc, &tl, sel, n_sel, !c->disable_parallel_tools);
      gram_build_set_mode(b, GRAM_MODE_CFG, root(&bc, &p));
    }
    ir = gram_build_finish(b, err);
  }
  gram_build_destroy(b);
  free(sel), tool_list_free(&tl);
  return ir;
}
