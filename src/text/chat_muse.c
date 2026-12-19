/* Meta Muse-Glimmer-1.5 ATEM Harmony chat prompt renderer (osmos/text/chat_muse.h) */
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "chat_muse_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_muse.h"

static bool render_content(JsonBuf *out, const Json *content, const Json *bcontent, char err[OSMOS_ERR])
{
  if (!content || content->type == JSON_NULL)
    return true;
  if (content->type == JSON_STRING)
  {
    muse_esc(out, content->s, content->len);
    return !out->oom || osmos_fail(err, "out of memory");
  }
  if (content->type != JSON_ARRAY)
    return osmos_fail(err, "message content must be a string, array, or null");
  const size_t bn = bcontent && bcontent->type == JSON_ARRAY ? bcontent->n : 0;
  for (size_t i = 0; i < content->n; i++)
  {
    const Json *p = content->item[i], *bp = i < bn ? bcontent->item[i] : p;
    if (!p || p->type != JSON_OBJECT)
      return osmos_fail(err, "each content part must be an object");
    const Json *ty = json_get(bp, "type");
    if (is_jstr(ty, "image") || is_jstr(ty, "input_image") || is_jstr(ty, "image_url"))
      json_puts(out, MUSECHAT_IMAGE);
    else if (is_jstr(ty, "video") || is_jstr(ty, "input_video") || is_jstr(ty, "video_url"))
      json_puts(out, MUSECHAT_VIDEO_PAD);
    else if (is_jstr(ty, "text") || is_jstr(ty, "input_text") || is_jstr(ty, "output_text"))
    {
      const Json *tx = json_get(p, "text");
      if (tx && tx->type == JSON_STRING)
        muse_esc(out, tx->s, tx->len);
    }
  }
  return !out->oom || osmos_fail(err, "out of memory");
}

static bool has_ci_needle(const char *s, size_t n, const char *needle)
{
  const size_t m = strlen(needle);
  if (m > n)
    return false;
  for (size_t i = 0; i + m <= n; i++)
  {
    size_t j = 0;
    while (j < m && tolower((unsigned char)s[i + j]) == (unsigned char)needle[j])
      j++;
    if (j == m)
      return true;
  }
  return false;
}

static void rewrite_effort_words(JsonBuf *out, const char *s, size_t n)
{
  static const struct
  {
    const char *from, *to;
    size_t flen;
  } reps[4] = {
      {"Reasoning effort", "Reasoning strength", 16},
      {"Reasoning Effort", "Reasoning Strength", 16},
      {"reasoning effort", "reasoning strength", 16},
      {"REASONING EFFORT", "REASONING STRENGTH", 16},
  };
  for (size_t i = 0; i < n;)
  {
    bool hit = false;
    for (int k = 0; k < 4; k++)
      if (i + reps[k].flen <= n && !memcmp(s + i, reps[k].from, reps[k].flen))
      {
        json_puts(out, reps[k].to), i += reps[k].flen, hit = true;
        break;
      }
    if (!hit)
      json_put(out, s + i, 1), i++;
  }
}

static const char *effort_strength(const char *effort)
{
  if (!effort || !strcmp(effort, "xhigh"))
    return "512";
  if (!strcmp(effort, "high"))
    return "256";
  if (!strcmp(effort, "medium"))
    return "32";
  if (!strcmp(effort, "low"))
    return "8";
  return NULL;
}

static const Json *resolve_tool_name(const Json *msg, const Json *branch)
{
  const Json *nm = json_get(msg, "name");
  if (nm && nm->type == JSON_STRING && nm->len)
    return nm;
  const Json *tcid = json_get(msg, "tool_call_id");
  if (!tcid || tcid->type != JSON_STRING || !tcid->len)
    return NULL;
  const Json *found = tcid;
  for (size_t i = 0; i < branch->n; i++)
  {
    const Json *tcs = json_get(branch->item[i], "tool_calls");
    if (!tcs || tcs->type != JSON_ARRAY)
      continue;
    for (size_t j = 0; j < tcs->n; j++)
    {
      const Json *tc = tcs->item[j];
      const Json *id = json_get(tc, "id");
      const Json *fn = json_get(tc, "function");
      const Json *fnm = fn && fn->type == JSON_OBJECT ? json_get(fn, "name") : NULL;
      if (id && id->type == JSON_STRING && id->len == tcid->len && !memcmp(id->s, tcid->s, tcid->len) && fnm &&
          fnm->type == JSON_STRING && fnm->len)
        found = fnm;
    }
  }
  return found;
}

static const Json *rf_schema_of(const Json *rf)
{
  if (!rf || rf->type != JSON_OBJECT)
    return NULL;
  if (!is_jstr(json_get(rf, "type"), "json_schema"))
    return NULL;
  const Json *js = json_get(rf, "json_schema");
  const Json *sc = js && js->type == JSON_OBJECT ? json_get(js, "schema") : NULL;
  return sc && sc->type == JSON_OBJECT ? sc : NULL;
}

static bool emit_assistant(JsonBuf *out, const Json *m, const Json *bm, const char *end_tok, char err[OSMOS_ERR])
{
  const Json *r = json_get(m, "reasoning_content"), *br = json_get(bm, "reasoning_content");
  if (!br || br->type == JSON_NULL || (br->type == JSON_STRING && !br->len))
    r = json_get(m, "reasoning"), br = json_get(bm, "reasoning");
  if (r && r->type != JSON_NULL && r->type != JSON_STRING)
    return osmos_fail(err, "reasoning must be a string");
  const bool has_r = br && br->type == JSON_STRING && br->len > 0;
  if (has_r)
  {
    json_puts(out, MUSECHAT_START "assistant to=self" MUSECHAT_MSG);
    muse_esc(out, r->s, r->len);
    json_puts(out, MUSECHAT_EOM);
  }
  JsonBuf body = {0};
  if (!render_content(&body, json_get(m, "content"), json_get(bm, "content"), err))
    return free(body.p), false;
  const Json *tcs = json_get(m, "tool_calls"), *btcs = json_get(bm, "tool_calls");
  if (btcs && btcs->type != JSON_NULL)
  {
    if (btcs->type != JSON_ARRAY || !tcs || tcs->type != JSON_ARRAY || tcs->n != btcs->n)
      return free(body.p), osmos_fail(err, "tool_calls must be an array");
    if (btcs->n)
    {
      if (body.n)
      {
        json_puts(out, MUSECHAT_START "assistant to=commentary" MUSECHAT_MSG);
        json_put(out, body.p, body.n);
        json_puts(out, MUSECHAT_EOM);
      }
      for (size_t i = 0; i < tcs->n; i++)
      {
        const Json *fn = json_get(tcs->item[i], "function");
        const Json *nm = fn && fn->type == JSON_OBJECT ? json_get(fn, "name") : NULL;
        if (!nm || nm->type != JSON_STRING || !nm->len)
          return free(body.p), osmos_fail(err, "tool call missing function name");
        json_puts(out, MUSECHAT_START "assistant to=");
        muse_esc_header(out, nm->s, nm->len);
        json_puts(out, MUSECHAT_MSG);
        if (!muse_render_atem(out, tcs->item[i], err))
          return free(body.p), false;
        json_puts(out, i + 1 == tcs->n ? end_tok : MUSECHAT_EOM);
      }
      free(body.p);
      return !out->oom || osmos_fail(err, "out of memory");
    }
  }
  if (body.n || !has_r)
  {
    const Json *rv = json_get(bm, "recipient");
    const char *rec = (rv && rv->type == JSON_STRING && rv->len) ? rv->s : "user";
    const size_t rec_n = (rv && rv->type == JSON_STRING && rv->len) ? rv->len : 4;
    bool end_turn = false;
    if (rec_n == 4 && !memcmp(rec, "user", 4))
      end_turn = true;
    else if ((rec_n == 4 && !memcmp(rec, "self", 4)) || (rec_n == 10 && !memcmp(rec, "commentary", 10)))
      end_turn = false;
    else
    {
      const Json *et = json_get(bm, "end_turn");
      end_turn = et && et->type == JSON_TRUE;
    }
    json_puts(out, MUSECHAT_START "assistant to=");
    muse_esc_header(out, rec, rec_n);
    json_puts(out, MUSECHAT_MSG);
    if (body.n)
      json_put(out, body.p, body.n);
    json_puts(out, end_turn ? MUSECHAT_EOT : MUSECHAT_EOM);
  }
  free(body.p);
  return !out->oom || osmos_fail(err, "out of memory");
}

bool musechat_render_with(const Json *messages, const Json *branch, const Json *tools, const Json *response_format,
                          const char *effort, JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!out)
    return osmos_fail(err, "no output buffer");
  if (!messages || messages->type != JSON_ARRAY || !messages->n)
    return osmos_fail(err, "Conversation must have at least one message");
  if (!branch)
    branch = messages;
  if (branch->type != JSON_ARRAY || branch->n != messages->n)
    return osmos_fail(err, "branch messages mismatch");
  const char *strength = effort_strength(effort);
  if (!strength)
    return osmos_fail(err, "Unsupported reasoning_effort: %.32s. Expected one of: low, medium, high, xhigh.", effort);
  if (tools && tools->type != JSON_NULL && tools->type != JSON_ARRAY)
    return osmos_fail(err, "tools must be an array");

  size_t start = 0;
  JsonBuf inst = {0};
  const Json *m0 = messages->item[0], *b0 = branch->item[0];
  if (!b0 || b0->type != JSON_OBJECT)
    return osmos_fail(err, "each message must be an object");
  const Json *r0 = json_get(b0, "role");
  if (is_jstr(r0, "system") || is_jstr(r0, "developer"))
  {
    JsonBuf raw = {0};
    if (!render_content(&raw, json_get(m0, "content"), json_get(b0, "content"), err))
      return free(raw.p), false;
    rewrite_effort_words(&inst, raw.p, raw.n);
    free(raw.p);
    if (inst.oom)
      return free(inst.p), osmos_fail(err, "out of memory");
    start = 1;
  }

  json_puts(out, MUSECHAT_BOS MUSECHAT_START "system" MUSECHAT_MSG
                 "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                 "Knowledge cutoff: 2026-02-28.");
  if (inst.n)
    json_puts(out, "\n\n"), json_put(out, inst.p, inst.n);
  if (tools && tools->type == JSON_ARRAY && tools->n)
  {
    json_puts(out, "\n\n");
    if (!muse_render_tool_defs(out, tools, err))
      return free(inst.p), false;
  }
  const Json *sc = rf_schema_of(response_format);
  if (sc)
  {
    json_puts(out, "\n\nIn your final response to the user's latest message the output must adhere to the following "
                   "json schema: ");
    JsonBuf sb = {0};
    json_dump(&sb, sc);
    muse_esc(out, sb.p, sb.n);
    out->oom |= sb.oom;
    free(sb.p);
  }
  if (!has_ci_needle(inst.p, inst.n, "reasoning strength:"))
    json_puts(out, "\n\nReasoning strength: "), json_puts(out, strength), json_puts(out, ".");
  free(inst.p);
  json_puts(out, "\n\n");
  if (!muse_render_recipients(out, tools, err))
    return false;
  json_puts(out, MUSECHAT_EOT);

  for (size_t i = start; i < messages->n; i++)
  {
    const Json *m = messages->item[i], *bm = branch->item[i];
    if (!m || m->type != JSON_OBJECT || !bm || bm->type != JSON_OBJECT)
      return osmos_fail(err, "each message must be an object");
    const Json *role = json_get(bm, "role");
    const Json *nrole = (i + 1 < messages->n && branch->item[i + 1]->type == JSON_OBJECT)
                            ? json_get(branch->item[i + 1], "role")
                            : NULL;
    const bool same_next = nrole && role && role->type == JSON_STRING && nrole->type == JSON_STRING &&
                           role->len == nrole->len && !memcmp(role->s, nrole->s, role->len);
    const char *end_tok = same_next ? MUSECHAT_EOM : MUSECHAT_EOT;
    if (is_jstr(role, "system") || is_jstr(role, "developer"))
    {
      json_puts(out, MUSECHAT_START), json_put(out, role->s, role->len), json_puts(out, MUSECHAT_MSG);
      if (!render_content(out, json_get(m, "content"), json_get(bm, "content"), err))
        return false;
      json_puts(out, MUSECHAT_EOT);
    }
    else if (is_jstr(role, "user"))
    {
      json_puts(out, MUSECHAT_START "user" MUSECHAT_MSG);
      const Json *rt = json_get(bm, "render_timestamp"), *ts = json_get(m, "timestamp");
      if (rt && rt->type == JSON_TRUE && ts && ts->type == JSON_STRING && ts->len)
        json_puts(out, "["), muse_esc_header(out, ts->s, ts->len), json_puts(out, "] ");
      if (!render_content(out, json_get(m, "content"), json_get(bm, "content"), err))
        return false;
      json_puts(out, MUSECHAT_EOT);
    }
    else if (is_jstr(role, "tool"))
    {
      const Json *tn = resolve_tool_name(bm, branch);
      if (!tn)
        return osmos_fail(err, "tool message has no name and no matching tool_call_id");
      json_puts(out, MUSECHAT_START "tool ");
      muse_esc_header(out, tn->s, tn->len);
      json_puts(out, MUSECHAT_MSG "<tool_output name=\"");
      muse_esc_attr(out, tn->s, tn->len);
      json_puts(out, "\">\n");
      if (!render_content(out, json_get(m, "content"), json_get(bm, "content"), err))
        return false;
      json_puts(out, "\n</tool_output>" MUSECHAT_EOT);
    }
    else if (is_jstr(role, "assistant"))
    {
      if (!emit_assistant(out, m, bm, end_tok, err))
        return false;
    }
    else
      return osmos_fail(err, "unsupported message role (expected system, developer, user, assistant, or tool)");
  }
  json_puts(out, MUSECHAT_START "assistant");
  return !out->oom || osmos_fail(err, "out of memory");
}

bool musechat_render(const Json *messages, const Json *tools, const Json *response_format, const char *effort,
                     JsonBuf *out, char err[OSMOS_ERR])
{
  return musechat_render_with(messages, messages, tools, response_format, effort, out, err);
}
