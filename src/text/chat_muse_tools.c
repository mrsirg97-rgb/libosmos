/* Meta Muse-Glimmer-1.5 ATEM escaping, tool schema definitions, valid recipients, and ATEM invocation renderer */
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "chat_muse_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_muse.h"

void muse_esc(JsonBuf *out, const char *s, size_t n)
{
  for (size_t i = 0; i < n;)
  {
    if (i + 2 <= n && s[i] == '<' && s[i + 1] == '|')
      json_puts(out, "< |"), i += 2;
    else if (i + 7 <= n && !memcmp(s + i, "<image>", 7))
      json_puts(out, "< image>"), i += 7;
    else if (i + 7 <= n && !memcmp(s + i, "<video>", 7))
      json_puts(out, "< video>"), i += 7;
    else
      json_put(out, s + i, 1), i++;
  }
}

void muse_esc_header(JsonBuf *out, const char *s, size_t n)
{
  JsonBuf tmp = {0};
  muse_esc(&tmp, s, n);
  for (size_t i = 0; i < tmp.n; i++)
  {
    const char c = (tmp.p[i] == '\r' || tmp.p[i] == '\n') ? ' ' : tmp.p[i];
    json_put(out, &c, 1);
  }
  out->oom |= tmp.oom;
  free(tmp.p);
}

void muse_esc_attr(JsonBuf *out, const char *s, size_t n)
{
  JsonBuf tmp = {0};
  muse_esc_header(&tmp, s, n);
  for (size_t i = 0; i < tmp.n; i++)
  {
    switch (tmp.p[i])
    {
    case '&': json_puts(out, "&amp;"); break;
    case '"': json_puts(out, "&quot;"); break;
    case '\'': json_puts(out, "&#39;"); break;
    case '<': json_puts(out, "&lt;"); break;
    case '>': json_puts(out, "&gt;"); break;
    default: json_put(out, tmp.p + i, 1); break;
    }
  }
  out->oom |= tmp.oom;
  free(tmp.p);
}

static void esc_json_str(JsonBuf *out, const char *s, size_t n)
{
  JsonBuf tmp = {0};
  json_dump_string(&tmp, s, n);
  muse_esc(out, tmp.p, tmp.n);
  out->oom |= tmp.oom;
  free(tmp.p);
}

static bool fn_line(JsonBuf *out, const char *name, size_t name_n, const Json *fn, bool deferred, char err[OSMOS_ERR])
{
  const Json *dv = json_get(fn, "description");
  if (dv && dv->type != JSON_NULL && dv->type != JSON_STRING)
    return osmos_fail(err, "tool description must be a string");
  const char *desc = (dv && dv->type == JSON_STRING) ? dv->s : "";
  const size_t desc_n = (dv && dv->type == JSON_STRING) ? dv->len : 0;
  json_puts(out, "\n{\"name\": ");
  esc_json_str(out, name, name_n);
  json_puts(out, ", \"description\": ");
  if (deferred)
  {
    JsonBuf d = {0};
    if (desc_n)
      json_put(&d, desc, desc_n);
    json_puts(&d, " [deferred: use tool_search to load full schema]");
    esc_json_str(out, d.p, d.n);
    out->oom |= d.oom;
    free(d.p);
    json_puts(out, ", \"defer_loading\": true}");
    return !out->oom || osmos_fail(err, "out of memory");
  }
  esc_json_str(out, desc, desc_n);
  json_puts(out, ", \"parameters\": ");
  const Json *p = json_get(fn, "parameters");
  if (!p || p->type == JSON_NULL || (p->type == JSON_OBJECT && !p->n))
    json_puts(out, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
  else
  {
    JsonBuf pb = {0};
    json_dump(&pb, p);
    if (p->type == JSON_OBJECT && !json_get(p, "additionalProperties") && pb.n > 0 && pb.p[pb.n - 1] == '}')
    {
      pb.n--;
      json_puts(&pb, ", \"additionalProperties\": false}");
    }
    muse_esc(out, pb.p, pb.n);
    out->oom |= pb.oom;
    free(pb.p);
  }
  json_puts(out, "}");
  return !out->oom || osmos_fail(err, "out of memory");
}

static bool bool_true(const Json *v) { return v && v->type == JSON_TRUE; }

bool muse_render_tool_defs(JsonBuf *out, const Json *tools, char err[OSMOS_ERR])
{
  json_puts(out,
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
            "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
            "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
            "</atem:invoke>\n</atem:function_calls>\n\n"
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
            "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
            "parsed with regular expressions.\n"
            "Here are the functions available in JSONSchema format:\n");
  JsonBuf meta = {0}, fns = {0};
  bool loose = false, ok = true;
  for (size_t i = 0; ok && i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (!t || t->type != JSON_OBJECT)
    {
      ok = osmos_fail(err, "each tool must be an object");
      break;
    }
    if (is_jstr(json_get(t, "type"), "namespace"))
    {
      const Json *nm = json_get(t, "name");
      if (!nm || nm->type != JSON_STRING || !nm->len)
      {
        ok = osmos_fail(err, "namespace tool missing name");
        break;
      }
      const bool ns_def = bool_true(json_get(t, "defer_loading"));
      const Json *dv = json_get(t, "description");
      const char *ds = (dv && dv->type == JSON_STRING) ? dv->s : "";
      const size_t dn = (dv && dv->type == JSON_STRING) ? dv->len : 0;
      const Json *mem = json_get(t, "tools");
      bool has_t = false, has_f = false;
      for (size_t j = 0; mem && mem->type == JSON_ARRAY && j < mem->n; j++)
      {
        const Json *mf = json_get(mem->item[j], "function");
        const Json *mfn = (mf && mf->type == JSON_OBJECT) ? mf : mem->item[j];
        const Json *dl = json_get(mfn, "defer_loading");
        has_t |= (!dl || dl->type != JSON_FALSE);
        has_f |= (dl && dl->type == JSON_FALSE);
      }
      json_puts(&meta, "\n{\"name\": ");
      esc_json_str(&meta, nm->s, nm->len);
      json_puts(&meta, ", \"description\": ");
      JsonBuf nd = {0};
      if (dn)
        json_put(&nd, ds, dn);
      if (ns_def)
        json_puts(&nd, dn ? " [deferred: use tool_search to discover functions]"
                          : "[deferred: use tool_search to discover functions]");
      esc_json_str(&meta, nd.p, nd.n);
      meta.oom |= nd.oom;
      free(nd.p);
      json_puts(&meta, ns_def ? ", \"has_deferred_functions\": true}" : "}");
      for (size_t j = 0; ok && mem && mem->type == JSON_ARRAY && j < mem->n; j++)
      {
        const Json *mf = json_get(mem->item[j], "function");
        const Json *mfn = (mf && mf->type == JSON_OBJECT) ? mf : mem->item[j];
        const Json *mn = json_get(mfn, "name");
        if (!mn || mn->type != JSON_STRING || !mn->len)
        {
          ok = osmos_fail(err, "namespace member tool missing name");
          break;
        }
        const Json *dl = json_get(mfn, "defer_loading");
        const bool eager = has_t && has_f && dl && dl->type == JSON_FALSE;
        if (!ns_def || eager)
        {
          JsonBuf qn = {0};
          json_put(&qn, nm->s, nm->len), json_puts(&qn, "."), json_put(&qn, mn->s, mn->len);
          ok = !qn.oom && fn_line(&fns, qn.p, qn.n, mfn, ns_def ? !eager : bool_true(dl), err);
          free(qn.p);
        }
      }
    }
    else
    {
      const Json *fv = json_get(t, "function");
      const Json *fn = (fv && fv->type == JSON_OBJECT) ? fv : t;
      const Json *nm = json_get(fn, "name");
      if (!nm || nm->type != JSON_STRING || !nm->len)
      {
        ok = osmos_fail(err, "tool function missing name");
        break;
      }
      if (!loose)
        json_puts(&meta, "\n{\"name\": \"\", \"description\": \"\"}"), loose = true;
      ok = fn_line(&fns, nm->s, nm->len, fn, bool_true(json_get(fn, "defer_loading")), err);
    }
  }
  if (ok)
  {
    json_puts(out, "// Tool metadata");
    if (meta.n)
      json_put(out, meta.p, meta.n);
    json_puts(out, "\n// Function schemas");
    if (fns.n)
      json_put(out, fns.p, fns.n);
    json_puts(out,
              "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each "
              "call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
              "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` "
              "rather than `example_tool_name_1.example_function_name_1`)\n\n"
              "to=example_tool_name_1.example_function_name_1\n\n"
              "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
              "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
              "</atem:invoke>\n</atem:function_calls>\n\n"
              "to=example_tool_name_2.example_function_name_2\n\n"
              "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
              "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n"
              "\"multiple\" lines\n</atem:parameter>\n"
              "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
              "</atem:invoke>\n</atem:function_calls>\n\n"
              "Tool Use Constraints:\n"
              "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
              "across separate messages in the same assistant turn, one per message.");
  }
  out->oom |= meta.oom | fns.oom;
  free(meta.p), free(fns.p);
  return ok && (!out->oom || osmos_fail(err, "out of memory"));
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }

bool muse_render_recipients(JsonBuf *out, const Json *tools, char err[OSMOS_ERR])
{
  json_puts(out,
            "Use the appropriate recipient for each message:\n\n"
            "- \"self\": private reasoning and tool planning.\n"
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
            "messages sent to the user before or between tool calls.\n");
  char **names = NULL;
  size_t nn = 0;
  if (tools && tools->type == JSON_ARRAY && tools->n)
  {
    names = calloc(tools->n, sizeof *names);
    if (!names)
      return osmos_fail(err, "out of memory");
    bool has_first = false;
    for (size_t i = 0; i < tools->n; i++)
    {
      const Json *t = tools->item[i];
      if (is_jstr(json_get(t, "type"), "namespace"))
      {
        const Json *nm = json_get(t, "name");
        JsonBuf b = {0};
        json_put(&b, nm->s, nm->len), json_puts(&b, ".*");
        if (b.oom)
        {
          free(b.p);
          goto oom;
        }
        names[nn++] = b.p;
      }
      else if (!has_first)
      {
        const Json *fv = json_get(t, "function");
        const Json *nm = json_get((fv && fv->type == JSON_OBJECT) ? fv : t, "name");
        JsonBuf b = {0};
        json_puts(&b, "[func_name] (e.g., "), json_put(&b, nm->s, nm->len), json_puts(&b, ")");
        if (b.oom)
        {
          free(b.p);
          goto oom;
        }
        names[nn++] = b.p;
        has_first = true;
      }
    }
    if (nn > 1)
      qsort(names, nn, sizeof *names, cmp_str);
    json_puts(out, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
  }
  json_puts(out,
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification question "
            "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
            "# Valid recipients: \"self\", \"commentary\"");
  for (size_t i = 0; i < nn; i++)
  {
    if (i && !strcmp(names[i], names[i - 1]))
      continue;
    json_puts(out, ", \"");
    muse_esc_header(out, names[i], strlen(names[i]));
    json_puts(out, "\"");
  }
  json_puts(out, ", \"user\".");
  for (size_t i = 0; i < nn; i++)
    free(names[i]);
  free(names);
  return !out->oom || osmos_fail(err, "out of memory");
oom:
  for (size_t i = 0; i < nn; i++)
    free(names[i]);
  free(names);
  return osmos_fail(err, "out of memory");
}

bool muse_render_atem(JsonBuf *out, const Json *tc, char err[OSMOS_ERR])
{
  const Json *fn = json_get(tc, "function");
  const Json *nm = fn && fn->type == JSON_OBJECT ? json_get(fn, "name") : NULL;
  if (!nm || nm->type != JSON_STRING || !nm->len)
    return osmos_fail(err, "tool call missing function name");
  const Json *av = json_get(fn, "arguments");
  Json *parsed = NULL;
  const Json *args = av;
  if (av && av->type == JSON_STRING)
  {
    char jerr[OSMOS_ERR] = "";
    parsed = json_parse_within(av->s, av->len, CHAT_ARGS_BUDGET, NULL, jerr);
    args = parsed;
  }
  if (!args || args->type != JSON_OBJECT)
    return json_free(parsed), osmos_fail(err, "tool call arguments must be a JSON object");

  json_puts(out, MUSECHAT_CALLS_OPEN "\n" MUSECHAT_INVOKE_OPEN);
  muse_esc_attr(out, nm->s, nm->len);
  json_puts(out, "\">\n");
  for (size_t i = 0; i < args->n; i++)
  {
    json_puts(out, MUSECHAT_PARAM_OPEN);
    muse_esc_attr(out, args->key[i], args->klen[i]);
    json_puts(out, "\">");
    const Json *v = args->item[i];
    if (v->type == JSON_TRUE)
      json_puts(out, "true");
    else if (v->type == JSON_FALSE)
      json_puts(out, "false");
    else if (v->type == JSON_NULL)
      json_puts(out, "null");
    else if (v->type == JSON_STRING)
      muse_esc(out, v->s, v->len);
    else if (v->type == JSON_OBJECT || v->type == JSON_ARRAY)
    {
      JsonBuf jb = {0};
      json_dump(&jb, v);
      muse_esc(out, jb.p, jb.n);
      out->oom |= jb.oom;
      free(jb.p);
    }
    else
    {
      JsonBuf jb = {0};
      json_dump(&jb, v);
      muse_esc(out, jb.p, jb.n);
      out->oom |= jb.oom;
      free(jb.p);
    }
    json_puts(out, MUSECHAT_PARAM_CLOSE "\n");
  }
  json_puts(out, MUSECHAT_INVOKE_CLOSE "\n" MUSECHAT_CALLS_CLOSE);
  json_free(parsed);
  return !out->oom || osmos_fail(err, "out of memory");
}
