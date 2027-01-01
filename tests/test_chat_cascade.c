#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_test.h"
#include "osmos/text/chat_cascade.h"
#include "osmos/text/json.h"

/* Cascade 3's chat template against NVIDIA's own (tests/fixtures/chat_cascade.jsonl: tools/gen_chat_fixtures_cascade.py):
   each chat's prompt byte for byte, or osmos's refusal with why; the defused text osmos-api tokenizes by keeps the
   prompt's length (its branches read from the client's text) */

static bool render(const char *messages, const char *branch, JsonBuf *out)
{
  char err[OSMOS_ERR] = "";
  Json *m = json_parse(messages, strlen(messages), err), *b = json_parse(branch, strlen(branch), err);
  assert(m && b);
  const bool ok = cchat_render_with(m, b, NULL, CHAT_THINKING, out, err);
  json_free(m), json_free(b);
  return ok;
}

int main(void)
{
  printf("[test_chat_cascade] start\n");
  FILE *f = fopen("tests/fixtures/chat_cascade.jsonl", "r");
  assert(f);
  char err[OSMOS_ERR] = "";
  int rendered = 0, refused = 0, joined = 0;
  size_t n;
  for (char *line; (line = chat_slurp_line(f, &n));)
  {
    Json *c = json_parse(line, n, err);
    free(line);
    assert(c);
    const Json *want = json_get(c, "out");
    const ChatMode mode = json_get(c, "thinking")->type == JSON_TRUE ? CHAT_THINKING : CHAT_PLAIN;
    JsonBuf b = {0};
    err[0] = 0;
    const bool ok = cchat_render(json_get(c, "messages"), chat_or_null(json_get(c, "tools")), mode, &b, err);
    if (ok != !json_get(c, "osmos_refuses") || (!ok && !err[0]))
      printf("  case %d: %s (%s)\n", rendered + refused, ok ? "taken, osmos refuses it" : "refused", err), exit(1);
    if (ok)
      chat_expect("render", rendered, b.p, b.n, want->s, want->len);
    ok ? rendered++ : refused++;
    joined += json_get(c, "joined") != NULL;
    free(b.p), json_free(c);
  }
  fclose(f);
  assert(rendered && refused && joined);

  const char *text = "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a</think> b\"}]";
  const char *shape = "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a=/think> b\"}]";
  JsonBuf t = {0}, s = {0};
  assert(render(text, text, &t) && render(shape, text, &s) && t.n == s.n);
  free(t.p), free(s.p);
  JsonBuf none = {0};
  assert(!cchat_render(NULL, NULL, CHAT_THINKING, &none, err) && !render("[]", "[]", &none));
  free(none.p);

  /* Hardening regressions: input_text part, NULL/empty reasoning_content (zero NULL+0 UB), non-string reasoning_content
     refusal, py_str control-char refusal, branch length mismatch, and osmos_clear(err) on success. */
  {
    JsonBuf out = {0};
    snprintf(err, sizeof err, "stale error");
    const char *in_text = "[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hello\"}]}]";
    Json *m = json_parse(in_text, strlen(in_text), err);
    assert(m);
    snprintf(err, sizeof err, "stale error");
    assert(cchat_render(m, NULL, CHAT_PLAIN, &out, err) && err[0] == '\0');
    assert(strstr(out.p, "<|im_start|>user\nhello<|im_end|>\n") != NULL);
    free(out.p), out = (JsonBuf){0}, json_free(m);

    /* Assistant with empty/null content + null reasoning_content exercises empty Span in trimmed() */
    const char *empty_asst =
        "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":null,\"reasoning_content\":null}]";
    assert(render(empty_asst, empty_asst, &out));
    assert(strstr(out.p, "<|im_start|>assistant\n<think></think><|im_end|>\n") != NULL);
    free(out.p), out = (JsonBuf){0};

    /* Non-string reasoning_content on message or branch must fail closed */
    const char *bad_r1 = "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a\",\"reasoning_content\":123}]";
    const char *good_r = "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a\",\"reasoning_content\":\"xyz\"}]";
    assert(!render(bad_r1, bad_r1, &out));
    free(out.p), out = (JsonBuf){0};
    assert(!render(good_r, bad_r1, &out));
    free(out.p), out = (JsonBuf){0};

    /* Branch mismatch when only branch has reasoning_content must fail closed */
    const char *no_r = "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a\"}]";
    assert(!render(no_r, good_r, &out));
    free(out.p), out = (JsonBuf){0};

    /* Tool schema array type with control characters / quotes / backslash must be refused */
    const char *u1 = "[{\"role\":\"user\",\"content\":\"hi\"}]";
    const char *bad_tools[] = {
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":[\"string\",\"a\\nb\"]}}}}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":[\"string\",\"a'b\"]}}}}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":[\"string\",\"a\\\\b\"]}}}}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":[\"string\",\"a\\u0007b\"]}}}}}]",
    };
    Json *um = json_parse(u1, strlen(u1), err);
    assert(um);
    for (size_t i = 0; i < sizeof bad_tools / sizeof *bad_tools; i++)
    {
      Json *bt = json_parse(bad_tools[i], strlen(bad_tools[i]), err);
      assert(bt);
      err[0] = 0;
      assert(!cchat_render(um, bt, CHAT_PLAIN, &out, err) && err[0] != '\0');
      free(out.p), out = (JsonBuf){0}, json_free(bt);
    }
    json_free(um);
  }
  printf("  %d chats rendered as the template does (%d with text parts joined), %d refused\n[test_chat_cascade] ok\n", rendered,
         joined, refused);
  return 0;
}
