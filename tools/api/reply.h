#pragma once
/* POST /v1/chat/completions, its halves: prompt.c (defusing, rendering, tokenizing, mark, prompt hash), chat.c
   (vision staging, limit check, dispatch), and reply.c (streaming/whole reply, parse, usage, timings) */
#include <stdbool.h>
#include <stddef.h>

#include "answer.h"
#include "api.h"

void reply_make_boot_tag(char out[16]);
void reply_fail(const Http *h, bool stream, const char *why, const JsonBuf *completion, const char *eos,
                const char *eos2);
void reply_fail_at(const Http *h, int status, bool stream, const char *why, const char *param, const char *code,
                   const JsonBuf *completion, const char *eos, const char *eos2);
void reply_loop_head(char *out, size_t cap, const Answer *s);
Json *reply_message(const Answer *s, const Request *rq, const char *boot_tag, long long rid, bool *parsed,
                    char err[OSMOS_ERR]);
/* whether the completion tries a tool call, well formed or not */
bool reply_called(const Answer *s);
/* a completion out of the format that still answers: the first call is of no tool the request offered, no JSON was
   promised, and the prefix before it parses strictly with non-blank content and zero tool calls. on true, *mp is
   replaced with that strict prefix message and s is truncated to the kept prefix so streaming flush cannot leak */
bool reply_unasked_call(Answer *s, const Request *rq, Json **mp);
bool reply_more(Api *a, Run *r, size_t *seen, Answer *s);
void reply_stream_end(Answer *s, const Request *rq, const Run *r, const Json *m, size_t prompt_n);
void reply_whole(Answer *s, const Run *r, const Json *m, size_t prompt_n);
size_t reply_reasoning_tokens(const Answer *s, const Request *rq);

typedef enum ChatPrepErr
{
  CHAT_PREP_OK = 0,
  CHAT_PREP_BAD_REQ,
  CHAT_PREP_BAD_IMG,
  CHAT_PREP_OVER_CTX,
  CHAT_PREP_LOADING,
  CHAT_PREP_BUSY,
  CHAT_PREP_SERVER_ERR,
  CHAT_PREP_GONE,
} ChatPrepErr;

ChatPrepErr chat_prepare(Api *a, int client_fd, Request *rq, bool count_only, Run **run_out, size_t *n_out,
                         uint64_t *lim_out, char err[OSMOS_ERR]);

#define REPLY_WAIT_MS 500        /* how often a waiting request polls for client disconnect */
#define REPLY_CLOSE_PROBE_MS 100 /* minimum interval between active-stream disconnect probes */
#define REPLY_KEEPALIVE_MS 15000 /* SSE keep-alive comment interval when no bytes have been flushed */
#define REPLY_STOP_DRAIN_MS 5000 /* bounded wait for engine cancel ack after STOP */
