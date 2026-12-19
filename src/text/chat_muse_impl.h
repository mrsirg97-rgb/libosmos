/* Internal shared helpers for Meta Muse-Glimmer-1.5 ATEM Harmony chat renderer (chat_muse.c, chat_muse_tools.c). */
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "osmos/err.h"
#include "osmos/text/json.h"

void muse_esc(JsonBuf *out, const char *s, size_t n);
void muse_esc_header(JsonBuf *out, const char *s, size_t n);
void muse_esc_attr(JsonBuf *out, const char *s, size_t n);

bool muse_render_tool_defs(JsonBuf *out, const Json *tools, char err[OSMOS_ERR]);
bool muse_render_recipients(JsonBuf *out, const Json *tools, char err[OSMOS_ERR]);
bool muse_render_atem(JsonBuf *out, const Json *tc, char err[OSMOS_ERR]);
