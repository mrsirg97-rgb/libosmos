/* Internal helpers shared between config_read.c (top-level) and config_sub.c (nested config objects) */
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "config.h"

bool config_fail(char *err, const char *what, const char *key);
bool config_str_val(const Json *v, char *out, size_t cap, const char *key, char *err);
bool config_path_val(const Json *v, const char *cfg_dir, char *out, size_t cap, bool is_drafter, const char *key,
                     char *err);
bool config_num_val(const Json *v, double *out, const char *key, char *err);
bool config_key_has_nul(const Json *obj, size_t i, char *err);

bool config_slots(Config *c, const char *cfg_dir, const Json *v, char *err);
bool config_recur(Config *c, const char *cfg_dir, const Json *v, char *err);
bool config_set_served_name(Config *c, const char *s, size_t len, const char *what, char *err);
bool config_served_name(Config *c, const Json *v, char *err);
bool config_ignore_fields(Config *c, const Json *v, char *err);
bool config_vision(Config *c, const char *cfg_dir, const Json *v, char *err);
