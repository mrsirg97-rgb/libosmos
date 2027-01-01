/* pure-host auto-fit hint cache path, read, atomic write, and stale-temp sweep (fit_hint.c) */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/run/engine.h"
#include "osmos/run/fit.h"

/* vision source identity hash (0 for text-only) mixed into slot store identity; false on I/O or OOM error.
   npu_tag: npu_dense_identity_tag of the encoder's share, 0 when the GPU alone encodes */
bool serve_vision_id(const char *mmproj, uint32_t tokens, const char *rows, uint64_t npu_tag, uint64_t *id_out);

/* compute fit-hint file path in cache_dir (or XDG_CACHE_HOME/osmos/fit -> ~/.cache/osmos/fit);
   ensures cache dir exists (0700) and sweeps stale .tmp files (>1h); returns false if path unavailable */
bool serve_fit_hint_path(char *out, size_t cap, const char *cache_dir, const char *gpu_id, const OsmosFiles *files,
                         const OsmosOptions *o, int lanes, const char *mmproj, uint32_t vision_tokens);

/* read and verify versioned + FNV-checksummed fit hint; on corruption emits NOTE and unlinks path */
bool serve_fit_hint_read(const char *path, FitHint *out);

/* durably write versioned + FNV-checksummed fit hint via O_CREAT|O_EXCL|O_NOFOLLOW + fsync + rename */
bool serve_fit_hint_write(const char *path, const FitHint *hint);
