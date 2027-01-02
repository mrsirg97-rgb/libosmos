/* CLI option parsing, argv --api-key scrubbing, and --tokenize subcommand (cli.h) */
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api_util.h"
#include "cli.h"
#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "server.h"

#define API_CTX_MIN 4096u
#define API_CTX_MAX 1048576u

const char kApiUsage[] =
    "usage:\n"
    "  osmos-api --config <pack-dir|osmos.json> [--port N] [--port-file <path>] [--host A]\n"
    "            [--engine <osmos-serve>] [--ctx N|Nk|Nm] [--kv-tokens N|Nk|Nm|auto | --kv-gb GiB]\n"
    "            [--max-body-mb 1..128] [--api-key <key>] [--allow-origin <origin>]...\n"
    "            [--allow-host <host[:port]>]... [--keepalive-ms N] [--no-cache-prompt] [--check]\n"
    "  osmos-api --model <first.gguf> [--engram <gguf>] [--stream-ngram] [--drafter <inline|gguf>]\n"
    "            [--overlay <gguf>] [--vision <mmproj>] [--parallel 1..64] [--q8-dense | --q5k-dense]\n"
    "            [--int4 | --int4-dense] [--kv-q8 | --kv-q4] [--served-name <id>] [server flags above]\n"
    "  osmos-api --tokenize --model <first shard>\n"
    "  osmos-api --version | --help | -h\n";

int cli_die(const char *why)
{
  fprintf(stderr, "osmos-api: %s\n", why);
  return 1;
}

unsigned cli_parse_ctx(const char *s)
{
  unsigned long long n = 0;
  if (!s || !api_parse_scaled_u64(s, strlen(s), true, API_CTX_MIN, API_CTX_MAX, &n))
    return 0;
  return (unsigned)n;
}

int cli_parse_port(const char *s)
{
  if (!s || *s < '0' || *s > '9')
    return -1;
  errno = 0;
  char *end = NULL;
  const long v = strtol(s, &end, 10);
  return errno || *end || v < 0 || v > 65535 ? -1 : (int)v;
}

/* parse "--flag value" or "--flag=value": 1 matched, 0 not matched, -1 missing value; sets *mut_val to writable argv */
static int match_opt(int argc, char **argv, int *i, const char *flag, const char **val, char **mut_val)
{
  char *a = argv[*i];
  const size_t n = strlen(flag);
  if (!strcmp(a, flag))
  {
    if (*i + 1 >= argc)
      return -1;
    char *next = argv[++(*i)];
    *val = next;
    if (mut_val)
      *mut_val = next;
    return 1;
  }
  if (!strncmp(a, flag, n) && a[n] == '=')
  {
    *val = a + n + 1;
    if (mut_val)
      *mut_val = a + n + 1;
    return 1;
  }
  return 0;
}

static void scrub_str(char *p)
{
  if (p)
    api_scrub(p, strlen(p));
}

static bool has_model_companion(const ConfigModelOpts *m)
{
  return m->engram || m->drafter || m->overlay || m->vision || m->parallel_arg || m->served_name || m->stream_ngram ||
         m->q8_dense || m->q5k_dense || m->int4 || m->int4_dense || m->kv_q8 || m->kv_q4;
}

ConfigModelOpts cli_model_opts(const ApiCli *cli)
{
  ConfigModelOpts o = cli->model_opts;
  o.model = cli->model_path;
  return o;
}

bool cli_parse(int argc, char **argv, ApiCli *out)
{
  memset(out, 0, sizeof *out);
  out->host = "127.0.0.1";
  const char *key_arg = NULL;
  char *key_argv_mut = NULL;
  for (int i = 1; i < argc; i++)
  {
    const char *a = argv[i], *v = NULL;
    char *mv = NULL;
    int m = 0;
    if (!strcmp(a, "--help") || !strcmp(a, "-h"))
      out->want_help = true;
    else if (!strcmp(a, "--version"))
      out->want_version = true;
    else if (!strcmp(a, "--tokenize"))
      out->want_tokenize = true;
    else if (!strcmp(a, "--check"))
      out->want_check = true;
    else if (!strcmp(a, "--no-cache-prompt"))
      out->no_cache_prompt = true;
    else if (!strcmp(a, "--stream-ngram"))
      out->model_opts.stream_ngram = true;
    else if (!strcmp(a, "--q8-dense"))
      out->model_opts.q8_dense = true;
    else if (!strcmp(a, "--q5k-dense"))
      out->model_opts.q5k_dense = true;
    else if (!strcmp(a, "--int4"))
      out->model_opts.int4 = true;
    else if (!strcmp(a, "--int4-dense"))
      out->model_opts.int4_dense = true;
    else if (!strcmp(a, "--kv-q8"))
      out->model_opts.kv_q8 = true;
    else if (!strcmp(a, "--kv-q4"))
      out->model_opts.kv_q4 = true;
    else if ((m = match_opt(argc, argv, &i, "--config", &v, NULL)) != 0)
      out->cfg_path = v;
    else if ((m = match_opt(argc, argv, &i, "--model", &v, NULL)) != 0)
      out->model_path = v;
    else if ((m = match_opt(argc, argv, &i, "--engram", &v, NULL)) != 0)
      out->model_opts.engram = v;
    else if ((m = match_opt(argc, argv, &i, "--drafter", &v, NULL)) != 0)
      out->model_opts.drafter = v;
    else if ((m = match_opt(argc, argv, &i, "--overlay", &v, NULL)) != 0)
      out->model_opts.overlay = v;
    else if ((m = match_opt(argc, argv, &i, "--vision", &v, NULL)) != 0)
      out->model_opts.vision = v;
    else if ((m = match_opt(argc, argv, &i, "--parallel", &v, NULL)) != 0)
      out->model_opts.parallel_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--served-name", &v, NULL)) != 0)
      out->model_opts.served_name = v;
    else if ((m = match_opt(argc, argv, &i, "--engine", &v, NULL)) != 0)
      out->engine_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--host", &v, NULL)) != 0)
      out->host = v;
    else if ((m = match_opt(argc, argv, &i, "--port", &v, NULL)) != 0)
      out->port_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--port-file", &v, NULL)) != 0)
      out->port_file = v;
    else if ((m = match_opt(argc, argv, &i, "--ctx", &v, NULL)) != 0)
      out->ctx_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--kv-tokens", &v, NULL)) != 0)
      out->kv_tok_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--kv-gb", &v, NULL)) != 0)
      out->kv_gb_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--max-body-mb", &v, NULL)) != 0)
      out->body_mb_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--api-key", &v, &mv)) != 0)
    {
      if (m > 0)
      {
        scrub_str(key_argv_mut); /* scrub any earlier --api-key before replacing */
        key_arg = v, key_argv_mut = mv;
      }
    }
    else if ((m = match_opt(argc, argv, &i, "--keepalive-ms", &v, NULL)) != 0)
      out->ka_arg = v;
    else if ((m = match_opt(argc, argv, &i, "--allow-origin", &v, NULL)) != 0)
    {
      if (m > 0)
      {
        if (out->n_allow == API_ORIGINS_MAX || !server_valid_origin(v))
          return scrub_str(key_argv_mut),
                 cli_die("--allow-origin: expected http(s)://host[:port] (no path, query, trailing '/', or '*'), 16 at most"),
                 false;
        out->allow[out->n_allow++] = v;
      }
    }
    else if ((m = match_opt(argc, argv, &i, "--allow-host", &v, NULL)) != 0)
    {
      if (m > 0)
      {
        if (out->n_allow_hosts == API_HOSTS_MAX || !server_valid_allow_host(v))
          return scrub_str(key_argv_mut),
                 cli_die("--allow-host: expected host[:port] or [ipv6][:port] (no scheme, path, whitespace, or '*'), 16 at most"),
                 false;
        out->allow_hosts[out->n_allow_hosts++] = v;
      }
    }
    else
    {
      char why[160];
      snprintf(why, sizeof why, "unknown flag %.64s (try --help)", a);
      return scrub_str(key_argv_mut), cli_die(why), false;
    }
    if (m < 0)
    {
      char why[128];
      snprintf(why, sizeof why, "%s requires a value", a);
      return scrub_str(key_argv_mut), cli_die(why), false;
    }
  }
  const char *env_key = !key_arg ? getenv("OSMOS_API_KEY") : NULL;
  const char *eff_key = key_arg ? key_arg : (env_key && env_key[0] ? env_key : NULL);
  if (eff_key)
  {
    const size_t kl = strlen(eff_key);
    /* (no edge whitespace: a header's value is read trimmed, so such a key could never match) */
    if (!kl || kl >= sizeof out->api_key || strpbrk(eff_key, "\r\n") || isspace((unsigned char)eff_key[0]) ||
        isspace((unsigned char)eff_key[kl - 1]))
    {
      scrub_str(key_argv_mut);
      unsetenv("OSMOS_API_KEY");
      return cli_die("--api-key / OSMOS_API_KEY: non-empty string under 256 bytes, no newlines or edge whitespace"), false;
    }
    memcpy(out->api_key, eff_key, kl + 1);
    out->has_api_key = true;
  }
  /* scrub secret from argv (/proc/<pid>/cmdline) and environment (not inherited by osmos-serve) */
  scrub_str(key_argv_mut);
  unsetenv("OSMOS_API_KEY");
  if (!out->want_help && !out->want_version)
  {
    if (out->cfg_path && out->model_path)
      return api_scrub(out->api_key, sizeof out->api_key), cli_die("--config and --model cannot both be given"), false;
    if (has_model_companion(&out->model_opts))
    {
      api_scrub(out->api_key, sizeof out->api_key);
      if (out->cfg_path)
        return cli_die("model flags (--engram, --drafter, --parallel, ...) apply to --model only (set them in osmos.json with --config)"),
               false;
      if (out->want_tokenize)
        return cli_die("--tokenize takes --model <first shard> only"), false;
      if (!out->model_path)
        return cli_die("model flags require --model <first shard>"), false;
    }
  }
  return true;
}

int cli_tokenize(const char *model)
{
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_header(model, err);
  Tokenizer *t = g ? tokenizer_create(g, err) : NULL;
  gguf_destroy(g);
  if (!t)
    return cli_die(err);
  JsonBuf in = {0};
  char buf[1 << 16];
  size_t k;
  while ((k = fread(buf, 1, sizeof buf, stdin)) > 0)
  {
    json_put(&in, buf, k);
    if (in.oom)
      break;
  }
  const bool io_err = ferror(stdin) != 0;
  if (in.oom || io_err)
    return free(in.p), tokenizer_destroy(t), cli_die(in.oom ? "out of memory reading stdin" : "error reading stdin");
  int32_t *ids = malloc((in.n + 1) * sizeof *ids);
  const int64_t n = ids ? tokenizer_encode(t, in.p ? in.p : "", in.n, true, ids, in.n + 1) : -1;
  if (n < 0 || (size_t)n > in.n + 1)
    return free(ids), free(in.p), tokenizer_destroy(t),
           cli_die(ids ? "tokenizer_encode failed" : "out of memory");
  for (int64_t i = 0; i < n; i++)
    printf(i ? ",%d" : "%d", ids[i]);
  printf("\n");
  free(ids), free(in.p), tokenizer_destroy(t);
  return 0;
}
