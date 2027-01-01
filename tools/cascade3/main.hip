#include "session.h"
#include <chrono>
#include <csignal>
#include <iostream>
#include <memory>

namespace
{
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct GgufGuard
{
  Gguf *g = nullptr;
  explicit GgufGuard(Gguf *p) : g(p) {}
  ~GgufGuard()
  {
    if (g)
      gguf_destroy(g);
  }
  GgufGuard(const GgufGuard &) = delete;
  GgufGuard &operator=(const GgufGuard &) = delete;
  Gguf *get() const noexcept { return g; }
};

bool emit_stdout(const std::string &s)
{
  if (s.empty())
    return !ferror(stdout);
  if (fwrite(s.data(), 1, s.size(), stdout) != s.size())
    return false;
  return fflush(stdout) == 0 && !ferror(stdout);
}

std::unique_ptr<Model> open_model(const char *path, int cap, int copies)
{
  char err[OSMOS_ERR] = "";
  GgufGuard g(gguf_create(path, err));
  if (!g.get())
    throw std::runtime_error(err);
  validate(g.get());
  const GgufKv *ctx_kv = gguf_kv(g.get(), "nemotron_h_moe.context_length");
  int64_t trained = 0;
  if (!ctx_kv || ctx_kv->type == GGUF_ARRAY || !gguf_int(ctx_kv, 0, &trained) || cap > trained)
    throw std::runtime_error("requested context exceeds model context");
  // 1 GiB covers a chunk's buffers (about 450 MiB), allocation rounding and the runtime.
  size_t free_bytes = 0, total_bytes = 0, need = (size_t(1) << 30) + Model::bytes(cap, copies);
  ok(hipMemGetInfo(&free_bytes, &total_bytes));
  for (size_t i = 0; i < g.get()->n_tensors; ++i)
  {
    const size_t tb = g.get()->tensors[i].bytes;
    if (tb > SIZE_MAX - need)
      throw std::runtime_error("weight size overflow");
    need += tb;
  }
  if (need > free_bytes)
    throw std::runtime_error("insufficient free HIP memory for model, context and scratch");
  return std::make_unique<Model>(path, g.get(), cap);
}

// One prompt's greedy ids to stdout, its times to stderr; CASCADE_LOGITS names a file for the logits after each
// chunk read.
int run_once(const char *path, int chunk, int gen)
{
  std::vector<int> prompt;
  for (std::string tok; std::cin >> tok;)
  {
    int id = -1;
    const char *end = tok.data() + tok.size();
    const auto parsed = std::from_chars(tok.data(), end, id);
    if (parsed.ec != std::errc() || parsed.ptr != end || id < 0 || id >= vocab || prompt.size() >= size_t(limit - gen))
      throw std::runtime_error("invalid token or length");
    prompt.push_back(id);
  }
  if (!std::cin.eof() || prompt.empty())
    throw std::runtime_error("invalid prompt");
  auto mp = open_model(path, int(prompt.size()) + gen, 1);
  Model &m = *mp;
  const OsmosSampling greedy = {};
  const char *to = getenv("CASCADE_LOGITS");
  FileGuard dump(to ? fopen(to, "wbx") : nullptr);
  if (to && !dump.f)
    throw std::runtime_error("cannot create logits dump");
  const auto start = Clock::now();
  int id = -1;
  std::vector<float> logits;
  while (m.pos < int(prompt.size()))
  {
    m.forward(prompt.data() + m.pos, std::min(chunk, int(prompt.size()) - m.pos));
    if (!to && m.pos < int(prompt.size()))
      continue;
    id = m.pick(greedy);
    logits = m.read_logits();
    if (to && fwrite(logits.data(), sizeof(float), vocab, dump.f) != vocab)
      throw std::runtime_error("cannot write logits dump");
  }
  const double read = since(start);
  if (to && fflush(dump.f))
    throw std::runtime_error("cannot write logits dump");
  fprintf(stderr, "prompt=%zu chunk=%d first=%d logit=%.8g ttft_s=%.6f\n", prompt.size(), chunk, id, logits[id], read);
  const auto decode = Clock::now();
  int made = 1;
  for (printf("%d", id); made < gen && id != eos; ++made)
  {
    m.forward(&id, 1);
    id = m.pick(greedy);
    printf(" %d", id);
  }
  puts("");
  fprintf(stderr, "decode_steps=%d seconds=%.6f\n", made - 1, since(decode));
  return 0;
}

class Server
{
public:
  explicit Server(const ServerOpts &opts)
      : mp(open_model(opts.model.c_str(), opts.cap, opts.cache_on ? 3 : 1)), cap(opts.cap), chunk(opts.chunk),
        cache_on(opts.cache_on), cmdq(STDIN_FILENO, [](const std::string &msg) { (void)emit_stdout(msg); })
  {
    if (cache_on)
    {
      slots.reserve(2);
      slots.emplace_back(cap);
      slots.emplace_back(cap);
    }
  }
  ~Server() { (void)hipDeviceSynchronize(); }
  void loop()
  {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    printf("READY %d stop multi=1\n", cap);
    if (fflush(stdout) != 0 || ferror(stdout))
      return;
    for (std::string line; cmdq.next_command(line);)
    {
      if (ferror(stdout))
        return;
      if (line == "RESET")
      {
        for (auto &slot : slots)
          slot.prefix.clear();
        mp->pos = 0;
        mp->memory.clear();
        if (puts("RESET") == EOF || fflush(stdout) != 0 || ferror(stdout))
          return;
      }
      else
      {
        Request r;
        const std::string refused = parse_gen(line, r, cap);
        if (!refused.empty())
        {
          if (!emit_stdout(format_err(r.has_rid, r.rid, refused)))
            return;
        }
        else if (!answer(r))
          return;
      }
    }
  }

private:
  std::unique_ptr<Model> mp;
  std::vector<Snapshot> slots;
  int cap, chunk, victim = 0;
  bool cache_on;
  CommandQueue cmdq;

  // The longest kept start of the prompt, or an empty state.
  int resume(const std::vector<int> &prompt, int *matched)
  {
    int from = -1;
    for (int i = 0; i < int(slots.size()); ++i)
      if (slots[i].starts(prompt) && (from < 0 || slots[i].prefix.size() > slots[from].prefix.size()))
        from = i;
    *matched = from;
    mp->pos = 0;
    if (from < 0)
      mp->memory.clear();
    else
      slots[from].restore(*mp);
    return from < 0 ? victim : from;
  }

  // Rows held so far of the prompt's: osmos-api keeps a waiting client's stream open on these.
  void progress(long long rid, int length, int reused, double seconds) const
  {
    const double rate = seconds > 0.0 ? (mp->pos - reused) / seconds : 0.0;
    printf("PP %lld %d %d %.6f %.6f %d %s\n", rid, mp->pos, length, seconds * 1000.0, rate, reused,
           reused ? "slot" : "none");
  }

  bool answer(const Request &r) // false: the input or output stream ended
  {
    int matched = -1;
    try
    {
      const auto start = Clock::now();
      const bool use_cache = cache_on && !r.no_cache && !slots.empty();
      int slot = -1;
      if (use_cache)
        slot = resume(r.prompt, &matched);
      else
        mp->pos = 0, mp->memory.clear();
      const int reused = mp->pos, length = int(r.prompt.size());
      Heard heard = Heard::nothing;
      while (mp->pos < length && heard == Heard::nothing)
      {
        mp->forward(r.prompt.data() + mp->pos, std::min(chunk, length - mp->pos));
        mp->settle();
        heard = cmdq.poll_active(r.rid);
        if (mp->pos < length && heard == Heard::nothing)
        {
          progress(r.rid, length, reused, since(start));
          if (ferror(stdout))
            return false;
        }
      }
      if (heard == Heard::nothing)
        heard = cmdq.poll_active(r.rid);
      if (heard == Heard::quit)
        return false;
      int id = eos, made = 0;
      if (heard == Heard::nothing)
      {
        id = mp->pick(r.sampling);
        if (use_cache)
        {
          if (mp->pos != reused)
            slots[slot].keep(*mp, r.prompt);
          victim = 1 - slot;
        }
      }
      else if (use_cache && mp->pos != reused)
      {
        // a read stopped part-way is kept too: the same prompt goes on from there
        slots[slot].keep(*mp, r.prompt);
        victim = 1 - slot;
      }
      const double read = since(start);
      if (heard == Heard::nothing)
        progress(r.rid, length, reused, read);
      const auto decode = Clock::now();
      while (heard == Heard::nothing)
      {
        printf("T %lld %d\n", r.rid, id);
        if (ferror(stdout))
          return false;
        if (++made >= r.gen || id == eos)
          break;
        heard = cmdq.poll_active(r.rid);
        if (heard != Heard::nothing)
          break;
        mp->forward(&id, 1);
        id = mp->pick(r.sampling);
      }
      if (heard == Heard::quit)
        return false;
      printf("DONE %lld %d %d %.6f %.6f %s 0 0 %d 0 0\n", r.rid, made, length, read * 1000.0, since(decode) * 1000.0,
             heard == Heard::stop ? "cancel" : id == eos ? "stop" : "length", reused);
      return fflush(stdout) == 0 && !ferror(stdout);
    }
    catch (const std::exception &e)
    {
      // Invalidate host-side slot & position state before any throwing GPU cleanup.
      mp->pos = 0;
      if (matched >= 0 && matched < int(slots.size()))
        slots[matched].prefix.clear();
      try
      {
        mp->recover();
      }
      catch (...)
      {
      }
      return emit_stdout(format_err(true, r.rid, e.what()));
    }
  }
};
} // namespace

int main(int argc, char **argv)
try
{
  signal(SIGPIPE, SIG_IGN);
  (void)hipSetDeviceFlags(hipDeviceScheduleBlockingSync);
  if (argc >= 2 && argv[1][0] == '-')
    return Server(parse_server_opts(argc, argv)).loop(), 0;
  if (argc != 4)
    throw std::runtime_error("usage: osmos-serve-cascade3 MODEL CHUNK NEW_TOKENS < ids");
  return run_once(argv[1], positive(argv[2], max_chunk), positive(argv[3], limit - 1));
}
catch (const std::exception &e)
{
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
