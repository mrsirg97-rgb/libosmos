#pragma once
#include "cascade.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <deque>
#include <functional>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
extern "C"
{
#include "osmos/serve/gen.h"
}

constexpr size_t kMaxLineBytes = 16u << 20;
constexpr size_t kMaxQueue = 64;
constexpr size_t kRidPreviewBytes = 4096;

struct Request
{
  long long rid = 0;
  bool has_rid = false;
  int gen = 0;
  bool no_cache = false;
  std::vector<int> prompt;
  OsmosSampling sampling = {};
};

struct ServerOpts
{
  std::string model;
  int cap = 0;
  int chunk = max_chunk;
  bool cache_on = true;
};

inline int positive(const std::string &value, int maximum)
{
  int result = 0;
  const char *end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, result);
  if (parsed.ec != std::errc() || parsed.ptr != end || result < 1 || result > maximum)
    throw std::runtime_error("invalid positive integer or value over limit");
  return result;
}

inline std::string sanitize_err(const std::string &why)
{
  std::string out;
  out.reserve(why.size());
  for (char c : why)
    out.push_back((c == '\n' || c == '\r' || c == '\0') ? ' ' : c);
  return out;
}

inline std::string format_err(bool has_rid, long long rid, const std::string &why)
{
  const std::string clean = sanitize_err(why);
  if (has_rid)
    return "ERR " + std::to_string(rid) + " " + clean + "\n";
  return "ERR " + clean + "\n";
}

inline ServerOpts parse_server_opts(int argc, const char *const *argv)
{
  ServerOpts opts;
  for (int i = 1; i < argc; ++i)
  {
    const std::string flag = argv[i];
    if (flag == "--no-guess")
      continue;
    if (flag == "--no-cache-prompt")
    {
      opts.cache_on = false;
      continue;
    }
    const bool known_val = flag == "--model" || flag == "--max-context" || flag == "--max-tokens" ||
                           flag == "--parallel" || flag == "--eos" || flag == "--budget";
    if (!known_val)
      throw std::runtime_error("unsupported Cascade option " + flag);
    if (++i >= argc)
      throw std::runtime_error("missing engine argument for " + flag);
    const std::string value = argv[i];
    if (flag == "--model")
    {
      if (value.empty())
        throw std::runtime_error("Cascade needs --model");
      opts.model = value;
    }
    else if (flag == "--max-context")
      opts.cap = positive(value, limit);
    else if (flag == "--max-tokens")
      opts.chunk = positive(value, max_chunk);
    else if (!(flag == "--parallel" && value == "1") && !(flag == "--eos" && value == std::to_string(eos)) &&
             !(flag == "--budget" && value == "auto"))
      throw std::runtime_error("unsupported Cascade option " + flag + " " + value);
  }
  if (opts.model.empty())
    throw std::runtime_error("Cascade needs --model");
  if (opts.cap < 2)
    throw std::runtime_error("Cascade needs --max-context >= 2");
  return opts;
}

// A GEN line as a request, or why it is refused (its rid kept whenever present, including GRAMMAR/IMG/malformed lines).
inline std::string parse_gen(const std::string &line, Request &r, int cap)
{
  r = Request{};
  if (line == "GRAMMAR" || line.rfind("GRAMMAR ", 0) == 0)
  {
    r.has_rid = gen_line_rid(line.data(), line.size(), &r.rid);
    return "Cascade 3 does not support structured outputs (GRAMMAR)";
  }
  if (line == "IMG" || line.rfind("IMG ", 0) == 0)
  {
    r.has_rid = gen_line_rid(line.data(), line.size(), &r.rid);
    return "Cascade 3 reads text only (IMG not supported)";
  }
  std::string copy = line;
  Gen g;
  char why[256] = "";
  std::string refused;
  if (!gen_parse(copy.data(), &g, why, sizeof why))
  {
    refused = why[0] ? why : "invalid GEN";
    if (g.has_rid)
      r.has_rid = true, r.rid = g.rid;
    else
      r.has_rid = gen_line_rid(line.data(), line.size(), &r.rid);
    gen_free(&g);
    return refused;
  }
  r.has_rid = g.has_rid;
  r.rid = g.rid;
  if (!g.has_rid)
    refused = "GEN needs rid=<id>";
  else if (g.n_img || g.spec == 1)
    refused = "Cascade 3 reads text, without a drafter";
  else if (g.has_grammar)
    refused = "Cascade 3 does not support structured outputs (grammar=1)";
  else if (g.think_budget || g.think_close >= 0 || g.think_ban >= 0 || g.n_think_open || g.n_think_force ||
           g.n_think_force2 || g.think_multi)
    refused = "Cascade 3 does not support thinking budgets";
  else if (!g.n || cap < 2 || g.n >= uint32_t(cap) || g.max_new < 0 ||
           (g.max_new > 0 && g.max_new > cap - int(g.n)))
    refused = "prompt and max_new do not fit the context";
  else if (std::any_of(g.ids, g.ids + g.n, [](int32_t id) { return id < 0 || id >= vocab; }))
    refused = "a token outside the vocabulary";
  else
  {
    r.prompt.assign(g.ids, g.ids + g.n);
    r.gen = g.max_new == 0 ? int(cap - int(g.n)) : int(g.max_new);
    r.no_cache = g.no_cache;
    r.sampling = g.samp;
  }
  gen_free(&g);
  return refused;
}

enum class Heard
{
  nothing,
  stop,
  quit
};

enum class ReadStatus
{
  none,
  line,
  too_long,
  bad_nul,
  eof
};

struct ReadLine
{
  ReadStatus status = ReadStatus::none;
  std::string text;
};

// Bounded POSIX line reader: never blocks on a partial line when polling, strips CR, rejects NUL and oversized lines.
class LineReader
{
public:
  explicit LineReader(int fd = STDIN_FILENO, size_t max_bytes = kMaxLineBytes) : fd_(fd), max_bytes_(max_bytes) {}

  bool next(ReadLine &out, bool blocking)
  {
    if (extract(out))
      return true;
    while (read_more(blocking))
    {
      if (extract(out))
        return true;
    }
    if (eof_ && extract(out))
      return true;
    return false;
  }

private:
  int fd_;
  size_t max_bytes_;
  std::string buf_;
  size_t off_ = 0;
  bool eof_ = false;
  bool discarding_ = false;
  std::string discard_head_;

  void compact()
  {
    if (off_ == buf_.size())
      buf_.clear(), off_ = 0;
    else if (off_ >= 65536)
      buf_.erase(0, off_), off_ = 0;
  }

  bool read_more(bool blocking)
  {
    if (eof_)
      return false;
    if (!blocking)
    {
      pollfd pfd{fd_, POLLIN, 0};
      int pr = 0;
      do
        pr = poll(&pfd, 1, 0);
      while (pr < 0 && errno == EINTR);
      if (pr == 0)
        return false;
      if (pr < 0 || (pfd.revents & POLLNVAL))
      {
        eof_ = true;
        return false;
      }
    }
    char tmp[8192];
    ssize_t k = 0;
    do
      k = read(fd_, tmp, sizeof tmp);
    while (k < 0 && errno == EINTR);
    if (k > 0)
    {
      buf_.append(tmp, size_t(k));
      return true;
    }
    if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
      return false;
    eof_ = true;
    return false;
  }

  bool extract(ReadLine &out)
  {
    if (discarding_)
    {
      const size_t nl = buf_.find('\n', off_);
      if (nl != std::string::npos)
      {
        off_ = nl + 1;
        compact();
        discarding_ = false;
        out = {ReadStatus::too_long, std::move(discard_head_)};
        discard_head_.clear();
        return true;
      }
      buf_.clear();
      off_ = 0;
      if (eof_)
      {
        discarding_ = false;
        out = {ReadStatus::too_long, std::move(discard_head_)};
        discard_head_.clear();
        return true;
      }
      return false;
    }
    const size_t avail = buf_.size() - off_;
    const size_t nl = buf_.find('\n', off_);
    if (nl != std::string::npos)
    {
      const size_t len = nl - off_;
      if (len > max_bytes_)
      {
        const size_t keep = std::min(len, kRidPreviewBytes);
        out = {ReadStatus::too_long, buf_.substr(off_, keep)};
        off_ = nl + 1;
        compact();
        return true;
      }
      std::string line = buf_.substr(off_, len);
      off_ = nl + 1;
      compact();
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line.find('\0') != std::string::npos)
      {
        out = {ReadStatus::bad_nul, std::move(line)};
        return true;
      }
      out = {ReadStatus::line, std::move(line)};
      return true;
    }
    if (avail > max_bytes_)
    {
      const size_t keep = std::min(avail, kRidPreviewBytes);
      discard_head_ = buf_.substr(off_, keep);
      buf_.clear();
      off_ = 0;
      discarding_ = true;
      if (eof_)
      {
        discarding_ = false;
        out = {ReadStatus::too_long, std::move(discard_head_)};
        discard_head_.clear();
        return true;
      }
      return false;
    }
    if (eof_ && avail > 0)
    {
      std::string line = buf_.substr(off_, avail);
      buf_.clear();
      off_ = 0;
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line.find('\0') != std::string::npos)
      {
        out = {ReadStatus::bad_nul, std::move(line)};
        return true;
      }
      out = {ReadStatus::line, std::move(line)};
      return true;
    }
    if (eof_)
    {
      out = {ReadStatus::eof, {}};
      return true;
    }
    return false;
  }
};

// Serial engine command queue: accepts concurrent GEN/RESET while active without crashing, handles queued STOP, bounds
// queue depth, and preserves rid on protocol errors.
class CommandQueue
{
public:
  using EmitFn = std::function<void(const std::string &)>;

  CommandQueue(int fd, EmitFn emit, size_t max_queue = kMaxQueue, size_t max_line_bytes = kMaxLineBytes)
      : reader_(fd, max_line_bytes), emit_(std::move(emit)), max_queue_(max_queue)
  {
  }

  Heard poll_active(long long active_rid)
  {
    if (quit_)
      return Heard::quit;
    ReadLine rl;
    while (reader_.next(rl, false))
    {
      if (rl.status == ReadStatus::eof)
      {
        quit_ = true;
        return Heard::quit;
      }
      if (rl.status == ReadStatus::too_long || rl.status == ReadStatus::bad_nul)
      {
        emit_bad_line(rl);
        continue;
      }
      if (rl.text.empty())
        continue;
      if (rl.text == "QUIT")
      {
        quit_ = true;
        return Heard::quit;
      }
      if (rl.text == "STOP")
        return Heard::stop;
      if (rl.text.rfind("STOP ", 0) == 0)
      {
        long long srid = 0;
        if (!gen_rid(rl.text.c_str() + 5, &srid))
        {
          emit_(format_err(false, 0, "invalid STOP"));
          continue;
        }
        if (srid == active_rid)
          return Heard::stop;
        cancel_queued(srid);
        continue;
      }
      long long qrid = 0;
      const bool has_rid = gen_line_rid(rl.text.data(), rl.text.size(), &qrid);
      if (wait_q_.size() >= max_queue_)
      {
        emit_(format_err(has_rid, qrid, "wait queue full"));
        continue;
      }
      wait_q_.push_back(QueuedCmd{std::move(rl.text), has_rid, qrid});
    }
    return Heard::nothing;
  }

  bool next_command(std::string &out)
  {
    if (quit_)
      return false;
    if (!wait_q_.empty())
    {
      if (!drain_pending())
        return false;
      if (!wait_q_.empty())
      {
        out = std::move(wait_q_.front().line);
        wait_q_.pop_front();
        return true;
      }
      if (eof_seen_)
      {
        quit_ = true;
        return false;
      }
    }
    ReadLine rl;
    while (reader_.next(rl, true))
    {
      if (rl.status == ReadStatus::eof)
      {
        quit_ = true;
        return false;
      }
      if (rl.status == ReadStatus::too_long || rl.status == ReadStatus::bad_nul)
      {
        emit_bad_line(rl);
        continue;
      }
      if (rl.text.empty())
        continue;
      if (rl.text == "QUIT")
      {
        quit_ = true;
        return false;
      }
      if (rl.text == "STOP")
        continue;
      if (rl.text.rfind("STOP ", 0) == 0)
      {
        long long srid = 0;
        if (!gen_rid(rl.text.c_str() + 5, &srid))
          emit_(format_err(false, 0, "invalid STOP"));
        continue;
      }
      out = std::move(rl.text);
      return true;
    }
    quit_ = true;
    return false;
  }

  size_t queued() const { return wait_q_.size(); }

private:
  struct QueuedCmd
  {
    std::string line;
    bool has_rid = false;
    long long rid = 0;
  };

  LineReader reader_;
  EmitFn emit_;
  size_t max_queue_;
  bool quit_ = false;
  bool eof_seen_ = false;
  std::deque<QueuedCmd> wait_q_;

  bool drain_pending()
  {
    ReadLine rl;
    while (reader_.next(rl, false))
    {
      if (rl.status == ReadStatus::eof)
      {
        eof_seen_ = true;
        return true;
      }
      if (rl.status == ReadStatus::too_long || rl.status == ReadStatus::bad_nul)
      {
        emit_bad_line(rl);
        continue;
      }
      if (rl.text.empty() || rl.text == "STOP")
        continue;
      if (rl.text == "QUIT")
      {
        quit_ = true;
        return false;
      }
      if (rl.text.rfind("STOP ", 0) == 0)
      {
        long long srid = 0;
        if (!gen_rid(rl.text.c_str() + 5, &srid))
          emit_(format_err(false, 0, "invalid STOP"));
        else
          cancel_queued(srid);
        continue;
      }
      long long qrid = 0;
      const bool has_rid = gen_line_rid(rl.text.data(), rl.text.size(), &qrid);
      if (wait_q_.size() >= max_queue_)
      {
        emit_(format_err(has_rid, qrid, "wait queue full"));
        continue;
      }
      wait_q_.push_back(QueuedCmd{std::move(rl.text), has_rid, qrid});
    }
    return true;
  }

  void emit_bad_line(const ReadLine &rl)
  {
    long long rid = 0;
    const bool has_rid = gen_line_rid(rl.text.data(), rl.text.size(), &rid);
    emit_(format_err(has_rid, rid, rl.status == ReadStatus::too_long ? "line too long" : "line contains NUL byte"));
  }

  void cancel_queued(long long srid)
  {
    for (auto it = wait_q_.begin(); it != wait_q_.end(); ++it)
    {
      if (it->has_rid && it->rid == srid)
      {
        wait_q_.erase(it);
        emit_("DONE " + std::to_string(srid) + " 0 0 0.000000 0.000000 cancel 0 0 0 0 0\n");
        return;
      }
    }
  }
};
