#pragma once
#include "model.h"
#include "proto.h"

// A prompt read so far, kept apart from decode: a reply never advances it, so another request can start from it.
struct Snapshot
{
  std::vector<int> prefix;
  Memory memory;
  HipBuf<float> last;
  explicit Snapshot(int cap) : memory(cap), last(hidden) {}
  Snapshot(const Snapshot &) = delete;
  Snapshot &operator=(const Snapshot &) = delete;
  Snapshot(Snapshot &&) noexcept = default;
  Snapshot &operator=(Snapshot &&) noexcept = default;
  bool starts(const std::vector<int> &prompt) const
  {
    return !prefix.empty() && prefix.size() <= prompt.size() && std::equal(prefix.begin(), prefix.end(), prompt.begin());
  }
  void keep(const Model &m, const std::vector<int> &prompt)
  {
    if (m.pos < 0 || size_t(m.pos) > prompt.size())
      throw std::runtime_error("invalid snapshot length");
    prefix.clear(); // a copy that fails leaves nothing to start from
    memory.copy(m.memory, size_t(m.pos));
    ok(hipMemcpy(last.get(), m.last.get(), hidden * sizeof(float), hipMemcpyDeviceToDevice));
    ok(hipStreamSynchronize(nullptr));
    prefix.assign(prompt.begin(), prompt.begin() + m.pos);
  }
  void restore(Model &m) const
  {
    m.memory.copy(memory, prefix.size());
    ok(hipMemcpy(m.last.get(), last.get(), hidden * sizeof(float), hipMemcpyDeviceToDevice));
    m.pos = int(prefix.size());
  }
};
