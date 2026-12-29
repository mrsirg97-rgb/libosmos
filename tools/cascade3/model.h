#pragma once
#include "attention.h"
#include "ops.h"
#include "products.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
extern "C"
{
#include "osmos/gpu/ops.h"
#include "osmos/run/engine.h"
}

inline void ok(hipError_t e)
{
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}

template <class T = float> class HipBuf
{
public:
  HipBuf() = default;
  explicit HipBuf(size_t n, bool zero = true) : ptr_(alloc_mem(n, zero)) {}
  ~HipBuf() { reset(); }
  HipBuf(const HipBuf &) = delete;
  HipBuf &operator=(const HipBuf &) = delete;
  HipBuf(HipBuf &&o) noexcept : ptr_(o.ptr_) { o.ptr_ = nullptr; }
  HipBuf &operator=(HipBuf &&o) noexcept
  {
    if (this != &o)
      reset(), ptr_ = o.ptr_, o.ptr_ = nullptr;
    return *this;
  }
  void reset() noexcept
  {
    if (ptr_)
    {
      (void)hipFree(ptr_);
      ptr_ = nullptr;
    }
  }
  T *get() const noexcept { return ptr_; }
  operator T *() const noexcept { return ptr_; }

private:
  T *ptr_ = nullptr;
  static T *alloc_mem(size_t n, bool zero)
  {
    if (n > SIZE_MAX / sizeof(T))
      throw std::runtime_error("device allocation overflow");
    if (n == 0)
      return nullptr;
    T *p = nullptr;
    ok(hipMalloc(&p, n * sizeof(T)));
    if (zero)
    {
      const hipError_t e = hipMemset(p, 0, n * sizeof(T));
      if (e != hipSuccess)
      {
        (void)hipFree(p);
        ok(e);
      }
    }
    return p;
  }
};

struct FileGuard
{
  FILE *f = nullptr;
  explicit FileGuard(FILE *p) : f(p) {}
  ~FileGuard()
  {
    if (f)
      fclose(f);
  }
  FileGuard(const FileGuard &) = delete;
  FileGuard &operator=(const FileGuard &) = delete;
};

// What a conversation leaves behind besides its tokens. Keys and values are held in whole spans (attention.h).
constexpr size_t state_size = size_t(mamba_blocks) * inner * state, history_size = size_t(mamba_blocks) * channels * (taps - 1);
constexpr size_t whole_spans(size_t positions) { return positions ? (positions + kSpan - 1) / kSpan * kSpan : 0; }
struct Memory
{
  size_t stride; // floats a block's keys (or values) take
  HipBuf<float> states, history, keys, values;
  explicit Memory(int cap)
      : stride(cap >= 1 && cap <= limit ? whole_spans(size_t(cap)) * kv
                                        : throw std::runtime_error("invalid context capacity")),
        states(state_size), history(history_size), keys(attention_blocks * stride),
        values(attention_blocks * stride)
  {
  }
  Memory(const Memory &) = delete;
  Memory &operator=(const Memory &) = delete;
  Memory(Memory &&) noexcept = default;
  Memory &operator=(Memory &&) noexcept = default;
  static size_t bytes(int cap)
  {
    return sizeof(float) * (state_size + history_size + 2 * attention_blocks * whole_spans(size_t(cap)) * kv);
  }
  void copy(const Memory &from, size_t positions)
  {
    const size_t kv_floats = whole_spans(positions) * kv;
    if (kv_floats > stride || kv_floats > from.stride)
      throw std::runtime_error("snapshot copy exceeds context capacity");
    auto move = [](float *to, const float *source, size_t n)
    { ok(hipMemcpy(to, source, n * sizeof(float), hipMemcpyDeviceToDevice)); };
    move(states.get(), from.states.get(), state_size);
    move(history.get(), from.history.get(), history_size);
    if (kv_floats)
      for (int i = 0; i < attention_blocks; ++i)
      {
        move(keys.get() + size_t(i) * stride, from.keys.get() + size_t(i) * from.stride, kv_floats);
        move(values.get() + size_t(i) * stride, from.values.get() + size_t(i) * from.stride, kv_floats);
      }
  }
  void clear()
  {
    ok(hipMemset(states.get(), 0, state_size * sizeof(float)));
    ok(hipMemset(history.get(), 0, history_size * sizeof(float)));
  }
  void clear_all()
  {
    clear();
    ok(hipMemset(keys.get(), 0, attention_blocks * stride * sizeof(float)));
    ok(hipMemset(values.get(), 0, attention_blocks * stride * sizeof(float)));
  }
};

class Model
{
public:
  const int cap;
  Memory memory;
  int pos = 0;
  HipBuf<float> last; // the last row read, before the output norm: what pick reads

  Model(const char *path, const Gguf *g, int cap)
      : cap(cap), memory(cap), last(hidden), ids(max_chunk), index(max_chunk * active), picked(1),
        x(max_chunk * hidden), y(max_chunk * hidden), a(max_chunk * active * width),
        b(max_chunk * active * hidden), mixed(max_chunk * inner), shared(max_chunk * shared_width),
        scores(max_chunk * experts), coef(max_chunk * active), rows(max_chunk * kv), logits(vocab),
        shares(share_size(cap)), routes(1),
        scratch(std::max(ops_argmax_scratch(1), ops_sample_scratch(1)))
  {
    load(path, g);
  }
  ~Model() { (void)hipDeviceSynchronize(); }
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  // Device bytes past the weights for copies conversations: refused before anything is allocated.
  static size_t bytes(int cap, int copies)
  {
    return size_t(copies) * (Memory::bytes(cap) + hidden * sizeof(float)) + share_size(cap) * sizeof(float);
  }

  void forward(const int *tokens, int n)
  {
    if (n < 1 || n > max_chunk || pos < 0 || n > cap - pos)
      throw std::runtime_error("forward chunk out of context bounds");
    for (int i = 0; i < n; ++i)
      if (tokens[i] < 0 || tokens[i] >= vocab)
        throw std::runtime_error("a token outside the vocabulary");
    ok(hipMemcpy(ids.get(), tokens, size_t(n) * sizeof(int), hipMemcpyHostToDevice));
    embed<<<dim3(hidden / 128, n), 128>>>(at("token_embd.weight"), ids.get(), x.get());
    int m = 0, att = 0;
    for (int l = 0; schedule[l]; ++l)
    {
      prefix = "blk." + std::to_string(l) + ".";
      rms<<<n, 256>>>(x.get(), floats("attn_norm.weight"), y.get(), hidden, 1);
      if (schedule[l] == 'M')
        mamba(m++, n);
      else if (schedule[l] == 'E')
        moe(n);
      else
        attend(att++, n);
    }
    prefix.clear();
    ok(hipMemcpy(last.get(), x.get() + size_t(n - 1) * hidden, hidden * sizeof(float), hipMemcpyDeviceToDevice));
    pos += n;
    ok(hipGetLastError());
  }

  // The token after the last row: greedy at temperature 0, else drawn as osmos-serve draws it.
  int pick(const OsmosSampling &s)
  {
    rms<<<1, 256>>>(last.get(), floats("output_norm.weight"), y.get(), hidden, 1);
    dense("output.weight", y.get(), logits.get(), hidden, vocab, 1);
    ok(hipGetLastError());
    const float u = s.temperature > 0 ? ops_draw_uniform(s.seed, pos) : 0;
    const bool drawn = s.temperature > 0
                           ? ops_sample_batch(logits.get(), vocab, 1, vocab, s.temperature, s.top_p, s.top_k, s.min_p,
                                              &u, picked.get(), scratch.get(), nullptr)
                           : ops_argmax(logits.get(), vocab, 1, vocab, picked.get(), scratch.get(), nullptr);
    if (!drawn)
      throw std::runtime_error("no token to pick: sampling kernel failed");
    int id = -1;
    ok(hipMemcpy(&id, picked.get(), sizeof id, hipMemcpyDeviceToHost));
    if (id < 0 || id >= vocab)
      throw std::runtime_error("no token to pick: logits not finite");
    return id;
  }
  std::vector<float> read_logits() const
  {
    std::vector<float> host(vocab);
    ok(hipMemcpy(host.data(), logits.get(), vocab * sizeof(float), hipMemcpyDeviceToHost));
    return host;
  }

private:
  static size_t share_size(int cap) { return whole_spans(size_t(cap)) / kSpan * heads_q * kShare; }
  std::unordered_map<std::string, HipBuf<byte_t>> weights;
  std::string prefix;
  HipBuf<int> ids, index, picked;
  HipBuf<float> x, y, a, b, mixed, shared, scores, coef, rows, logits, shares;
  HipBuf<Routes> routes;
  HipBuf<byte_t> scratch;

  byte_t *at(const char *key) const { return weights.at(prefix + key).get(); }
  float *floats(const char *key) const { return reinterpret_cast<float *>(at(key)); }

  void load(const char *path, const Gguf *g)
  {
    FileGuard file(fopen(path, "rb"));
    if (!file.f)
      throw std::runtime_error("cannot open weights");
    std::vector<byte_t> buf(16 << 20);
    for (size_t i = 0; i < g->n_tensors; ++i)
    {
      const auto &t = g->tensors[i];
      HipBuf<byte_t> mem(t.bytes, false);
      if (fseeko(file.f, t.offset, SEEK_SET))
        throw std::runtime_error(t.name);
      for (size_t j = 0; j < t.bytes; j += buf.size())
      {
        const size_t n = std::min(buf.size(), size_t(t.bytes - j));
        if (fread(buf.data(), 1, n, file.f) != n)
          throw std::runtime_error(t.name);
        ok(hipMemcpy(mem.get() + j, buf.data(), n, hipMemcpyHostToDevice));
      }
      weights.emplace(t.name, std::move(mem));
    }
  }

  void dense(const char *key, const float *from, float *to, int cols, int out, int n, bool add = false, bool relu = false)
  {
    if (n > 1)
      dense_rows<kTile><<<dim3(out / kBlockRows, (n + kTile - 1) / kTile), kBlock>>>(at(key), from, to, cols, out, n, add, relu);
    else
      dense_rows<1><<<out / kBlockRows, kBlock>>>(at(key), from, to, cols, out, n, add, relu);
  }
  void mamba(int m, int n)
  {
    dense("ssm_in.weight", y.get(), a.get(), hidden, projection, n);
    conv<<<channels / 128, 128>>>(a.get(), memory.history.get() + size_t(m) * channels * (taps - 1),
                                  floats("ssm_conv1d.weight"), floats("ssm_conv1d.bias"), b.get(), n);
    scan<<<inner / 4, 128>>>(a.get(), b.get(), memory.states.get() + size_t(m) * inner * state, floats("ssm_a"),
                             floats("ssm_d"), floats("ssm_dt.bias"), mixed.get(), n);
    rms<<<n * groups, 256>>>(mixed.get(), floats("ssm_norm.weight"), b.get(), inner / groups, groups);
    dense("ssm_out.weight", b.get(), x.get(), inner, hidden, n, true);
  }
  void moe(int n)
  {
    gate<<<dim3(experts / 4, n), 128>>>(floats("ffn_gate_inp.weight"), y.get(), scores.get());
    select_routes<<<n, 32>>>(scores.get(), floats("exp_probs_b.bias"), index.get(), coef.get());
    group_routes<<<1, experts>>>(index.get(), routes.get(), n);
    expert_rows<false><<<dim3(width / kBlockRows, experts), kBlock>>>(at("ffn_up_exps.weight"), y.get(), a.get(), routes.get());
    expert_rows<true><<<dim3(hidden / kBlockRows, experts), kBlock>>>(at("ffn_down_exps.weight"), a.get(), b.get(), routes.get());
    dense("ffn_up_shexp.weight", y.get(), shared.get(), hidden, shared_width, n, false, true);
    dense("ffn_down_shexp.weight", shared.get(), x.get(), shared_width, hidden, n, true);
    mix<<<dim3(hidden / 128, n), 128>>>(x.get(), b.get(), coef.get());
  }
  void attend(int i, int n)
  {
    float *k = memory.keys.get() + size_t(i) * memory.stride, *v = memory.values.get() + size_t(i) * memory.stride;
    dense("attn_q.weight", y.get(), a.get(), hidden, inner, n);
    dense("attn_k.weight", y.get(), rows.get(), hidden, kv, n);
    dense("attn_v.weight", y.get(), v + size_t(pos) * kv, hidden, kv, n);
    store_keys<<<dim3(kv / 128, n), 128>>>(rows.get(), k, pos);
    if (n > 1)
      prompt_attention<<<dim3(heads_q, (n + kQueryRows - 1) / kQueryRows), 32 * kQueryRows / kQueries>>>(
          a.get(), k, v, b.get(), pos, n);
    else
    {
      one_shares<<<dim3(kv / head_dim, pos / kSpan + 1), 512>>>(a.get(), k, v, shares.get(), pos);
      one_join<<<heads_q, 32>>>(shares.get(), b.get(), pos);
    }
    dense("attn_output.weight", b.get(), x.get(), inner, hidden, n, true);
  }
};
