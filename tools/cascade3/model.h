#pragma once
#include "attention.h"
#include "buffers.h"
#include "experts.h"
#include "ops.h"
#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <vector>
extern "C"
{
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/engine.h"
}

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
      : cap(cap), memory(cap), last(hidden), ids(max_chunk), index(max_chunk * active), picked(2),
        x(max_chunk * hidden), y(max_chunk * hidden), sum(max_chunk * hidden), a(max_chunk * active * width),
        b(max_chunk * active * hidden), mixed(max_chunk * inner), shared(max_chunk * shared_width),
        scores(max_chunk * experts), coef(max_chunk * active), rows(max_chunk * kv), logits(vocab),
        shares(share_size(cap)), x16(max_chunk * inner * sizeof(_Float16)),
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
    bool owed = false; // sum holds a residual x does not have yet: the next norm adds it
    for (int l = 0; schedule[l]; ++l)
    {
      prefix = "blk." + std::to_string(l) + ".";
      norm<<<dim3(1, whole_tiles(n)), 256>>>(x.get(), owed ? sum.get() : nullptr, floats("attn_norm.weight"), y.get(),
                                             f16(x16), overflow(), hidden, n);
      owed = schedule[l] != 'E';
      if (schedule[l] == 'M')
        mamba(m++, n);
      else if (schedule[l] == 'E')
        moe(n);
      else
        attend(att++, n);
    }
    prefix.clear();
    static_assert(schedule[sizeof schedule - 2] == 'E'); // mix leaves nothing owed
    ok(hipMemcpy(last.get(), x.get() + size_t(n - 1) * hidden, hidden * sizeof(float), hipMemcpyDeviceToDevice));
    pos += n;
    ok(hipGetLastError());
  }

  // The token after the last row: greedy at temperature 0, else drawn as osmos-serve draws it.
  int pick(const OsmosSampling &s)
  {
    norm<<<dim3(1, MM_TILE), 256>>>(last.get(), nullptr, floats("output_norm.weight"), nullptr, f16(x16), overflow(), hidden, 1);
    dense("output.weight", logits.get(), hidden, vocab, 1);
    ok(hipGetLastError());
    const float u = s.temperature > 0 ? ops_draw_uniform(s.seed, pos) : 0;
    const bool drawn = s.temperature > 0
                           ? ops_sample_batch(logits.get(), vocab, 1, vocab, s.temperature, s.top_p, s.top_k, s.min_p,
                                              &u, picked.get(), scratch.get(), nullptr)
                           : ops_argmax(logits.get(), vocab, 1, vocab, picked.get(), scratch.get(), nullptr);
    if (!drawn)
      throw std::runtime_error("no token to pick: sampling kernel failed");
    const int id = settle();
    if (id < 0 || id >= vocab)
      throw std::runtime_error("no token to pick: logits not finite");
    return id;
  }
  // Waits for the steps so far; refuses them when an input went past F16's range. Returns what picked holds.
  int settle()
  {
    int got[2] = {-1, 0};
    ok(hipMemcpy(got, picked.get(), sizeof got, hipMemcpyDeviceToHost));
    if (got[1])
    {
      ok(hipMemset(overflow(), 0, sizeof(int)));
      throw std::runtime_error("an activation went past F16's range");
    }
    return got[0];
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
  HipBuf<int> ids, index, picked; // picked: the token, then the flag an input past F16's range sets
  HipBuf<float> x, y, sum, a, b, mixed, shared, scores, coef, rows, logits, shares;
  HipBuf<byte_t> x16, scratch;
  Experts routed;

  byte_t *at(const char *key) const { return weights.at(prefix + key).get(); }
  int *overflow() const { return picked.get() + 1; }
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

  // osmos's products (mm.h) of x16's rows, a prompt's and decode's one alike: a row's bits do not depend on n.
  void dense(const char *key, float *to, int cols, int out, int n)
  {
    if (!mm_tokens_x16(QTYPE_Q8_0, at(key), out, to, out, nullptr, 0, nullptr, 0, cols, x16.get(), n, nullptr))
      throw std::runtime_error(prefix + key + ": the product was not launched");
  }
  void mamba(int m, int n)
  {
    dense("ssm_in.weight", a.get(), hidden, projection, n);
    conv<<<channels / 128, 128>>>(a.get(), memory.history.get() + size_t(m) * channels * (taps - 1),
                                  floats("ssm_conv1d.weight"), floats("ssm_conv1d.bias"), b.get(), n);
    scan<<<inner / (4 * kChannels), 128>>>(a.get(), b.get(), memory.states.get() + size_t(m) * inner * state, floats("ssm_a"),
                             floats("ssm_d"), floats("ssm_dt.bias"), mixed.get(), n);
    norm<<<dim3(groups, whole_tiles(n)), 256>>>(mixed.get(), nullptr, floats("ssm_norm.weight"), nullptr, f16(x16),
                                                overflow(), inner / groups, n);
    dense("ssm_out.weight", sum.get(), inner, hidden, n);
  }
  void moe(int n)
  {
    if (!mv_strided(QTYPE_F32, at("ffn_gate_inp.weight"), experts, hidden, y.get(), hidden, n, scores.get(), experts, nullptr))
      throw std::runtime_error(prefix + "ffn_gate_inp: the router was not launched");
    select_routes<<<n, 32>>>(scores.get(), floats("exp_probs_b.bias"), index.get(), coef.get());
    if (!routed.run(at("ffn_up_exps.weight"), at("ffn_down_exps.weight"), index.get(), y.get(), a.get(), b.get(), n, overflow()))
      throw std::runtime_error(prefix + "ffn_exps: the experts were not launched");
    dense("ffn_up_shexp.weight", shared.get(), hidden, shared_width, n);
    relu2_x16<<<dim3((shared_width / 8 + 63) / 64, whole_tiles(n)), 64>>>(shared.get(), nullptr, f16(x16), overflow(), shared_width, n);
    dense("ffn_down_shexp.weight", sum.get(), shared_width, hidden, n);
    mix<<<dim3(hidden / 128, n), 128>>>(x.get(), sum.get(), b.get(), routed.where(), coef.get());
  }
  void attend(int i, int n)
  {
    float *k = memory.keys.get() + size_t(i) * memory.stride, *v = memory.values.get() + size_t(i) * memory.stride;
    dense("attn_q.weight", a.get(), hidden, inner, n);
    dense("attn_k.weight", rows.get(), hidden, kv, n);
    dense("attn_v.weight", v + size_t(pos) * kv, hidden, kv, n);
    store_keys<<<dim3(kv / 128, n), 128>>>(rows.get(), k, pos);
    if (n > 1)
      prompt_attention<<<dim3(heads_q, (n + kQueryRows - 1) / kQueryRows), 32 * kQueryRows / kQueries>>>(
          a.get(), k, v, b.get(), pos, n);
    else
    {
      one_shares<<<dim3(kv / head_dim, pos / kSpan + 1), 512>>>(a.get(), k, v, shares.get(), pos);
      one_join<<<heads_q, 32>>>(shares.get(), b.get(), pos);
    }
    if (!mm_x16(b.get(), inner, n, inner, x16.get(), overflow(), nullptr))
      throw std::runtime_error(prefix + "attn_output: its input was not converted");
    dense("attn_output.weight", sum.get(), inner, hidden, n);
  }
};
