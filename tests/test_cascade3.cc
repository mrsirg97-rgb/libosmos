// Host unit & adversarial tests for Cascade 3's GGUF validator (validate.cc) and serve protocol/CLI/queue (proto.h).
#include "proto.h"
extern "C"
{
#include "osmos/model/qtype.h"
}
#include <cassert>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{

// Helper to build a complete synthetic Cascade 3 Gguf in memory for validate() testing.
struct SynthGguf
{
  std::deque<std::string> strings;
  std::vector<int32_t> kv_heads;
  std::vector<GgufKv> kvs;
  std::vector<GgufTensor> tensors;
  Gguf g{};

  char *intern(const std::string &s)
  {
    strings.push_back(s);
    return strings.back().data();
  }

  void add_i32(const std::string &k, int32_t v)
  {
    GgufKv kv{};
    kv.key = intern(k);
    kv.type = GGUF_INT32;
    kv.v.i = v;
    kvs.push_back(kv);
  }

  void add_f32(const std::string &k, float v)
  {
    GgufKv kv{};
    kv.key = intern(k);
    kv.type = GGUF_FLOAT32;
    kv.v.f = v;
    kvs.push_back(kv);
  }

  void add_bool(const std::string &k, bool v)
  {
    GgufKv kv{};
    kv.key = intern(k);
    kv.type = GGUF_BOOL;
    kv.v.u = v ? 1 : 0;
    kvs.push_back(kv);
  }

  void add_str(const std::string &k, const std::string &v)
  {
    GgufKv kv{};
    kv.key = intern(k);
    kv.type = GGUF_STRING;
    kv.v.s = intern(v);
    kvs.push_back(kv);
  }

  void add_tensor(const std::string &name, uint32_t type, uint64_t x, uint64_t y = 0, uint64_t z = 0)
  {
    GgufTensor t{};
    t.name = intern(name);
    t.type = type;
    t.n_dims = z ? 3u : (y ? 2u : 1u);
    t.dims[0] = x;
    t.dims[1] = y;
    t.dims[2] = z;
    tensors.push_back(t);
  }

  void build_valid()
  {
    add_str("general.architecture", "nemotron_h_moe");
    add_i32("nemotron_h_moe.block_count", int32_t(sizeof(schedule) - 1));
    add_i32("nemotron_h_moe.embedding_length", hidden);
    add_i32("nemotron_h_moe.attention.head_count", inner / head_dim);
    add_i32("nemotron_h_moe.attention.key_length", head_dim);
    add_i32("nemotron_h_moe.attention.value_length", head_dim);
    for (size_t i = 0; schedule[i]; ++i)
      kv_heads.push_back(schedule[i] == '*' ? kv / head_dim : 0);
    {
      GgufKv layout{};
      layout.key = intern("nemotron_h_moe.attention.head_count_kv");
      layout.type = GGUF_ARRAY;
      layout.item = GGUF_INT32;
      layout.n = kv_heads.size();
      layout.v.items = kv_heads.data();
      kvs.push_back(layout);
    }
    add_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    add_str("tokenizer.ggml.pre", "tekken");
    add_i32("tokenizer.ggml.eos_token_id", eos);
    add_i32("nemotron_h_moe.vocab_size", vocab);
    add_i32("nemotron_h_moe.ssm.inner_size", inner);
    add_i32("nemotron_h_moe.ssm.conv_kernel", taps);
    add_i32("nemotron_h_moe.expert_count", experts);
    add_i32("nemotron_h_moe.expert_shared_count", 1);
    add_i32("nemotron_h_moe.expert_feed_forward_length", width);
    add_i32("nemotron_h_moe.expert_shared_feed_forward_length", shared_width);
    add_i32("nemotron_h_moe.ssm.group_count", groups);
    add_i32("nemotron_h_moe.ssm.state_size", state);
    add_i32("nemotron_h_moe.ssm.time_step_rank", heads);
    add_i32("nemotron_h_moe.expert_used_count", active);
    add_i32("nemotron_h_moe.expert_group_count", 1);
    add_f32("nemotron_h_moe.expert_weights_scale", 2.5f);
    add_bool("nemotron_h_moe.expert_weights_norm", true);

    add_tensor("token_embd.weight", QTYPE_Q8_0, hidden, vocab);
    add_tensor("output.weight", QTYPE_Q8_0, hidden, vocab);
    add_tensor("output_norm.weight", QTYPE_F32, hidden);
    for (int i = 0; schedule[i]; ++i)
    {
      const std::string p = "blk." + std::to_string(i) + ".";
      add_tensor(p + "attn_norm.weight", QTYPE_F32, hidden);
      switch (schedule[i])
      {
      case 'M':
        add_tensor(p + "ssm_in.weight", QTYPE_Q8_0, hidden, projection);
        add_tensor(p + "ssm_out.weight", QTYPE_Q8_0, inner, hidden);
        add_tensor(p + "ssm_conv1d.weight", QTYPE_F32, taps, channels);
        add_tensor(p + "ssm_conv1d.bias", QTYPE_F32, channels);
        add_tensor(p + "ssm_a", QTYPE_F32, 1, heads);
        add_tensor(p + "ssm_d", QTYPE_F32, 1, heads);
        add_tensor(p + "ssm_dt.bias", QTYPE_F32, heads);
        add_tensor(p + "ssm_norm.weight", QTYPE_F32, inner / groups, groups);
        break;
      case 'E':
        add_tensor(p + "ffn_gate_inp.weight", QTYPE_F32, hidden, experts);
        add_tensor(p + "exp_probs_b.bias", QTYPE_F32, experts);
        add_tensor(p + "ffn_up_exps.weight", QTYPE_Q4_0, hidden, width, experts);
        add_tensor(p + "ffn_down_exps.weight", QTYPE_Q4_0, width, hidden, experts);
        add_tensor(p + "ffn_up_shexp.weight", QTYPE_Q8_0, hidden, shared_width);
        add_tensor(p + "ffn_down_shexp.weight", QTYPE_Q8_0, shared_width, hidden);
        break;
      case '*':
        add_tensor(p + "attn_q.weight", QTYPE_Q8_0, hidden, inner);
        add_tensor(p + "attn_k.weight", QTYPE_Q8_0, hidden, kv);
        add_tensor(p + "attn_v.weight", QTYPE_Q8_0, hidden, kv);
        add_tensor(p + "attn_output.weight", QTYPE_Q8_0, inner, hidden);
        break;
      }
    }
    sync();
  }

  void sync()
  {
    g.n_files = 1;
    g.kv = kvs.data();
    g.n_kv = kvs.size();
    g.tensors = tensors.data();
    g.n_tensors = tensors.size();
  }
};

bool validate_refuses(const Gguf *g)
{
  try
  {
    validate(g);
    return false;
  }
  catch (const std::runtime_error &)
  {
    return true;
  }
}

void test_validate()
{
  SynthGguf s;
  s.build_valid();
  assert(!validate_refuses(&s.g));

  // Multi-file shard refused
  s.g.n_files = 2;
  assert(validate_refuses(&s.g));
  s.g.n_files = 1;

  // Scalar KV disguised as 1-element GGUF_ARRAY must be refused
  int32_t arr_val = int32_t(sizeof(schedule) - 1);
  for (auto &k : s.kvs)
  {
    if (std::string(k.key) == "nemotron_h_moe.block_count")
    {
      const GgufKv saved = k;
      k.type = GGUF_ARRAY;
      k.item = GGUF_INT32;
      k.n = 1;
      k.v.items = &arr_val;
      assert(validate_refuses(&s.g));
      k = saved;
    }
    else if (std::string(k.key) == "tokenizer.ggml.eos_token_id")
    {
      int32_t eos_arr = eos;
      const GgufKv saved = k;
      k.type = GGUF_ARRAY;
      k.item = GGUF_INT32;
      k.n = 1;
      k.v.items = &eos_arr;
      assert(validate_refuses(&s.g));
      k = saved;
    }
  }

  // Wrong quant type refused
  s.tensors[0].type = QTYPE_Q4_0;
  assert(validate_refuses(&s.g));
  s.tensors[0].type = QTYPE_Q8_0;

  // Wrong dimension refused
  s.tensors[10].dims[0] += 1;
  assert(validate_refuses(&s.g));
  s.tensors[10].dims[0] -= 1;

  // The published file names a RoPE size its forward never reads: taken
  s.add_i32("nemotron_h_moe.rope.dimension_count", 84);
  s.sync();
  assert(!validate_refuses(&s.g));
  s.kvs.pop_back();

  // A sliding window refused; 0 allowed
  s.add_i32("nemotron_h_moe.attention.sliding_window", 0);
  s.sync();
  assert(!validate_refuses(&s.g));
  s.kvs.back().v.i = 64;
  assert(validate_refuses(&s.g));
  s.kvs.pop_back();
  s.sync();

  // Extra unexpected tensor refused
  s.add_tensor("extra.weight", QTYPE_F32, hidden);
  s.sync();
  assert(validate_refuses(&s.g));
  s.tensors.pop_back();
  s.sync();
  assert(!validate_refuses(&s.g));

  printf("  validate() synthetic GGUF + array-scalar + quant/shape/extra checks ok\n");
}

bool opts_refuses(std::initializer_list<const char *> args)
{
  std::vector<const char *> v(args);
  try
  {
    (void)parse_server_opts(int(v.size()), v.data());
    return false;
  }
  catch (const std::runtime_error &)
  {
    return true;
  }
}

void test_server_opts()
{
  // Standard flag order
  {
    const char *argv[] = {"osmos-serve-cascade3", "--model", "m.gguf", "--max-context", "16384",
                          "--parallel", "1", "--eos", "11", "--budget", "auto", "--no-guess"};
    const ServerOpts o = parse_server_opts(int(sizeof argv / sizeof *argv), argv);
    assert(o.model == "m.gguf" && o.cap == 16384 && o.chunk == max_chunk && o.cache_on);
  }
  // --model in arbitrary position, --no-cache-prompt, and --max-tokens within max_chunk
  {
    const char *argv[] = {"osmos-serve-cascade3", "--max-context", "8192", "--no-cache-prompt",
                          "--max-tokens", "256", "--model", "alt.gguf"};
    const ServerOpts o = parse_server_opts(int(sizeof argv / sizeof *argv), argv);
    assert(o.model == "alt.gguf" && o.cap == 8192 && o.chunk == 256 && !o.cache_on);
  }
  {
    const char *argv[] = {"osmos-serve-cascade3", "--model", "m.gguf", "--max-context", "8192", "--max-tokens", "2048"};
    assert(parse_server_opts(int(sizeof argv / sizeof *argv), argv).chunk == 2048 && max_chunk == 2048);
  }
  // Fail-closed refusals
  assert(opts_refuses({"e", "--max-context", "8192"}));                                        // missing --model
  assert(opts_refuses({"e", "--model", "m.gguf"}));                                            // missing --max-context
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "0"}));                      // 0 ctx
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "1"}));                      // < 2 ctx
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "-1"}));                     // neg ctx
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "1048577"}));                // over limit
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "8192x"}));                  // trailing junk
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "8192", "--max-tokens", "2049"})); // > max_chunk
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "8192", "--max-tokens", "0"}));
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "8192", "--parallel", "2"}));
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "8192", "--eos", "12"}));
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "8192", "--budget", "80"}));
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "8192", "--answer-after", "</think>"}));
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context", "8192", "--unknown"}));
  assert(opts_refuses({"e", "--model", "m.gguf", "--max-context"})); // missing value
  printf("  parse_server_opts() valid + fail-closed checks ok\n");
}

void test_parse_gen()
{
  Request r;
  // GEN 0 fills remaining context (cap - n)
  std::string why = parse_gen("GEN 0 rid=1 10,20,30", r, 16);
  assert(why.empty() && r.has_rid && r.rid == 1 && r.gen == 13 && !r.no_cache && r.prompt.size() == 3);

  // GEN 0 when prompt already fills cap is refused
  why = parse_gen("GEN 0 rid=2 10,20,30", r, 3);
  assert(why.find("fit") != std::string::npos && r.has_rid && r.rid == 2);

  // Explicit cache=0 + sampling params
  why = parse_gen("GEN 13 rid=3 cache=0 temp=0.7 top_p=0.9 top_k=40 min_p=0.05 seed=99 1,2,3", r, 16);
  assert(why.empty() && r.has_rid && r.rid == 3 && r.gen == 13 && r.no_cache && r.sampling.seed == 99);

  // Over context
  why = parse_gen("GEN 14 rid=4 1,2,3", r, 16);
  assert(why.find("fit") != std::string::npos && r.has_rid && r.rid == 4);

  // grammar=1 refused with rid preserved
  why = parse_gen("GEN 4 rid=5 grammar=1 1,2,3", r, 16);
  assert(!why.empty() && r.has_rid && r.rid == 5);

  // think_budget refused with rid preserved
  why = parse_gen("GEN 4 rid=6 think_budget=32 think_close=11 1,2,3", r, 16);
  assert(!why.empty() && r.has_rid && r.rid == 6);

  // spec=1 refused with rid preserved
  why = parse_gen("GEN 4 rid=7 spec=1 1,2,3", r, 16);
  assert(!why.empty() && r.has_rid && r.rid == 7);

  // img= refused with rid preserved
  why = parse_gen("GEN 4 rid=8 img=0:00000000000000aa 1,2,3", r, 16);
  assert(!why.empty() && r.has_rid && r.rid == 8);

  // Bad sampling value refused with rid preserved (and "temp" in reason)
  why = parse_gen("GEN 4 rid=9 temp=-1 1,2,3", r, 16);
  assert(why.find("temp") != std::string::npos && r.has_rid && r.rid == 9);

  // Out-of-vocab token refused with rid preserved
  why = parse_gen("GEN 4 rid=10 1,131072", r, 16);
  assert(why.find("vocabulary") != std::string::npos && r.has_rid && r.rid == 10);

  // GRAMMAR and IMG commands preserve rid instead of emitting ERR 0
  why = parse_gen("GRAMMAR rid=11 e30=", r, 16);
  assert(!why.empty() && r.has_rid && r.rid == 11);
  assert(format_err(r.has_rid, r.rid, why).rfind("ERR 11 ", 0) == 0);

  why = parse_gen("IMG rid=12 0123456789abcdef /tmp/img", r, 16);
  assert(!why.empty() && r.has_rid && r.rid == 12);
  assert(format_err(r.has_rid, r.rid, why).rfind("ERR 12 ", 0) == 0);

  // Unframed commands / missing rid do not fabricate rid=0
  why = parse_gen("GEN 4 1,2,3", r, 16);
  assert(!why.empty() && !r.has_rid);
  assert(format_err(r.has_rid, r.rid, why).rfind("ERR ", 0) == 0 &&
         format_err(r.has_rid, r.rid, why).rfind("ERR 0 ", 0) != 0);

  why = parse_gen("BOGUS command", r, 16);
  assert(!why.empty() && !r.has_rid);
  assert(format_err(r.has_rid, r.rid, why).rfind("ERR 0 ", 0) != 0);

  // Sanitization prevents newline injection in ERR lines
  const std::string fe = format_err(true, 13, "bad\nDONE 13 0 0 0 0 stop\r");
  assert(fe.find('\n') == fe.size() - 1 && fe.find('\r') == std::string::npos);

  printf("  parse_gen() + GEN 0 + cache=0 + GRAMMAR/IMG rid preservation ok\n");
}

void write_all(int fd, const void *buf, size_t n)
{
  const char *p = static_cast<const char *>(buf);
  while (n > 0)
  {
    const ssize_t k = write(fd, p, n);
    assert(k > 0);
    p += k;
    n -= size_t(k);
  }
}

void test_queue_and_reader()
{
  int p[2];
  assert(pipe(p) == 0);
  std::vector<std::string> emitted;
  CommandQueue q(
      p[0], [&](const std::string &s) { emitted.push_back(s); }, /*max_queue=*/2, /*max_line_bytes=*/64);

  // 1. Concurrent GENs + CRLF during active rid=1 do not crash; overflow emits ERR <rid> wait queue full
  const char *burst = "GEN 4 rid=2 1,2\nGEN 4 rid=3 3,4\r\nGEN 4 rid=4 5,6\n";
  write_all(p[1], burst, strlen(burst));
  assert(q.poll_active(1) == Heard::nothing);
  assert(q.queued() == 2);
  assert(emitted.size() == 1 && emitted[0] == "ERR 4 wait queue full\n");
  emitted.clear();

  // 2. STOP for a queued rid cancels it immediately and frees queue slot
  const char *stop_q = "STOP 2\n";
  write_all(p[1], stop_q, strlen(stop_q));
  assert(q.poll_active(1) == Heard::nothing);
  assert(q.queued() == 1);
  assert(emitted.size() == 1 && emitted[0] == "DONE 2 0 0 0.000000 0.000000 cancel 0 0 0 0 0\n");
  emitted.clear();

  // 3. Partial line does not stall poll_active(); completes once newline arrives
  const char *part1 = "GEN 4 rid=5 ";
  write_all(p[1], part1, strlen(part1));
  assert(q.poll_active(1) == Heard::nothing);
  assert(q.queued() == 1);
  const char *part2 = "7,8\n";
  write_all(p[1], part2, strlen(part2));
  assert(q.poll_active(1) == Heard::nothing);
  assert(q.queued() == 2);

  // 4. STOP for active rid returns Heard::stop immediately; buffered STOP for queued rid drains before next_command dispatches it
  const char *stop_both = "STOP 1\nSTOP 3\n";
  write_all(p[1], stop_both, strlen(stop_both));
  assert(q.poll_active(1) == Heard::stop);

  std::string cmd;
  assert(q.next_command(cmd) && cmd == "GEN 4 rid=5 7,8");
  assert(emitted.size() == 1 && emitted[0] == "DONE 3 0 0 0.000000 0.000000 cancel 0 0 0 0 0\n");
  emitted.clear();
  assert(q.queued() == 0);

  // 4b. Buffered QUIT drains before dispatching a queued command
  const char *q_then_quit = "GEN 4 rid=6 1,2\nSTOP 1\nQUIT\n";
  write_all(p[1], q_then_quit, strlen(q_then_quit));
  assert(q.poll_active(1) == Heard::stop);
  assert(q.queued() == 1);
  assert(!q.next_command(cmd));

  close(p[0]);
  close(p[1]);
  assert(pipe(p) == 0);
  CommandQueue q1(
      p[0], [&](const std::string &s) { emitted.push_back(s); }, /*max_queue=*/2, /*max_line_bytes=*/64);

  // 5. Bare STOP during active request cancels it
  const char *bare_stop = "STOP\n";
  write_all(p[1], bare_stop, strlen(bare_stop));
  assert(q1.poll_active(99) == Heard::stop);

  // 6. Embedded NUL rejected with rid preserved, followed by valid line
  const std::string nul_line = std::string("GEN 4 rid=30 1,") + '\0' + ",2\nGEN 4 rid=31 9,10\n";
  write_all(p[1], nul_line.data(), nul_line.size());
  assert(q1.next_command(cmd) && cmd == "GEN 4 rid=31 9,10");
  assert(emitted.size() == 1 && emitted[0] == "ERR 30 line contains NUL byte\n");
  emitted.clear();

  // 7. Oversized line (> 64 bytes) split across writes rejected with rid preserved, followed by valid line
  const std::string big1 = "GEN 4 rid=40 " + std::string(100, '1');
  const std::string big2 = std::string(100, '2') + "\nGEN 4 rid=41 11,12\n";
  write_all(p[1], big1.data(), big1.size());
  assert(q1.poll_active(1) == Heard::nothing); // still discarding, non-blocking
  write_all(p[1], big2.data(), big2.size());
  assert(q1.next_command(cmd) && cmd == "GEN 4 rid=41 11,12");
  assert(emitted.size() == 1 && emitted[0] == "ERR 40 line too long\n");
  emitted.clear();

  // 8. QUIT during active request returns Heard::quit and stops next_command
  const char *quit_cmd = "QUIT\n";
  write_all(p[1], quit_cmd, strlen(quit_cmd));
  assert(q1.poll_active(1) == Heard::quit);
  assert(!q1.next_command(cmd));

  close(p[0]);
  close(p[1]);

  // 9. EOF on pipe during poll_active returns Heard::quit cleanly
  assert(pipe(p) == 0);
  CommandQueue q2(p[0], [&](const std::string &s) { emitted.push_back(s); });
  close(p[1]);
  assert(q2.poll_active(1) == Heard::quit);
  assert(!q2.next_command(cmd));
  close(p[0]);

  printf("  LineReader + CommandQueue concurrent GEN/STOP/overflow/partial/NUL/oversize/EOF ok\n");
}

} // namespace

int main()
{
  printf("[test_cascade3] start\n");
  test_validate();
  test_server_opts();
  test_parse_gen();
  test_queue_and_reader();
  printf("[test_cascade3] ok\n");
  return 0;
}
