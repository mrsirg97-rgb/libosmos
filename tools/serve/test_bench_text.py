#!/usr/bin/env python3
"""bench_text.py: the shipped text is the text published numbers were measured on, in the model's own tokens"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_text  # noqa: E402
import session_bench  # noqa: E402

FAKE_API = """#!/usr/bin/env python3
import sys
if "--version" in sys.argv: print("osmos 9.9.9"); sys.exit()
if sys.argv[-1] == "/bad.gguf": sys.exit("no such model")
print(",".join(str(b + 1000) for b in sys.stdin.buffer.read()))
"""

# answers follow the prompt alone; BAD_LANES: they change at 2 streams; STOP: they end early
FAKE_SERVE = """#!/usr/bin/env python3
import os, sys
lanes = int(sys.argv[sys.argv.index("--parallel") + 1])
print("READY 4096 stop multi=%d" % lanes, flush=True)
for line in sys.stdin:
    f = line.split()
    if f[0] == "QUIT": break
    if f[0] != "GEN": continue
    n, rid, spec, ids = int(f[1]), f[2][4:], int(f[3][5:]), [int(x) for x in f[-1].split(",")]
    n = 3 if os.environ.get("STOP") else n
    seed = sum(ids) + (lanes == 2 and bool(os.environ.get("BAD_LANES")))
    for i in range(n): print("T", rid, (seed + i) % 50000, flush=True)
    print("DONE", rid, n, len(ids), 1.0, 1.0, "length", spec * 6, spec * 10, 0, flush=True)
"""
BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decode_bench.py")


class BenchText(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.api = os.path.join(self.dir, "osmos-api")
        self.serve = os.path.join(self.dir, "osmos-serve")
        for path, text in ((self.api, FAKE_API), (self.serve, FAKE_SERVE)):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)

    def bench(self, *args, **env):
        out = os.path.join(self.dir, "out.json")
        r = subprocess.run([sys.executable, BENCH, "--exe", self.serve, "--model", "/m.gguf", "--drafter", "inline",
                            "--streams", "1,2", "--decode", "8", "--json", out, *args],
                           capture_output=True, text=True, env=dict(os.environ, **env), timeout=60)
        with open(out, encoding="utf-8") as f:
            return r, json.load(f)

    def test_shipped_files_match_the_manifest(self):
        for name in ("code.txt", "prose.txt", "session-code.json"):
            self.assertTrue(bench_text.read(name))

    def test_a_changed_file_is_refused(self):
        there = os.path.join(self.dir, "w")
        shutil.copytree(bench_text.DIR, there)
        with open(os.path.join(there, "prose.txt"), "a", encoding="utf-8") as f:
            f.write("x")
        with self.assertRaises(SystemExit) as cm:
            bench_text.read("prose.txt", there)
        self.assertIn("prose.txt", str(cm.exception))

    def test_text_is_in_the_models_own_tokens(self):
        t = bench_text.load("prose", "/m.gguf", self.serve)
        self.assertEqual(t.ids, [b + 1000 for b in bench_text.read("prose.txt")])
        self.assertEqual(t.about["tokens"], len(t.ids))
        self.assertEqual(len(t.about["sha256"]), 64)

    def test_a_failed_tokenizer_stops_the_run(self):
        with self.assertRaises(SystemExit) as cm:
            bench_text.load("code", "/bad.gguf", self.serve)
        self.assertIn("no such model", str(cm.exception))

    def test_streams_read_different_text(self):
        ids = list(range(5000))
        got = bench_text.slices(ids, 8, 2048, 2048)
        self.assertEqual([len(p) for p in got], [2048] * 8)
        self.assertEqual(len({tuple(p) for p in got}), 8)
        self.assertEqual(got[0], ids[:2048])

    def test_equal_or_repeating_slices_are_refused(self):
        with self.assertRaises(SystemExit):
            bench_text.slices(list(range(4096)), 3, 2048, 2048)
        with self.assertRaises(SystemExit):
            bench_text.slices(list(range(1000)), 1, 2048, 2048)

    def test_provenance_names_no_local_path(self):
        cfg = {"pack": "p", "model": "/home/someone/M/m.gguf", "drafter": "inline", "kv_q8": True,
               "slots": {"dir": "/home/someone/slots"}, "recur": {"path": "/home/someone/r.gguf", "passes": 2}}
        got = bench_text.provenance(cfg, self.serve, [bench_text.load("code", "/m.gguf", self.serve)])
        self.assertNotIn("/home/", json.dumps(got))
        self.assertEqual(got["osmos"], "osmos 9.9.9")
        self.assertEqual(got["config"]["model"], "m.gguf")
        self.assertTrue(got["config"]["kv_q8"])
        self.assertIn("code", got["text"])

    def test_provenance_names_every_compiler_in_the_engine(self):
        with open(self.serve, "ab") as f:
            for v, h in ((b"24.0.0git", b"d6f6cb691863e925"), (b"23.0.0git", b"8f497e0992fb7513"), (b"24.0.0git", b"d6f6cb691863e925")):
                f.write(b"\0clang version " + v + b" (https://github.com/ROCm/llvm-project.git " + h + b")\0")
            f.write(b"\0Ubuntu clang version 20.1.2 (0ubuntu1)\0")
        self.assertEqual(bench_text.compilers(self.serve),
                         ["clang 20.1.2", "clang 23.0.0git 8f497e09", "clang 24.0.0git d6f6cb69"])
        got = bench_text.provenance({}, self.serve, [])
        self.assertEqual(got["compilers"], bench_text.compilers(self.serve))
        self.assertIsNone(got["hip_runtime"])

    def test_prose_supports_4096_token_prompts_across_8_streams(self):
        t = bench_text.load("prose", "/m.gguf", self.serve)
        self.assertGreaterEqual(len(t.ids), 4096)
        got = bench_text.slices(t.ids, 8, 4096, 2048)
        self.assertEqual([len(p) for p in got], [4096] * 8)
        self.assertEqual(len({tuple(p) for p in got}), 8)

    def test_session_bench_plain_strips_the_drafters_settings(self):
        cfg_path = os.path.join(self.dir, "osmos.json")
        fake_api = os.path.join(self.dir, "check-api")
        with open(fake_api, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env python3\nimport json, sys\ncfg = json.load(open(sys.argv[sys.argv.index('--config')+1]))\n"
                    "assert not [k for k in cfg if k.startswith('draft')], cfg\n")
        os.chmod(fake_api, 0o755)
        for limit in ({"draft_widths": True}, {"draft_max": 7, "draft_cum": 0.15}):
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump({"pack": "p", "model": "/m.gguf", "drafter": "/d.gguf", "max_context": 4096, **limit}, f)
            with session_bench.Api(fake_api, cfg_path, 0, True, None, {}) as api:
                self.assertEqual(api.p.wait(10), 0, limit)

    def test_decode_bench_fails_upfront_when_json_missing_api(self):
        os.unlink(self.api)
        with open(self.serve, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env python3\nimport sys\nsys.exit('SERVE_SHOULD_NOT_RUN')\n")
        os.chmod(self.serve, 0o755)
        with open(os.path.join(self.dir, "calib16k.txt"), "w", encoding="utf-8") as f:
            f.write(",".join(str(i) for i in range(4000)))
        out = os.path.join(self.dir, "out.json")
        r = subprocess.run([sys.executable, BENCH, "--exe", self.serve, "--model", "/m.gguf", "--prompts", self.dir,
                            "--streams", "1", "--decode", "4", "--json", out],
                           cwd=self.dir, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("osmos-api", r.stderr)
        self.assertNotIn("SERVE_SHOULD_NOT_RUN", r.stdout + r.stderr)
        self.assertFalse(os.path.exists(out))

    def test_session_steps_end_where_the_model_answers(self):
        fx = json.loads(bench_text.read("session-code.json"))
        for at in fx["steps"]:
            self.assertIn(fx["messages"][at - 1]["role"], ("user", "tool"))

    def test_session_fails_when_a_conversation_is_read_again(self):
        def lost(cached, own=False):
            prompts = [400, 3800, 3900, 4100]
            return session_bench.lost_steps([{"step": i, "prompt": p, "cached": c}
                                             for i, (p, c) in enumerate(zip(prompts, cached))], own)
        self.assertEqual(lost([0, 399, 3799, 3899]), [])
        self.assertEqual(lost([0, 400, 3800, 3900]), [])      # a point at the prompt's end, not a token back
        self.assertEqual(lost([0, 120, 399, 3799]), [])       # one turn back: a reply rendered another way
        self.assertEqual(lost([0, 0, 0, 0]), [1, 2, 3])       # 0.34.3 to 0.39.1 on a one-math pack
        self.assertEqual(lost([0, 399, 120, 399]), [2, 3])    # only a shared start, or two turns back
        self.assertEqual(lost([0, 399, 120, 399], own=True), [])
        self.assertEqual(lost([0, 399, 0, 399], own=True), [2])

    def test_decode_bench_reports_drafted_code_and_prose_apart(self):
        r, got = self.bench()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual([(x["mode"], x["text"], x["streams"]) for x in got["runs"]],
                         [("plain", "code", 1), ("plain", "code", 2), ("plain", "prose", 2),
                          ("drafted", "code", 1), ("drafted", "prose", 1),
                          ("drafted", "code", 2), ("drafted", "prose", 2)])
        self.assertEqual(sorted(got["hashes"]), ["code.0", "code.1", "prose.0", "prose.1"])
        self.assertEqual(sorted(got["measured"]["text"]), ["code", "prose"])

    def test_decode_bench_fails_when_an_answer_changes_with_the_streams(self):
        r, _ = self.bench(BAD_LANES="1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("DIFFERENT stream prose.0", r.stdout)

    def test_decode_bench_names_streams_that_stop_early(self):
        r, _ = self.bench(STOP="1")
        self.assertIn("stopped before 8 tokens: stream 0 (3), 1 (3)", r.stdout)

    def test_decode_bench_keeps_plain_hash_names_for_a_token_directory(self):
        with open(os.path.join(self.dir, "calib16k.txt"), "w", encoding="utf-8") as f:
            f.write(",".join(str(i) for i in range(4000)))
        r, got = self.bench("--prompts", self.dir)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(sorted(got["hashes"]), ["0", "1"])


if __name__ == "__main__":
    unittest.main()
