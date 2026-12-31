#!/usr/bin/env python3
"""tools/serve/session_bench.py - a recorded agent session replayed through a pack's osmos-api, step by step.

    python3 tools/serve/session_bench.py --config ~/Models/osmos/<pack> [--fixture recorded.json] \\
        [--api bin/osmos-api] [--max-tokens 192] [--steps 0] [--fast] [--twice] [--plain] [--swapped] [--sampled] \\
        [--answers OUT.json] [--against BASE.json]

Each step replays the recorded prompt prefix and verifies answer parsing, prefix reuse, and full bit-exactness
(including reasoning_content, content, and tool calls) across --twice, --plain, --swapped, and --against.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_text  # noqa: E402
from drive import gpu_mib, install_signal_cleanup, load_pack_config, pct  # noqa: E402

SEED = 180  # --sampled: step i draws under seed SEED + i
OTHER = [{"role": "user", "content": "Count from one to forty in words."}]  # --swapped: the conversation in between
SLOT_MIN = 1024  # osmos-serve's --slot-min default: a shorter conversation is not kept, so not swapped here


class Api:
    """osmos-api on a pack's config (relative paths resolved, fresh temp slots, ephemeral --port 0 by default)."""

    def __init__(self, exe, config, port, plain, log_path, settings):
        self.dir = tempfile.mkdtemp(prefix="session-bench-")
        self.log = None
        self.p = None
        self.port = port
        try:
            cfg, _ = load_pack_config(config)
            cfg.update(settings)
            cfg["slots"] = dict(cfg.get("slots") or {}, dir=os.path.join(self.dir, "slots"))
            if plain:
                for k in ("drafter", "drafter_feature", "draft_widths", "draft_max", "draft_cum"):
                    cfg.pop(k, None)
            self.cfg = os.path.join(self.dir, "osmos.json")
            with open(self.cfg, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            self.log_path = log_path or os.path.join(self.dir, "api.log")
            self.log = open(self.log_path, "w", encoding="utf-8")
            cmd = [exe, "--config", self.cfg, "--port", str(port)]
            self.port_file = None
            if port == 0:
                self.port_file = os.path.join(self.dir, "port")
                cmd += ["--port-file", self.port_file]
            self.p = subprocess.Popen(cmd, stdout=self.log, stderr=self.log)
        except BaseException:
            self.stop()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    def wait_ready(self):
        for _ in range(3600):
            if self.p.poll() is not None:
                sys.exit(f"session_bench: osmos-api exited rc={self.p.returncode} (see {self.log_path})")
            if self.port == 0 and self.port_file and os.path.exists(self.port_file):
                with open(self.port_file, encoding="utf-8") as pf:
                    txt = pf.read().strip()
                if txt.isdigit() and int(txt) > 0:
                    self.port = int(txt)
            if self.port > 0:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=5) as resp:
                        m = json.loads(resp.read())
                    if any(x.get("osmos", {}).get("ready") for x in m.get("data", [])):
                        return
                except OSError:
                    pass
            time.sleep(0.5)
        sys.exit("session_bench: osmos-api not ready in 30 minutes")

    def drafts(self):
        """The server's drafted tokens so far: accepted, proposed."""
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/metrics", timeout=30) as r:
            m = dict(x.rsplit(" ", 1) for x in r.read().decode().splitlines() if x and x[0] != "#")
        return [int(sum(float(v) for k, v in m.items() if k.split("{")[0] == f"vllm:spec_decode_num_{w}_tokens_total"))
                for w in ("accepted", "draft")]

    def step(self, body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"content-type": "application/json"},
        )
        t0 = time.monotonic()
        first = None
        out = {"content": "", "reasoning": "", "calls": {}, "finish": None}
        usage = timings = None
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                ch = json.loads(line[6:])
                usage, timings = ch.get("usage") or usage, ch.get("timings") or timings
                for c in ch.get("choices", []):
                    d = c.get("delta", {})
                    if first is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                        first = time.monotonic() - t0
                    out["content"] += d.get("content") or ""
                    out["reasoning"] += d.get("reasoning_content") or ""
                    for tc in d.get("tool_calls") or []:
                        e = out["calls"].setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                        f = tc.get("function", {})
                        e["name"] += f.get("name") or ""
                        e["arguments"] += f.get("arguments") or ""
                    out["finish"] = c.get("finish_reason") or out["finish"]
        return out, first, time.monotonic() - t0, usage or {}, timings or {}

    def stop(self):
        if self.p is not None:
            if self.p.poll() is None:
                self.p.terminate()
                try:
                    self.p.wait(60)
                except subprocess.TimeoutExpired:
                    self.p.kill()
                    self.p.wait(10)
            self.p = None
        if self.log is not None:
            try:
                self.log.close()
            except OSError:
                pass
            self.log = None
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.dir = None


def parsed(out):
    for c in out["calls"].values():
        try:
            json.loads(c["arguments"] or "{}")
        except ValueError:
            return False
        if not c["name"]:
            return False
    return bool(out["calls"] or out["content"].strip() or out["finish"] == "length")


def last_call(messages):
    for m in reversed(messages):
        if m["role"] == "assistant" and m.get("tool_calls"):
            f = m["tool_calls"][-1]["function"]
            return f["name"], f["arguments"]
    return None


def answers_match(cur_json, old_json):
    """Compare 3-element [reasoning, content, calls] answers; gracefully compare [content, calls] against legacy 2-element baselines."""
    if cur_json == old_json:
        return True
    try:
        cur, old = json.loads(cur_json), json.loads(old_json)
        if isinstance(cur, list) and isinstance(old, list) and len(cur) == 3 and len(old) == 2:
            return cur[1:] == old
    except ValueError:
        pass
    return False


def replay(fx, api, max_tokens, steps, sampled, swapped=False):
    rows, held = [], 0
    for i, at in enumerate(steps):
        if swapped and held >= SLOT_MIN:
            api.step({"messages": OTHER, "max_tokens": 32, "temperature": 0, "stream": True})
        how = {"seed": SEED + i} if sampled else {"temperature": 0}
        body = {"messages": fx["messages"][:at], "tools": fx["tools"], "max_tokens": max_tokens, **how,
                "stream": True, "stream_options": {"include_usage": True}, **fx.get("request", {})}
        d0 = api.drafts()
        out, first, total, usage, t = api.step(body)
        before = last_call(fx["messages"][:at])
        repeat = any((c["name"], c["arguments"]) == before for c in out["calls"].values())
        prompt = usage.get("prompt_tokens", 0)
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        rows.append({
            "step": i, "prompt": prompt, "cached": cached, "new": prompt - cached, "held": held,
            "continued": i == 0 or cached + 1 >= held, "first": first, "total": total, "finish": out["finish"],
            "parsed": parsed(out), "calls": [c["name"] for c in out["calls"].values()],
            "decode_tps": t.get("predicted_per_second", 0), "drafts": [b - a for a, b in zip(d0, api.drafts())], "repeat": repeat,
            "answer": json.dumps([out["reasoning"], out["content"], sorted(out["calls"].items())]),
        })
        held = prompt
        r = rows[-1]
        print(f"  step {i:3d}: prompt {prompt:6d} (cached {cached:6d}, new {r['new']:5d})"
              f"{'' if r['continued'] else ' re-read'}  first {first or 0:6.2f} s  done {total:6.2f} s  "
              f"{out['finish'] or '-':10s} {','.join(r['calls']) or 'text'}"
              f"{'' if r['parsed'] else '  UNPARSED'}{'  REPEATS THE LAST CALL' if repeat else ''}", flush=True)
    return rows


def lost_steps(rows, own):
    """Steps that read their conversation again: back past the turn before the last, or in a recording of one's own,
    where a template may drop old thinking, with nothing reused at all."""
    return [r["step"] for i, r in enumerate(rows) if i
            and r["cached"] < (rows[i - 2]["prompt"] - 1 if i > 1 and not own else 1)]


def report(rows, wall, mem0, mem1):
    n = len(rows)
    print(f"  steps {n}; wall {wall:.1f} s; GPU memory {mem0} -> {mem1} MiB")
    print(f"  first token  p50 {pct([r['first'] for r in rows], 50):6.2f}  p95 {pct([r['first'] for r in rows], 95):6.2f} s")
    print(f"  step done    p50 {pct([r['total'] for r in rows], 50):6.2f}  p95 {pct([r['total'] for r in rows], 95):6.2f} s")
    print(f"  decode       median {statistics.median([r['decode_tps'] for r in rows] or [0]):6.1f} tok/s")
    rr = [r["step"] for r in rows if not r["continued"]]
    print(f"  prompt read  {sum(r['new'] for r in rows)} new tokens, {sum(r['cached'] for r in rows)} reused; "
          f"{n - len(rr)} of {n} steps continued in place" + (f" (read again from an earlier point: steps {rr})" if rr else ""))
    print(f"  answers      {sum(r['parsed'] for r in rows)} of {n} parsed; "
          f"{sum(1 for r in rows if r['calls'])} tool calls, {sum(1 for r in rows if not r['calls'])} text; "
          f"{sum(r['repeat'] for r in rows)} repeating the recording's last call")


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser(description="Replay a recorded agent session through osmos-api and verify bit-exactness.")
    ap.add_argument("--fixture", help="a recorded session (default: the shipped coding session)")
    ap.add_argument("--config", required=True, help="pack dir or osmos.json")
    ap.add_argument("--api", default="bin/osmos-api")
    ap.add_argument("--port", type=int, default=0, help="HTTP port (default 0: kernel-assigned ephemeral port)")
    ap.add_argument("--max-tokens", type=int, default=192, help="a step's answer at most")
    ap.add_argument("--steps", type=int, default=0, help="the first N steps (0: all; 8 with --fast)")
    ap.add_argument("--fast", action="store_true", help="fast regression preset (first 8 steps)")
    ap.add_argument("--twice", action="store_true", help="a second replay: every step's answer the same")
    ap.add_argument("--plain", action="store_true", help="a second replay drafter off: every step's answer the same")
    ap.add_argument("--swapped", action="store_true",
                    help="a second replay on one lane, another conversation between steps: the same answers and drafts")
    ap.add_argument("--sampled", action="store_true", help="the pack's own sampling under a fixed seed a step")
    ap.add_argument("--log", default=None, help="optional explicit osmos-api log path")
    ap.add_argument("--answers", help="each run's answers saved here (JSON: run -> step -> answer)")
    ap.add_argument("--against", help="a saved --answers: verify replay matches baseline")
    ap.add_argument("--pack", help="pack id: apply its settings from --packs over the config")
    ap.add_argument("--packs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "install", "packs.json"))
    a = ap.parse_args()

    if a.fixture:
        with open(a.fixture, encoding="utf-8") as f:
            fx = json.load(f)
    else:
        fx = json.loads(bench_text.read("session-code.json"))
    n_steps = a.steps if a.steps else (8 if a.fast else 0)
    prefix = bool(n_steps and n_steps < len(fx["steps"]))
    steps = fx["steps"][:n_steps] if n_steps else fx["steps"]
    settings = {}
    if a.pack:
        with open(a.packs, encoding="utf-8") as f:
            packs = json.load(f)["packs"]
        if a.pack not in packs:
            sys.exit(f"session_bench: no pack {a.pack!r} in {a.packs}")
        settings = packs[a.pack]["settings"]
    print(f"session_bench: {fx['source']} - {len(steps)} steps{' (fast)' if a.fast else ''}, {a.config}"
          + (f" with {a.pack}'s settings {settings}" if a.pack else "")
          + (f"; sampled (the pack's settings, seed {SEED} + step)" if a.sampled else "; greedy"))
    runs = ([("replay", False)] + ([("again", False)] if a.twice else []) + ([("plain", True)] if a.plain else [])
            + ([("swapped", False)] if a.swapped else []))
    base = None
    if a.against:
        with open(a.against, encoding="utf-8") as f:
            base = json.load(f)

    results, ok = {}, True
    for name, plain in runs:
        print(f"{name}:")
        run_log = f"{a.log}.{name}" if a.log and len(runs) > 1 else a.log
        with Api(a.api, a.config, a.port, plain, run_log,
                 dict(settings, parallel=1) if name == "swapped" else settings) as api:
            api.wait_ready()
            mem0, t0 = gpu_mib(), time.monotonic()
            rows = replay(fx, api, a.max_tokens, steps, a.sampled, name == "swapped")
            mem1 = gpu_mib()
        report(rows, time.monotonic() - t0, mem0, mem1)
        results[name] = rows
        ok &= all(r["parsed"] for r in rows)
        lost = lost_steps(rows, bool(a.fixture))
        if lost:
            print(f"  CONVERSATION READ AGAIN at steps {lost}: its prompt's point not kept or not taken")
            ok = False
    for name in ("again", "plain", "swapped"):
        if name in results:
            same = sum(x["answer"] == y["answer"] for x, y in zip(results["replay"], results[name]))
            print(f"  {name}: {same} of {len(steps)} steps the same answer as the replay's")
            ok &= same == len(steps)
            if name != "plain":
                diff = [f"{y['step']}: {'/'.join(map(str, x['drafts']))} -> {'/'.join(map(str, y['drafts']))}"
                        for x, y in zip(results["replay"], results[name]) if x["drafts"] != y["drafts"]]
                print(f"  {name}: {len(steps) - len(diff)} of {len(steps)} steps the same drafts, accepted of drafted"
                      + (f" (differ: {'; '.join(diff[:8])})" if diff else ""))
                ok &= not diff
    if base is not None:
        was = base.get("replay", [])
        diff = [r["step"] for r, w in zip(results["replay"], was) if not answers_match(r["answer"], w)]
        n = min(len(was), len(steps))
        len_ok = len(was) >= len(steps) if prefix else len(was) == len(steps)
        print(f"  against {a.against}: {n - len(diff)} of {n} steps the baseline's answer"
              + (f" (differ: steps {diff[:20]}{' ..' if len(diff) > 20 else ''})" if diff else "")
              + ("" if len(was) == len(steps)
                 else (f" (prefix of {len(was)}-step baseline)" if len_ok
                       else f" - the baseline {len(was)} steps, this {len(steps)}")))
        ok &= not diff and len_ok
    if a.answers:
        with open(a.answers, "w", encoding="utf-8") as f:
            json.dump({"fixture": fx["source"], "config": a.config, "pack": a.pack, "sampled": a.sampled,
                       "answer_version": 2,
                       **{k: [r["answer"] for r in v] for k, v in results.items()}}, f, indent=0)
        print(f"  answers saved: {a.answers}")
    print("every step answered, parsed and continued" + (" and as asked" if a.against or a.twice or a.plain or a.swapped else "")
          + ("" if ok else " - NOT ALL (see above)"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
