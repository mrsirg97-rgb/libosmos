#!/usr/bin/env python3
"""tools/serve/workload/build.py - builds code.txt and session-code.json from this repo at a pinned tag, and their
manifest.json.

    python3 tools/serve/workload/build.py [--check]

prose.txt is original text written for these benchmarks. --check: the files on disk are what this script builds.
A changed workload changes every published number: bump REV only with a remeasured README.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

REV = "v0.39.1"
PLAN, DRIVE = "tools/serve/round_plan.c", "tools/serve/drive.py"
# in this order no stream of 8 x 2048 tokens starts at a file's end, where Qwen stops at once
CODE = ("tools/serve/prefill.c", "tools/install/fetch.py", "src/run/fit.c", PLAN, DRIVE)
HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = ("You are a coding agent working in a C11 and Python repository. Use the tools to read files and make changes. "
          "Keep changes small, and explain each one briefly.")


def source(path):
    return subprocess.run(["git", "-C", HERE, "show", f"{REV}:{path}"], capture_output=True, check=True, text=True).stdout


def tool(name, about, **params):
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
        "required": list(params)}}}


TOOLS = [tool("read_file", "Read a file of the repository.", path="Path from the repository root"),
         tool("edit_file", "Replace one exact piece of text in a file.", path="Path from the repository root",
              old="The text to replace; it occurs once", new="The text to put in its place"),
         tool("run", "Run a shell command in the repository.", command="The command")]


def session():
    msgs, steps = [{"role": "system", "content": SYSTEM}], []

    def user(text):
        msgs.append({"role": "user", "content": text})
        steps.append(len(msgs))

    def call(say, name, result, **args):
        cid = f"call_{len(msgs)}"
        msgs.append({"role": "assistant", "content": say, "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
        steps.append(len(msgs))

    def answer(text):
        msgs.append({"role": "assistant", "content": text})

    user("Read tools/serve/round_plan.c and explain how a round decides how many tokens each stream drafts.")
    call("I'll read the file first.", "read_file", source(PLAN), path=PLAN)
    answer("Each round starts from the drafter's own proposal, then trims it: a stream near its token limit drafts less, "
           "and the rows of all streams together must fit the step. The plan depends only on counts, never on timing.")
    user("Now write a Python function `trim(drafts, limit)` that does the same trimming: drop drafts from the longest "
         "stream first until the total fits the limit. Include doctests.")
    answer("```python\ndef trim(drafts, limit):\n    \"\"\"Drop drafts from the longest stream until the total fits.\n\n"
           "    >>> trim([3, 1, 2], 4)\n    [1, 1, 2]\n    >>> trim([2, 2], 9)\n    [2, 2]\n    \"\"\"\n"
           "    out = list(drafts)\n    while sum(out) > limit:\n        out[out.index(max(out))] -= 1\n    return out\n```")
    user("Look at the helpers in tools/serve/drive.py. I want a `resolve_exe` function there that finds osmos-api next to "
         "osmos-serve. Where should it go?")
    call("", "read_file", source(DRIVE), path=DRIVE)
    answer("Beside `resolve_config_path`: both turn a user's path into the one to use, and neither starts a process.")
    user("Add it, and raise a clear error when neither place has the binary.")
    call("I'll add it after `resolve_config_path`.", "edit_file", "edited tools/serve/drive.py", path=DRIVE,
         old="def _abs_from(base, val):",
         new="def resolve_exe(serve_exe, name=\"osmos-api\"):\n"
             "    beside = os.path.join(os.path.dirname(serve_exe), name)\n"
             "    for p in (beside, os.path.join(\"bin\", name)):\n        if os.access(p, os.X_OK):\n            return p\n"
             "    raise FileNotFoundError(f\"no {name} beside {serve_exe} or in bin/: run make api\")\n\n\n"
             "def _abs_from(base, val):")
    call("", "run", "........\n----------------------------------------------------------------------\nRan 8 tests in 0.412s"
         "\n\nOK", command="python3 tools/serve/test_drive.py")
    answer("Added, and the existing tests pass.")
    user("Write unit tests for resolve_exe: beside the server, the fallback, and the error. Use temporary directories.")
    return {"source": f"osmos workload session-code ({REV})", "tools": TOOLS, "messages": msgs, "steps": steps}


def build():
    with open(os.path.join(HERE, "prose.txt"), "rb") as f:
        files = {"prose.txt": f.read()}
    files["code.txt"] = "\n".join(source(p) for p in CODE).encode()
    files["session-code.json"] = (json.dumps(session(), indent=1) + "\n").encode()
    sums = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}
    files["manifest.json"] = (json.dumps({"rev": REV, "sha256": sums}, indent=1) + "\n").encode()
    return files


def main():
    ap = argparse.ArgumentParser(description="Build the shipped benchmark workload.")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bad = []
    for name, data in build().items():
        path = os.path.join(HERE, name)
        if a.check:
            with open(path, "rb") as f:
                bad += [name] if f.read() != data else []
        else:
            with open(path, "wb") as f:
                f.write(data)
    print(f"workload: differs from {REV}'s build: {', '.join(bad)}" if bad else "workload: ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
