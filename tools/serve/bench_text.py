"""bench_text.py - the text the benchmarks read: shipped code and prose, tokenized by the pack's own model."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import read_ids  # noqa: E402

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workload")
KINDS = ("code", "prose")


class Text:
    def __init__(self, kind, ids, about):
        self.kind, self.ids, self.about = kind, ids, about


def read(name, where=DIR):
    """A shipped file's bytes; refused unless it is the one the manifest names."""
    with open(os.path.join(where, "manifest.json"), encoding="utf-8") as f:
        want = json.load(f)["sha256"][name]
    with open(os.path.join(where, name), "rb") as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != want:
        sys.exit(f"bench_text: {name} is not the shipped file (sha256 differs from manifest.json)")
    return data


def api_beside(serve_exe):
    for p in (os.path.join(os.path.dirname(serve_exe), "osmos-api"), os.path.join("bin", "osmos-api")):
        if os.access(p, os.X_OK):
            return p
    sys.exit(f"bench_text: no osmos-api beside {serve_exe} or in bin/ (make api)")


def load(kind, model, serve_exe):
    data = read(f"{kind}.txt")
    r = subprocess.run([api_beside(serve_exe), "--tokenize", "--model", model], input=data, capture_output=True)
    if r.returncode or not r.stdout.strip():
        sys.exit(f"bench_text: --tokenize failed for {model}: {r.stderr.decode(errors='replace').strip()}")
    ids = [int(x) for x in r.stdout.decode().replace("\n", ",").split(",") if x.strip()]
    return Text(kind, ids, {"sha256": hashlib.sha256(data).hexdigest(), "tokens": len(ids)})


def load_dir(path, names):
    """--prompts: files of token ids, which must be the model's own (nothing here can tell)."""
    ids = [t for n in names for t in read_ids(os.path.join(path, n))]
    if not ids:
        sys.exit(f"bench_text: no tokens in {path}")
    return Text("custom", ids, {"sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
                                "tokens": len(ids)})


def slices(ids, n, length, stride):
    """n prompts of length tokens, each from its own offset; the text wraps."""
    if not 0 < length <= len(ids):
        sys.exit(f"bench_text: a {length}-token prompt from {len(ids)} tokens of text")
    offs = [(i * stride) % len(ids) for i in range(n)]
    if len(set(offs)) != n:
        sys.exit(f"bench_text: {n} streams at stride {stride} would share a prompt ({len(ids)} tokens of text)")
    return [[ids[(o + k) % len(ids)] for k in range(length)] for o in offs]


def _named(v):
    if isinstance(v, dict):
        return {k: _named(x) for k, x in v.items()}
    return os.path.basename(v) if isinstance(v, str) and os.path.isabs(v) else v


def compilers(exe):
    """Every device compiler in the engine: a partly rebuilt one holds more than one, and they differ in speed."""
    with open(exe, "rb") as f:
        data = f.read()
    found = set()
    for v, paren in re.findall(rb"clang version ([0-9][^ \0]*) \(([^)\0]*)\)", data):
        m = re.search(rb"\b([0-9a-f]{8})[0-9a-f]*\b", paren)
        found.add(f"clang {v.decode()} {m.group(1).decode()}" if m else f"clang {v.decode()}")
    return sorted(found)


def hip_runtime(exe):
    ldd = shutil.which("ldd")
    out = subprocess.run([ldd, exe], capture_output=True, text=True).stdout if ldd else ""
    m = re.search(r"(?:libamdhip64|libcudart)\S* => (\S+)", out)
    return os.path.basename(os.path.realpath(m.group(1))) if m else None


def provenance(cfg, serve_exe, texts):
    """What a result was measured on; file names only, no local paths."""
    r = subprocess.run([api_beside(serve_exe), "--version"], capture_output=True, text=True)
    return {"osmos": r.stdout.strip(), "compilers": compilers(serve_exe), "hip_runtime": hip_runtime(serve_exe),
            "config": _named(cfg), "text": {t.kind: t.about for t in texts}}
