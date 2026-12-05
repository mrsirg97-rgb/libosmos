"""a manifest file fetched at its pinned commit (the `hf` CLI: huggingface_hub's) into <models>/.hf/<repo>/ - or a
release asset (osmos's own GitHub release) into <models>/.releases/<tag>/ - then checked: its bytes and SHA-256 the
manifest's before anything uses it. a file there already and right is not fetched again; a wrong one is refused, never
used. a file past HF_CLI_MAX (the hub's 50 GB a file without Xet, which the CLI then refuses - and Xet's own
download holds what it fetched in memory: a 105 GB shard, a 128 GB box) is fetched over HTTPS at the same pinned
revision, resumed from a stopped run's own .part-<pid> where a run stopped (0.11.0: Hy4-flash's Q4_K_M shards, 105
and 63 GB; each process its own .part, so two installers fetching one file - both gsq-rco packs share the Engram -
never write the same bytes)."""
import os
import shutil
import subprocess
import urllib.request

import userfiles


class FetchError(Exception):
    pass


RELEASES = "https://github.com/mrsirg97-rgb/libosmos/releases/download"  # osmos's own: the NPU's kernels (0.7.0)
HUB = "https://huggingface.co"
HF_CLI_MAX = 50 * 10 ** 9  # (a file's bytes past which the CLI is not asked)
PIECE = 1 << 24


def cache(models, entry):
    if "release" in entry:
        return os.path.join(models, ".releases", entry["release"])
    return os.path.join(models, ".hf", entry["repo"].replace("/", "--"))


def _part(p):
    return p + ".part-" + str(os.getpid())  # this process's own partial, beside p: never another installer's


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # (another user's: alive, so its part is not ours to take)
    except (OSError, OverflowError):
        return False
    return True


def _stopped(p):
    """a stopped run's partials beside p a later run may resume from: the shared .part an older run left, or a dead
    process's own .part-<pid> - never a live process's (it is writing there now)"""
    d, base = os.path.split(p)
    out = []
    if os.path.isdir(d):
        for name in os.listdir(d):
            if not name.startswith(base + ".part"):
                continue
            pid = name[len(base + ".part"):]
            if pid == "" or (pid.startswith("-") and pid[1:].isdigit() and not _alive(int(pid[1:]))):
                out.append(os.path.join(d, name))
    return out


def on_disk(models, entry):
    """the bytes of entry a run already holds in the cache: its whole file (by size - the fetch checks its SHA), else
    a stopped download's .part-<pid> - the disk check's (0.11.2: a re-run asked for the whole pack again)"""
    p = os.path.join(cache(models, entry), entry["path"])
    if os.path.exists(p) and os.path.getsize(p) == entry["bytes"]:
        return entry["bytes"]
    sizes = []
    for x in [x for x in _stopped(p) if x != p + ".part"] + [_part(p)]:
        try:
            n = os.path.getsize(x)
        except OSError:
            continue  # (another run took it first)
        if n <= entry["bytes"]:
            sizes.append(n)
    return max(sizes, default=0)


def _asset(entry, d, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    url = f"{RELEASES}/{entry['release']}/{entry['path']}"
    print(f"  fetching {url} ({entry['bytes'] / 1e6:.1f} MB)", flush=True)
    part = _part(p)
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
    except OSError as x:
        raise FetchError(f"{entry['path']}: the download failed ({x})")
    os.replace(part, p)


def _direct(entry, d, p, opener=None):
    """the file over HTTPS at its revision into p, a stopped run's .part resumed as this process's own (a Range from its size)"""
    os.makedirs(os.path.dirname(p), exist_ok=True)  # (its own folder: a path under one, as DeepSeek's engram/)
    url = f"{HUB}/{entry['repo']}/resolve/{entry['revision']}/{entry['path']}"
    part = _part(p)
    if not os.path.exists(part):  # resume a stopped run's partial, taken over as our own (a live one's is its own)
        stopped = []
        for x in [y for y in _stopped(p) if y != p + ".part"]:
            try:
                n = os.path.getsize(x)
            except OSError:
                continue  # (another run took it first)
            if n <= entry["bytes"]:
                stopped.append((n, x))
        if stopped:
            try:
                os.replace(max(stopped)[1], part)
            except OSError:
                pass  # (another run took it first: start whole, beside theirs)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > entry["bytes"]:
        os.remove(part)
        have = 0
    left = f", from {have / 1e9:.1f} GB" if have else ""
    print(f"  fetching {entry['repo']}/{entry['path']} ({entry['bytes'] / 1e9:.1f} GB) at {entry['revision'][:12]}{left}",
          flush=True)
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        with (opener or urllib.request.urlopen)(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
            if have and getattr(r, "status", 206) != 206:   # (the server sent the whole file: start again)
                f.truncate(0)
            while True:
                b = r.read(PIECE)
                if not b:
                    break
                f.write(b)
    except OSError as x:
        raise FetchError(f"{entry['path']}: the download failed ({x}) - run again to resume it")
    got = os.path.getsize(part)
    if got != entry["bytes"]:
        raise FetchError(f"{entry['path']}: {got} bytes of {entry['bytes']} - run again to resume it")
    os.replace(part, p)


def fetcher(models, opener=None):
    """fetch(entry) -> the checked file's path (opener: urllib's, or a test's)"""
    exe = shutil.which("hf")

    def fetch(entry):
        d = cache(models, entry)
        p = os.path.join(d, entry["path"])
        if not (os.path.exists(p) and userfiles.matches(p, entry)) and "release" in entry:
            _asset(entry, d, p)
            if not userfiles.matches(p, entry):
                raise FetchError(f"{entry['path']}: its bytes or SHA-256 are not the manifest's - not used")
        elif not (os.path.exists(p) and userfiles.matches(p, entry)) and entry["bytes"] > HF_CLI_MAX:
            _direct(entry, d, p, opener)
            if not userfiles.matches(p, entry):
                os.remove(p)
                raise FetchError(f"{entry['path']}: its bytes or SHA-256 are not the manifest's - not used")
        elif not (os.path.exists(p) and userfiles.matches(p, entry)):
            if not exe:
                raise FetchError("the `hf` CLI is needed to download: pip install -U huggingface_hub")
            print(f"  fetching {entry['repo']}/{entry['path']} ({entry['bytes'] / 1e9:.1f} GB) at "
                  f"{entry['revision'][:12]}", flush=True)
            r = subprocess.run([exe, "download", entry["repo"], entry["path"], "--revision", entry["revision"],
                                "--local-dir", d])
            if r.returncode != 0 or not os.path.exists(p):
                raise FetchError(f"{entry['path']}: the download failed")
            if not userfiles.matches(p, entry):
                raise FetchError(f"{entry['path']}: its bytes or SHA-256 are not the manifest's - not used")
        return p

    return fetch
