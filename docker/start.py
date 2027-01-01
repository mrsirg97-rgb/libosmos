"""the container's start: the pack installed when this osmos or its options have not installed it, then osmos-api in
this process's place. with arguments, the installer's own (--list, --doctor). settings come from docker/compose.yaml"""
import ipaddress
import json
import os
import re
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = os.path.join(ROOT, "bin", "osmos-api")
INSTALL = [sys.executable, os.path.join(ROOT, "tools", "install", "osmos_install.py"), "--no-build"]
PORT = 8091  # inside the container; compose.yaml publishes it
MARK = ".container.json"  # beside osmos.json: the version and options this container installed the pack with
PACK = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# an install's choices, with the values each takes; what the container decides itself (--models, --serve, ...) is not here
OPTIONS = {"--vision": 0, "--npu": 0, "--int4": 0, "--int4-dense": 0, "--dflash2": 0, "--q5k-dense": 0, "--q8-dense": 0,
           "--abliterated": 0, "--liberated": 0, "--trust-size": 0, "--ctx": 1}


def loopback(bind):
    try:
        return bind == "localhost" or ipaddress.ip_address(bind.strip("[]")).is_loopback
    except ValueError:
        return False


def options(text):
    words = shlex.split(text)
    left = iter(words)
    for w in left:
        if w not in OPTIONS:
            raise SystemExit(f"OSMOS_OPTIONS: {w!r} is not one the container takes ({' '.join(OPTIONS)})")
        for _ in range(OPTIONS[w]):
            if next(left, None) is None:
                raise SystemExit(f"OSMOS_OPTIONS: {w} needs a value")
    return words


def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def prepare(env, version, run):
    """the osmos-api command for env's pack, installed first if it has to be (run: a command's exit code)"""
    pack, models = env.get("OSMOS_PACK", ""), env["OSMOS_MODELS"]
    if not PACK.fullmatch(pack):
        raise SystemExit("OSMOS_PACK: name a pack in .env (docker compose run --rm osmos --list)")
    if not loopback(env.get("OSMOS_BIND", "127.0.0.1")) and not env.get("OSMOS_API_KEY"):
        raise SystemExit("OSMOS_BIND opens osmos to the network: set OSMOS_API_KEY too")
    opts = options(env.get("OSMOS_OPTIONS", ""))
    out = os.path.join(models, pack)
    mark, want = os.path.join(out, MARK), {"version": version, "options": opts}
    if os.path.exists(os.path.join(out, "osmos.json")) and not os.path.exists(mark):
        if opts:
            raise SystemExit(f"{out} was installed outside the container: OSMOS_OPTIONS would not change it - set them "
                             "with osmos-install, or remove that folder's osmos.json to install it here")
        for dirpath, _, files in os.walk(out):
            for name in files:
                p = os.path.join(dirpath, name)
                if os.path.islink(p) and not os.path.exists(p):
                    raise SystemExit(f"{p} links to {os.readlink(p)}, which the container cannot see: add that "
                                     "folder to compose.yaml's volumes, at the same path")
        print(f"{pack}: installed outside the container, served as it is", flush=True)
    elif read(mark) != want:
        os.makedirs(out, exist_ok=True)
        open(mark, "w").close()  # the container's from here on, and not yet whole
        if run(INSTALL + [pack, "--models", models] + opts):
            raise SystemExit(f"{pack}: not installed, the lines above say why")
        with open(mark, "w", encoding="utf-8") as f:
            json.dump(want, f)
    print(f"published on {env.get('OSMOS_BIND', '127.0.0.1')}"
          f"{', a key required' if env.get('OSMOS_API_KEY') else ', no key'}", flush=True)
    hosts = [a for h in env.get("OSMOS_ALLOW_HOST", "").split() for a in ("--allow-host", h)]
    return [API, "--config", out, "--host", "0.0.0.0", "--port", str(PORT)] + hosts


def device(path="/dev/kfd"):
    if os.access(path, os.R_OK | os.W_OK):
        return None
    return f"{path} cannot be opened: the container was not given the GPU (start it with docker/compose.yaml)"


def main(args):
    models = os.environ["OSMOS_MODELS"]
    if args:
        os.execv(INSTALL[0], INSTALL + ["--models", models] + args)
    why = device()
    if why:
        raise SystemExit(why)
    sys.path.insert(0, os.path.dirname(INSTALL[1]))
    import manifest
    from osmos_install import HERE, own_version
    packs = manifest.load(os.path.join(HERE, "packs.json"))
    env = dict(os.environ, OSMOS_PACK=manifest.pack_id(packs, os.environ.get("OSMOS_PACK", "")))  # a renamed pack's
    run = lambda cmd: subprocess.run(cmd).returncode  # noqa: E731
    cmd = prepare(env, own_version(), run)
    run(INSTALL + ["--doctor", "--models", models])  # what it says is for the log: osmos-api refuses for itself
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main(sys.argv[1:])
