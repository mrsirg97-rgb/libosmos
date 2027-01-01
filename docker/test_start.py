"""docker/start.py on fake packs: what each start runs, and what it refuses"""
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import start  # noqa: E402


class Start(unittest.TestCase):
    def setUp(self):
        self.models = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.models, True)
        self.ran = []

    def env(self, **kw):
        return dict({"OSMOS_PACK": "muse", "OSMOS_MODELS": self.models}, **kw)

    def install(self, cmd):
        self.ran.append(cmd)
        os.makedirs(os.path.join(self.models, "muse"), exist_ok=True)
        with open(os.path.join(self.models, "muse", "osmos.json"), "w") as f:
            json.dump({"pack": "muse"}, f)
        return 0

    def go(self, version="1.0.0", run=None, **kw):
        return start.prepare(self.env(**kw), version, run or self.install)

    def test_first_start_installs_then_serves(self):
        cmd = self.go()
        self.assertEqual(len(self.ran), 1)
        for a in ("muse", "--no-build", "--models", self.models):
            self.assertIn(a, self.ran[0])
        self.assertEqual(cmd[:3], [start.API, "--config", os.path.join(self.models, "muse")])

    def test_a_restart_installs_nothing(self):
        self.go()
        self.go()
        self.assertEqual(len(self.ran), 1)

    def test_a_new_version_or_other_options_install_again(self):
        self.go()
        self.go(version="1.0.1")
        self.assertEqual(len(self.ran), 2)
        self.go(version="1.0.1", OSMOS_OPTIONS="--vision --ctx 65536")
        self.assertEqual(len(self.ran), 3)
        self.assertEqual(self.ran[2][-3:], ["--vision", "--ctx", "65536"])

    def test_a_failed_install_is_not_remembered(self):
        with self.assertRaises(SystemExit):
            self.go(run=lambda cmd: 1)
        self.go()
        self.assertEqual(len(self.ran), 1)

    def test_an_install_cut_short_over_an_old_one_runs_again(self):
        self.go()
        with self.assertRaises(SystemExit):
            self.go(version="1.0.1", run=lambda cmd: 1)
        self.go()                                         # back on 1.0.0: the folder is half 1.0.1's
        self.assertEqual(len(self.ran), 2)

    def test_a_pack_installed_outside_is_served_untouched(self):
        self.install([])
        self.ran.clear()
        path = os.path.join(self.models, "muse", "osmos.json")
        before = os.stat(path).st_mtime_ns
        self.go()
        self.assertEqual((self.ran, os.stat(path).st_mtime_ns), ([], before))
        self.assertEqual(os.listdir(os.path.join(self.models, "muse")), ["osmos.json"])
        with self.assertRaises(SystemExit) as x:          # options it would not get: said, not dropped
            self.go(OSMOS_OPTIONS="--npu")
        self.assertIn("outside", str(x.exception))

    def test_an_outside_pack_whose_files_are_not_mounted(self):
        self.install([])
        os.symlink("/nowhere/big.gguf", os.path.join(self.models, "muse", "big.gguf"))
        with self.assertRaises(SystemExit) as x:
            self.go()
        self.assertIn("/nowhere/big.gguf", str(x.exception))
        os.remove(os.path.join(self.models, "muse", "big.gguf"))
        os.makedirs(os.path.join(self.models, "muse", "drafter"))
        os.symlink("/nowhere/dspark.bin", os.path.join(self.models, "muse", "drafter", "dspark.bin"))
        with self.assertRaises(SystemExit) as x:
            self.go()
        self.assertIn("/nowhere/dspark.bin", str(x.exception))

    def test_open_to_the_network_needs_a_key(self):
        for bind in ("0.0.0.0", "192.168.1.4", "::", "[::]", "", "localhost.evil.com", "127.0.0.1.evil.com"):
            with self.assertRaises(SystemExit, msg=bind) as x:
                self.go(OSMOS_BIND=bind)
            self.assertIn("OSMOS_API_KEY", str(x.exception))
            self.go(OSMOS_BIND=bind, OSMOS_API_KEY="k")
        for bind in ("127.0.0.1", "::1", "[::1]", "localhost"):
            self.go(OSMOS_BIND=bind)
        with self.assertRaises(SystemExit):               # compose passes an unset key as ""
            self.go(OSMOS_BIND="0.0.0.0", OSMOS_API_KEY="")

    def test_the_key_is_on_no_command_line(self):
        cmd = self.go(OSMOS_API_KEY="sekrit")
        self.assertNotIn("sekrit", " ".join(cmd + self.ran[0]))

    def test_allowed_hosts(self):
        cmd = self.go(OSMOS_ALLOW_HOST="osmos halo.lan:8091")
        self.assertEqual([cmd[i + 1] for i, a in enumerate(cmd) if a == "--allow-host"], ["osmos", "halo.lan:8091"])

    def test_pack_names(self):
        for bad in ("", "../x", "/etc", "a/b", "--help", ".", ".."):
            with self.assertRaises(SystemExit, msg=bad):
                self.go(OSMOS_PACK=bad)
        self.assertEqual(self.ran, [])

    def test_options_it_sets_itself_are_refused(self):
        for bad in ("--serve", "--models /x", "--models=/x", "--upgrade", "--dry-run", "--rig", "other-pack"):
            with self.assertRaises(SystemExit, msg=bad):
                self.go(OSMOS_OPTIONS=bad)
        self.assertEqual(self.ran, [])

    def test_gpu_not_passed_in(self):
        why = start.device(os.path.join(self.models, "kfd"))
        self.assertIn("compose", why)
        open(os.path.join(self.models, "kfd"), "w").close()
        self.assertIsNone(start.device(os.path.join(self.models, "kfd")))

    def test_the_example_env_names_a_pack(self):
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "env.example")) as f:
            pack = [l.split("=", 1)[1].strip() for l in f if l.startswith("OSMOS_PACK=")]
        with open(os.path.join(here, "..", "tools", "install", "packs.json")) as f:
            self.assertIn(pack[0], json.load(f)["packs"])


if __name__ == "__main__":
    unittest.main()
