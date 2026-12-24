"""Tests of tools/dev against throwaway repositories and a stand in cargo.

Run: python3 -m unittest tools/test_dev.py
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

DEV = Path(__file__).resolve().parent / "dev"
sys.dont_write_bytecode = True
dev = SourceFileLoader("dev", str(DEV)).load_module()

CARGO = """#!{python}
import json, os, sys, time
log = os.environ["FAKE_LOG"]
with open(log, "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
a = sys.argv[1:]
if a[0] == "metadata":
    print(json.dumps({{"packages": [
        {{"name": "vx_core", "dependencies": []}},
        {{"name": "vx_game", "dependencies": [{{"name": "vx_core"}}]}}]}}))
elif "--no-run" in a:
    root = os.getcwd()
    for c in ("vx_core", "vx_game"):
        print(json.dumps({{"reason": "compiler-artifact", "executable": os.environ["FAKE_TEST"],
            "profile": {{"test": True}}, "target": {{"name": c}},
            "manifest_path": f"{{root}}/crates/{{c}}/Cargo.toml"}}))
elif a[0] == "hold":
    open(a[1], "w").close()
    time.sleep(float(a[2]))
"""

TEST = """#!/bin/sh
echo "test $PWD $@ gpu=$VX_REQUIRE_GPU atlas=$VX_ATLAS_DIR" >> "$FAKE_LOG"
[ -n "$FAKE_TOUCH" ] && echo x >> "$FAKE_TOUCH"
[ -n "$FAKE_SILENT" ] && exit 0
echo "test result: ok. 3 passed; 0 failed; 0 ignored"
exit ${FAKE_CODE:-0}
"""


class DevTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.repo = self.dir / "repo"
        for c in ("vx_core", "vx_game"):
            (self.repo / "crates" / c).mkdir(parents=True)
            (self.repo / "crates" / c / "lib.rs").write_text("a\n")
        (self.repo / ".gitignore").write_text("target/\n.claude/worktrees/\n")
        (self.repo / "tools").mkdir()
        (self.repo / "tools/slow-tests.txt").write_text("# head\nvx_core lod::slow\n")
        bin_dir = self.dir / "bin"
        bin_dir.mkdir()
        for name, text in (("cargo", CARGO.format(python=sys.executable)), ("test", TEST)):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        self.log = self.dir / "log"
        self.log.touch()
        self.env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
                        VX_DEV_CACHE=str(self.dir / "cache"), FAKE_LOG=str(self.log),
                        FAKE_TEST=str(bin_dir / "test"), GIT_CONFIG_GLOBAL="/dev/null",
                        GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                        GIT_COMMITTER_EMAIL="t@t")
        self.env.pop("VX_REQUIRE_GPU", None)
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A")
        self.git("commit", "-qm", "one")

    def git(self, *args, cwd=None):
        return subprocess.run(["git", *args], cwd=cwd or self.repo, env=self.env, check=True,
                              text=True, capture_output=True).stdout.strip()

    def dev(self, *args, cwd=None, code=0, **env):
        r = subprocess.run([sys.executable, DEV, *args], cwd=cwd or self.repo, text=True,
                           env={**self.env, **env}, capture_output=True, timeout=60)
        self.assertEqual(r.returncode, code, r.stdout + r.stderr)
        return r.stdout

    def hold(self, name, seconds):
        flag = self.dir / name
        p = subprocess.Popen([sys.executable, DEV, "cargo", "hold", str(flag), str(seconds)],
                             cwd=self.repo, env=self.env, stdout=subprocess.DEVNULL)
        self.addCleanup(p.wait)
        return p, flag

    def wait(self, path, limit=10):
        end = time.monotonic() + limit
        while not path.exists():
            self.assertLess(time.monotonic(), end, f"{path} never appeared")
            time.sleep(0.02)

    def test_affected_crates_are_the_changed_ones_and_their_dependents(self):
        crates = {"vx_core": set(), "vx_render": {"vx_core"}, "vx_game": {"vx_render"},
                  "vx_universe": {"vx_core"}}
        self.assertEqual(dev.affected(["crates/vx_render/src/a.rs"], crates),
                         {"vx_render", "vx_game"})
        self.assertEqual(dev.affected(["assets/shaders/a.wgsl"], crates), {"vx_render", "vx_game"})
        self.assertEqual(dev.affected(["Cargo.lock"], crates), set(crates))
        self.assertEqual(dev.affected(["CLAUDE.md", "tools/dev"], crates), set())
        self.assertEqual(dev.affected(None, crates), set(crates))

    def test_check_runs_the_quick_tests_of_uncommitted_changes(self):
        self.assertIn("nothing to check", self.dev("check"))
        (self.repo / "crates/vx_game/new.rs").write_text("b\n")
        self.dev("check")
        log = self.log.read_text()
        self.assertIn("crates/vx_game", log)
        self.assertNotIn("test " + str(self.repo / "crates/vx_core"), log)
        (self.repo / "crates/vx_core/lib.rs").write_text("b\n")
        self.dev("check")
        self.assertIn("--exact --skip lod::slow", self.log.read_text())

    def test_a_gate_pass_holds_for_the_same_files_only(self):
        (self.repo / "crates/vx_core/lib.rs").write_text("b\n")
        self.assertIn("6 tests passed", self.dev("gate"))
        self.assertIn("gpu=1", self.log.read_text())
        self.assertNotIn("--skip", self.log.read_text())
        self.git("commit", "-qam", "two")
        self.assertIn("passed the gate at", self.dev("gate"))
        (self.repo / "crates/vx_core/lib.rs").write_text("c\n")
        self.assertIn("6 tests passed", self.dev("gate"))

    def test_a_failed_or_silent_test_run_is_not_a_pass(self):
        self.dev("gate", code=1, FAKE_CODE="1")
        self.dev("gate", code=1, FAKE_SILENT="1")
        self.assertIn("6 tests passed", self.dev("gate"))

    def test_files_changed_during_the_gate_record_no_pass(self):
        out = self.dev("gate", code=1, FAKE_TOUCH=str(self.repo / "crates/vx_core/lib.rs"))
        self.assertIn("files changed during the gate", out)
        self.assertIn("6 tests passed", self.dev("gate"))

    def test_two_jobs_run_at_once_and_a_third_waits(self):
        self.hold("a", 2)
        self.hold("b", 2)
        self.wait(self.dir / "a")
        self.wait(self.dir / "b")
        start = time.monotonic()
        self.assertIn("waiting", self.dev("cargo", "other"))
        self.assertGreater(time.monotonic() - start, 0.5)

    def test_a_killed_caller_keeps_the_lock_until_its_job_ends(self):
        first, flag = self.hold("a", 2)
        self.wait(flag)
        first.send_signal(signal.SIGKILL)
        first.wait()
        # `times` needs the machine alone, so it waits for the orphaned job, then gets it.
        start = time.monotonic()
        self.assertIn("waiting", self.dev("times"))
        self.assertGreater(time.monotonic() - start, 0.5)

    def test_slots_are_reused_and_work_in_them_is_never_touched(self):
        (self.repo / "target/fast").mkdir(parents=True)
        (self.repo / "target/fast/built").touch()
        paths = [Path(self.dev("slot", "claim", b).splitlines()[-1]) for b in ("a", "b", "c")]
        self.assertEqual(len(set(paths)), 3)
        self.assertEqual(self.git("branch", "--show-current", cwd=paths[0]), "a")
        self.assertIn("every slot is taken", self.dev("slot", "claim", "d", code=1))
        (paths[1] / "new.rs").write_text("work\n")
        self.assertIn("uncommitted", self.dev("slot", "release", cwd=paths[1], code=1))
        self.git("switch", "-q", "--detach", cwd=paths[1])
        self.dev("slot", "claim", "d", code=1)
        self.assertEqual((paths[1] / "new.rs").read_text(), "work\n")
        self.dev("slot", "release", "slot-1")
        self.assertEqual(Path(self.dev("slot", "claim", "d").splitlines()[-1]), paths[0])

    def test_a_commit_on_no_branch_keeps_its_slot(self):
        path = Path(self.dev("slot", "claim", "a").splitlines()[-1])
        self.git("switch", "-q", "--detach", cwd=path)
        self.git("commit", "-q", "--allow-empty", "-m", "loose", cwd=path)
        self.assertIn("on no branch", self.dev("slot", "list"))

    def test_it_runs_without_a_main_branch_or_systemd(self):
        self.git("branch", "-m", "work")
        self.assertIn("vx_core, vx_game", self.dev("check", CI="1"))

    def test_the_atlas_cache_follows_the_generation_sources(self):
        def used():
            self.log.write_text("")
            self.dev("test")
            return self.log.read_text().split("atlas=")[1].split()[0]
        first = used()
        (self.repo / "crates/vx_game/lib.rs").write_text("b\n")
        self.assertEqual(used(), first)
        (self.repo / "crates/vx_core/lib.rs").write_text("b\n")
        self.assertNotEqual(used(), first)


if __name__ == "__main__":
    unittest.main()
