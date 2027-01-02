"""Runs the real agent process against a local git repo and a fake Hugging Face Hub."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
sys.dont_write_bytecode = True
from agent import JobError, parse_job  # noqa: E402

FAKE_HUB = '''
import os, shutil, types
from pathlib import Path
HUB = Path(os.environ["FAKE_HUB"])
def _up():
    if (HUB.parent / "hub_down").exists(): raise ConnectionError("hub down")
class CommitOperationAdd:
    def __init__(self, path_in_repo, path_or_fileobj):
        self.dst, self.src = path_in_repo, path_or_fileobj
class HfApi:
    def whoami(self): _up(); return {"name": "me"}
    def repo_info(self, repo): return types.SimpleNamespace(private=True)
    def create_commit(self, repo, ops, commit_message):
        _up()
        for op in ops:
            p = HUB / op.dst; p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(op.src) if isinstance(op.src, bytes) else shutil.copy(op.src, p)
    def hf_hub_download(self, repo, name):
        _up()
        from .utils import EntryNotFoundError
        if not (HUB / name).exists(): raise EntryNotFoundError
        return str(HUB / name)
'''


class ParseTest(unittest.TestCase):
    def test_script_options(self):
        job = parse_job("jobs/a.py", "# autodeploy: gpus = 2\n# autodeploy: retries = 1\n")
        self.assertEqual((job.gpus, job.retries, job.run), (2, 1, "uv run a.py"))

    def test_rejects(self):
        for path, text in [("jobs/a.toml", ""), ("jobs/a.toml", "run='x'\nfolder='../..'"),
                           ("jobs/a.toml", "run='x'\nfolder='.'"), ("jobs/a.toml", "run='x'\ngpu=1"),
                           ("jobs/a.toml", "run='x'\ngpus='1'"), ("jobs/a.toml", "run='x'\ngpus=-1"),
                           ("jobs/a b.toml", "run='x'"), ("jobs/a.toml", "run=")]:
            with self.subTest(text=text, path=path), self.assertRaises(JobError):
                parse_job(path, text)

    def test_examples(self):
        for p in (ROOT / "examples").glob("*.*"):
            parse_job(f"jobs/{p.name}", p.read_text())


class AgentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.src, self.data, self.hub = self.dir / "src", self.dir / "data", self.dir / "hub"
        (self.src / "jobs").mkdir(parents=True)
        self.hub.mkdir()
        pkg = self.dir / "py" / "huggingface_hub"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(FAKE_HUB)
        (pkg / "utils.py").write_text("class EntryNotFoundError(Exception): pass\n"
                                      "class RepositoryNotFoundError(Exception): pass\n")
        self.git("init", "-q", "-b", "main")
        self.push({"jobs/.gitkeep": ""})
        self.proc = None
        self.addCleanup(self.stop_agent)

    def git(self, *args):
        subprocess.run(["git", "-C", self.src, "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True)

    def push(self, files):
        for name, text in files.items():
            p = self.src / name
            if text is None:
                p.unlink()
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")

    def start_agent(self, **env):
        self.proc = subprocess.Popen([sys.executable, ROOT / "server/agent.py"], env={
            **os.environ, "AUTODEPLOY_DATA": str(self.data), "AUTODEPLOY_REPO": f"file://{self.src}",
            "AUTODEPLOY_GPUS": "2", "AUTODEPLOY_POLL_SECONDS": "0.3", "AUTODEPLOY_SYNC_SECONDS": "0.5",
            "AUTODEPLOY_TICK_SECONDS": "0.1", "AUTODEPLOY_GRACE_SECONDS": "2", "AUTODEPLOY_SETTLE_SECONDS": "0",
            "PYTHONPATH": str(self.dir / "py"), "FAKE_HUB": str(self.hub), **env,
        }, stdout=subprocess.DEVNULL if not os.environ.get("V") else None)

    def stop_agent(self, sig=signal.SIGTERM):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(sig)
            self.proc.wait(20)

    def run_of(self, name):
        try:
            runs = json.loads((self.data / "state.json").read_text())["runs"]
        except FileNotFoundError:
            return None, {}
        found = [(k, v) for k, v in runs.items() if v["name"] == name]
        return found[-1] if found else (None, {})

    def wait(self, name, status, **fields):
        end = time.time() + 20
        while time.time() < end:
            run_id, run = self.run_of(name)
            if run.get("status") == status and all(run.get(k) == v for k, v in fields.items()):
                return run_id, run
            time.sleep(0.05)
        self.fail(f"{name} never became {status} {fields}, is {run}")

    def test_script_and_folder_jobs_upload(self):
        self.push({"jobs/one.sh": "echo hi-$CUDA_VISIBLE_DEVICES; echo w > $OUTPUT_DIR/w.bin",
                   "jobs/two.toml": "folder='two'\ngpus=2\nrun='bash go.sh'\nenv={A=3}",
                   "jobs/two/go.sh": "echo $A-$NUM_GPUS > $OUTPUT_DIR/a.txt"})
        self.start_agent()
        one, _ = self.wait("one", "done", upload="done")
        two, _ = self.wait("two", "done", upload="done")
        self.assertEqual((self.hub / one / "out/w.bin").read_text(), "w\n")
        self.assertIn("hi-0", (self.hub / one / "log.txt").read_text())
        self.assertEqual((self.hub / two / "out/a.txt").read_text(), "3-2\n")

    def test_retry_resumes_from_output_dir(self):
        self.push({"jobs/r.sh": "# autodeploy: retries = 1\n[ -f $OUTPUT_DIR/c ] && exit 0; touch $OUTPUT_DIR/c; exit 3"})
        self.start_agent()
        self.assertEqual(self.wait("r", "done")[1]["attempt"], 2)

    def test_fails_without_retries_and_invalid(self):
        self.push({"jobs/f.sh": "exit 4", "jobs/i.toml": "nope=1", "jobs/m.toml": "run='x'\nfolder='gone'"})
        self.start_agent()
        self.assertEqual(self.wait("f", "failed")[1]["exit_code"], 4)
        self.wait("i", "invalid")
        self.wait("m", "invalid")

    def test_delete_stops_job_even_if_it_ignores_sigterm(self):
        self.push({"jobs/s.sh": "trap '' TERM; setsid sleep 987 & while :; do sleep 0.1; done"})
        self.start_agent()
        self.wait("s", "running")
        self.push({"jobs/s.sh": None})
        self.wait("s", "cancelled")
        self.assertNotEqual(subprocess.run(["pgrep", "-f", "^sleep 987$"], stdout=subprocess.DEVNULL).returncode, 0)

    def test_restart_requeues_and_finished_jobs_do_not_rerun(self):
        self.push({"jobs/a.sh": "true", "jobs/l.sh": "trap 'touch $OUTPUT_DIR/saved; exit 1' TERM\n"
                   "[ -f $OUTPUT_DIR/saved ] && exit 0\nwhile :; do sleep 0.1; done"})
        self.start_agent()
        self.wait("a", "done")
        self.wait("l", "running")
        self.stop_agent()
        self.assertEqual(self.run_of("l")[1]["status"], "queued")
        self.start_agent()
        self.assertEqual(self.wait("l", "done")[1]["failures"], 0)
        self.assertEqual(self.run_of("a")[1]["attempt"], 1)

    def test_lost_volume_restores_state_from_hub(self):
        self.push({"jobs/a.sh": "true"})
        self.start_agent()
        self.wait("a", "done", upload="done")
        end = time.time() + 10
        while '"upload": "done"' not in (self.hub / "state.json").read_text() and time.time() < end:
            time.sleep(0.1)
        self.stop_agent()
        subprocess.run(["rm", "-rf", self.data], check=True)
        self.start_agent()
        time.sleep(2)
        self.assertEqual(self.run_of("a")[1]["attempt"], 1)

    def test_hub_outage_is_retried(self):
        self.push({"jobs/a.sh": "echo 1 > $OUTPUT_DIR/x"})
        self.start_agent()
        self.wait("a", "done", upload="done")
        (self.dir / "hub_down").touch()
        self.push({"jobs/b.sh": "echo 1 > $OUTPUT_DIR/x"})
        self.wait("b", "done", upload="pending")
        time.sleep(1.5)
        self.wait("b", "done", upload="pending")
        (self.dir / "hub_down").unlink()
        b, _ = self.wait("b", "done", upload="done")
        self.assertTrue((self.hub / b / "out/x").exists())

    def test_two_gpu_job_waits_then_runs(self):
        self.push({"jobs/a.sh": "sleep 1.5", "jobs/b.sh": "# autodeploy: gpus = 2\n# autodeploy: priority = -1\ntrue",
                   "jobs/c.sh": "# autodeploy: gpus = 9\ntrue"})
        self.start_agent()
        self.wait("a", "running")
        self.assertEqual(self.run_of("b")[1]["status"], "queued")
        self.assertEqual(self.wait("b", "done")[1]["gpus"], [0, 1])
        self.assertEqual(self.run_of("c")[1]["status"], "queued")

    def test_three_gpus_share_the_ram_budget(self):
        opt = "# autodeploy: ram_gb = 60\n"
        self.push({"jobs/a.sh": opt + "sleep 3", "jobs/b.sh": opt + "sleep 3", "jobs/c.sh": opt + "echo $RAM_GB",
                   "jobs/d.sh": "# autodeploy: ram_gb = 121\ntrue"})
        self.start_agent(AUTODEPLOY_GPUS="3")
        self.wait("a", "running")
        self.wait("b", "running")
        time.sleep(0.5)
        self.assertEqual(self.run_of("c")[1]["status"], "queued")  # a GPU is free, RAM is not
        self.wait("c", "done")
        self.assertEqual(self.run_of("d")[1]["status"], "queued")

    def test_default_ram_lets_three_jobs_run_together(self):
        self.push({f"jobs/{n}.sh": f"# {n}\nsleep 3" for n in "abc"})
        self.start_agent(AUTODEPLOY_GPUS="3")
        for n in "abc":
            self.assertEqual(self.wait(n, "running")[1]["ram_gb"], 32)

    def test_job_over_its_ram_limit_is_stopped(self):
        code = "import time; x = bytearray(400_000_000); time.sleep(60)"
        self.push({"jobs/fat.sh": f"# autodeploy: ram_gb = 0.2\n# autodeploy: retries = 3\npython3 -c '{code}'"})
        self.start_agent(AUTODEPLOY_RAM_CHECK_SECONDS="0.2")
        run = self.wait("fat", "failed")[1]
        self.assertIn("limit is 0.2", run["error"])
        self.assertEqual(run["attempt"], 1)

    # Disk tests use a 10 MB limit, so space is freed above 9 MB.
    DISK = {"AUTODEPLOY_DISK_GB": "0.01", "AUTODEPLOY_DISK_CHECK_SECONDS": "0.2"}

    def wait_gone(self, path):
        end = time.time() + 10
        while path.exists() and time.time() < end:
            time.sleep(0.05)
        self.assertFalse(path.exists(), path)

    def test_disk_limit_deletes_oldest_uploaded_run(self):
        self.push({"jobs/a.sh": "head -c 6000000 /dev/urandom > $OUTPUT_DIR/x"})
        self.start_agent(**self.DISK)
        a, _ = self.wait("a", "done", upload="done")
        self.push({"jobs/b.sh": "head -c 6000000 /dev/urandom > $OUTPUT_DIR/x; true"})
        b, _ = self.wait("b", "done", upload="done")
        self.wait_gone(self.data / "runs" / a)
        time.sleep(1)
        self.assertTrue((self.data / "runs" / b / "out/x").exists())
        self.assertTrue((self.hub / a / "out/x").exists())

    def test_disk_limit_keeps_runs_that_are_not_uploaded(self):
        self.push({"jobs/a.sh": "true"})
        self.start_agent(**self.DISK)
        self.wait("a", "done", upload="done")
        (self.dir / "hub_down").touch()
        self.push({"jobs/b.sh": "head -c 12000000 /dev/urandom > $OUTPUT_DIR/x"})
        b, _ = self.wait("b", "done", upload="pending")
        time.sleep(1.5)
        self.assertTrue((self.data / "runs" / b / "out/x").exists())
        (self.dir / "hub_down").unlink()
        self.wait_gone(self.data / "runs" / b)
        self.assertTrue((self.hub / b / "out/x").exists())

    def test_disk_limit_holds_new_jobs_but_not_running_ones(self):
        self.push({"jobs/a.sh": "head -c 12000000 /dev/urandom > $OUTPUT_DIR/x; sleep 4"})
        self.start_agent(**self.DISK)
        self.wait("a", "running")
        time.sleep(1.5)
        self.push({"jobs/b.sh": "true"})
        self.wait("b", "queued")
        time.sleep(1)
        self.assertEqual(self.run_of("a")[1]["status"], "running")
        self.assertEqual(self.run_of("b")[1]["status"], "queued")  # a GPU is free, disk space is not
        self.assertIn("waiting for disk space", (self.hub / "state.json").read_text())
        self.wait("a", "done")
        self.assertNotIn("note", self.wait("b", "done")[1])

    def test_disk_limit_clears_caches_when_idle(self):
        (self.data / "uv").mkdir(parents=True)
        (self.data / "uv/big").write_bytes(os.urandom(12_000_000))
        self.push({"jobs/a.sh": "true"})
        self.start_agent(**self.DISK)
        self.wait("a", "done")
        self.assertFalse((self.data / "uv/big").exists())

    def test_self_update_adopts_good_and_rejects_bad(self):
        self.start_agent(AUTODEPLOY_SELF_UPDATE="1")
        self.push({"server/agent.py": "syntax error("})
        end = time.time() + 10
        while not (self.data / "agent/rejected.py").exists() and time.time() < end:
            time.sleep(0.1)
        self.assertTrue((self.data / "agent/rejected.py").exists())
        self.assertIsNone(self.proc.poll())
        self.push({"server/agent.py": "import sys; sys.exit(0)"})
        self.proc.wait(10)
        self.assertTrue((self.data / "agent/current.py").exists())


if __name__ == "__main__":
    unittest.main()
