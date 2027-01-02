#!/usr/bin/env python3
"""autodeploy agent: polls a git repo for jobs, runs them on local GPUs, uploads results.

The repo is the desired state. A job is identified by its name plus a hash of its
content, so each version runs once, editing a job replaces it, and deleting it stops it.
"""
import concurrent.futures
import hashlib
import json
import os
import posixpath
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import traceback
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(os.environ.get("AUTODEPLOY_DATA", "/data"))
REPO_URL = os.environ.get("AUTODEPLOY_REPO", "")
BRANCH = os.environ.get("AUTODEPLOY_BRANCH", "main")
POLL_SECONDS = float(os.environ.get("AUTODEPLOY_POLL_SECONDS", "120"))
SYNC_SECONDS = float(os.environ.get("AUTODEPLOY_SYNC_SECONDS", "300"))
GRACE_SECONDS = float(os.environ.get("AUTODEPLOY_GRACE_SECONDS", "120"))
SETTLE_SECONDS = float(os.environ.get("AUTODEPLOY_SETTLE_SECONDS", "60"))
KEEP_DAYS = float(os.environ.get("AUTODEPLOY_KEEP_DAYS", "7"))
TICK_SECONDS = float(os.environ.get("AUTODEPLOY_TICK_SECONDS", "2"))
RESULTS_REPO = os.environ.get("AUTODEPLOY_RESULTS_REPO", "")
UPLOADS = os.environ.get("AUTODEPLOY_UPLOADS", "1") != "0"

RAM_CAP_GB = float(os.environ.get("AUTODEPLOY_RAM_GB", "128"))  # the container's hard limit
RAM_RESERVE_GB = min(8, RAM_CAP_GB / 8)  # for the agent and uploads
RAM_CHECK_SECONDS = float(os.environ.get("AUTODEPLOY_RAM_CHECK_SECONDS", "10"))
RAM_GRACE_SECONDS = 30  # shorter than usual: a job over its limit may still be growing

DISK_CAP_GB = float(os.environ.get("AUTODEPLOY_DISK_GB") or 0)  # for everything in DATA; 0 = no limit
DISK_HIGH_GB = DISK_CAP_GB * 0.9  # above this, free space and hold new jobs
DISK_CHECK_SECONDS = float(os.environ.get("AUTODEPLOY_DISK_CHECK_SECONDS", "60"))
DISK_NOTE = f"waiting for disk space, limit is {DISK_CAP_GB:g} GB"

HEARTBEAT_SECONDS = 1800
MAX_CRASHES = 3
LOG_TAIL_BYTES = 1_000_000
AGENT_PATH = "server/agent.py"
FINISHED = {"done", "failed", "cancelled", "invalid"}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")


# Jobs volunteer for the kernel's OOM killer, so running out of RAM never takes the agent down.
OOM_FIRST = 'echo 500 > /proc/self/oom_score_adj; exec bash -c "$0"'


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------- job files


class JobError(Exception):
    pass


@dataclass
class Job:
    run: str
    folder: str | None = None  # repo-relative
    gpus: int = 1
    ram_gb: float = 0  # 0 = default share, see Agent.ram_for
    priority: int = 0
    retries: int = 0
    timeout_hours: float = 0
    upload_every_min: float = 30
    upload_ignore: list = field(default_factory=list)
    env: dict = field(default_factory=dict)


FIELD_TYPES = {
    "run": str, "folder": str, "gpus": int, "ram_gb": (int, float), "priority": int, "retries": int,
    "timeout_hours": (int, float), "upload_every_min": (int, float),
    "upload_ignore": list, "env": dict,
}


def parse_job(path, text):
    """Parse a job file. `path` is repo-relative, e.g. jobs/foo.toml. Raises JobError."""
    base = posixpath.basename(path)
    stem, ext = posixpath.splitext(base)
    if not NAME_RE.match(stem):
        raise JobError("job name must be 1-48 letters, digits, '.', '_' or '-'")
    if ext == ".toml":
        source = text
    else:  # scripts carry options in "# autodeploy: key = value" comments
        source = "\n".join(re.findall(r"^# autodeploy:(.*)$", text, re.M))
    try:
        raw = tomllib.loads(source)
    except tomllib.TOMLDecodeError as e:
        raise JobError(f"bad TOML: {e}")
    for key, value in raw.items():
        if key not in FIELD_TYPES:
            raise JobError(f"unknown option '{key}' (allowed: {', '.join(FIELD_TYPES)})")
        if not isinstance(value, FIELD_TYPES[key]) or isinstance(value, bool):
            raise JobError(f"option '{key}' has the wrong type")
        if isinstance(value, (int, float)) and value < 0 and key != "priority":
            raise JobError(f"option '{key}' cannot be negative")
    if ext == ".toml":
        if not raw.get("run", "").strip():
            raise JobError("missing 'run', the command to execute")
    else:
        if "run" in raw or "folder" in raw:
            raise JobError("'run' and 'folder' only work in .toml jobs")
        raw["run"] = f"uv run {base}" if ext == ".py" else f"bash {base}"
    if not all(isinstance(p, str) for p in raw.get("upload_ignore", [])):
        raise JobError("'upload_ignore' must be a list of strings")
    if not all(isinstance(v, (str, int, float)) for v in raw.get("env", {}).values()):
        raise JobError("'env' values must be strings or numbers")
    raw["env"] = {k: str(v) for k, v in raw.get("env", {}).items()}
    if "folder" in raw:
        folder = posixpath.normpath(posixpath.join(posixpath.dirname(path), raw["folder"]))
        if folder.startswith(("..", "/")) or folder in (".", posixpath.dirname(path)):
            raise JobError("'folder' must be a subfolder inside the repo")
        raw["folder"] = folder
    return Job(**raw)


def is_job_file(name):
    return name.endswith((".toml", ".py", ".sh")) and not name.startswith(("_", "."))


# --------------------------------------------------------------------------- git


class Repo:
    def __init__(self, url, path):
        self.url, self.path = url, path

    def git(self, *args, timeout=600):
        r = subprocess.run(["git", "-C", str(self.path), *args], capture_output=True, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f"git {args[0]}: {r.stderr.decode(errors='replace').strip()}")
        return r.stdout

    def fetch(self):
        if not (self.path / "HEAD").exists():
            self.path.mkdir(parents=True, exist_ok=True)
            self.git("init", "-q", "--bare")
        self.git("fetch", "-q", "--depth", "1", self.url, f"+refs/heads/{BRANCH}:refs/heads/live")

    def show(self, path):
        return self.git("show", f"live:{path}")

    def ls(self, path):
        """{name: (type, hash)} for a directory at the live commit."""
        out = {}
        for entry in self.git("ls-tree", "-z", "live", path + "/").decode().split("\0"):
            if entry:
                meta, name = entry.split("\t", 1)
                _, kind, sha = meta.split()
                out[posixpath.basename(name)] = (kind, sha)
        return out

    def scan(self):
        """{run_id: (name, path, Job | None, error | None)}"""
        jobs = {}
        for name, (kind, sha) in sorted(self.ls("jobs").items()):
            if kind != "blob" or not is_job_file(name):
                continue
            path, stem = f"jobs/{name}", posixpath.splitext(name)[0]
            job, error, content = None, None, sha + name
            try:
                job = parse_job(path, self.show(path).decode())
                if job.folder:
                    try:
                        tree = self.git("rev-parse", f"live:{job.folder}").decode().strip()
                        if self.git("cat-file", "-t", tree).strip() != b"tree":
                            raise RuntimeError
                    except RuntimeError:
                        content += "missing"
                        raise JobError(f"folder '{job.folder}' is not in the repo")
                    content += tree
            except (JobError, UnicodeDecodeError) as e:
                job, error = None, str(e)
            safe = re.sub(r"[^A-Za-z0-9._-]", "-", stem)[:48]
            run_id = f"{safe}-{hashlib.sha256(content.encode()).hexdigest()[:8]}"
            jobs[run_id] = (stem, path, job, error)
        return jobs

    def export(self, path, job, dest):
        """Write the job's files to dest: the folder's contents, or the single script."""
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        if job.folder:
            tar = self.git("archive", "--format=tar", f"live:{job.folder}")
            subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)
        elif not path.endswith(".toml"):
            (dest / posixpath.basename(path)).write_bytes(self.show(path))


# ---------------------------------------------------------------- Hugging Face


class Uploader:
    """All Hub writes go through one worker thread, so commits never race."""

    def __init__(self):
        self.pool = concurrent.futures.ThreadPoolExecutor(1)
        self.api = self.repo = None

    def connect(self):
        if self.repo:
            return
        from huggingface_hub import HfApi
        from huggingface_hub.utils import RepositoryNotFoundError
        api = HfApi()
        repo = RESULTS_REPO or f"{api.whoami()['name']}/autodeploy-runs"
        try:
            private = api.repo_info(repo).private
        except RepositoryNotFoundError:
            api.create_repo(repo, private=True)
            private = True
        if not private:
            raise RuntimeError(f"{repo} is public; refusing to upload logs and outputs to it")
        self.api, self.repo = api, repo
        log(f"results go to https://huggingface.co/{repo}")

    def commit(self, files, message):
        """files: {path_in_repo: Path | bytes}"""
        from huggingface_hub import CommitOperationAdd
        self.connect()
        ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=v if isinstance(v, bytes) else str(v))
               for k, v in files.items()]
        if ops:
            self.api.create_commit(self.repo, ops, commit_message=message)

    def restore_state(self):
        """state.json from a previous life of this server, or None if there is none."""
        from huggingface_hub.utils import EntryNotFoundError
        self.connect()
        try:
            return json.loads(Path(self.api.hf_hub_download(self.repo, "state.json")).read_text())
        except EntryNotFoundError:
            return None

    def upload_run(self, run_id, run_dir, ignore, final):
        """Upload new or changed files in out/. Mid-run, skip files still being written."""
        from fnmatch import fnmatch
        manifest = run_dir / "uploaded.json"
        seen = json.loads(manifest.read_text()) if manifest.exists() else {}
        files, stamps, out = {}, {}, run_dir / "out"
        for p in sorted(out.rglob("*")):
            rel = p.relative_to(out).as_posix()
            if p.is_symlink() or not p.is_file() or any(fnmatch(rel, pat) for pat in ignore):
                continue
            st = p.stat()
            stamp = [st.st_size, st.st_mtime_ns]
            if seen.get(rel) == stamp or (not final and time.time() - st.st_mtime < SETTLE_SECONDS):
                continue
            files[f"{run_id}/out/{rel}"], stamps[rel] = p, stamp
        if final and (run_dir / "log.txt").exists():
            files[f"{run_id}/log.txt"] = run_dir / "log.txt"
        if files:
            self.commit(files, f"{run_id}: {'final' if final else 'checkpoint'} upload")
            manifest.write_text(json.dumps({**seen, **stamps}))
            log(f"{run_id}: uploaded {len(files)} file(s)")


# ----------------------------------------------------------------------- agent


@dataclass
class Active:
    proc: subprocess.Popen
    job: Job
    gpus: list
    started: float
    last_upload: float
    ram_gb: float
    last_ram_check: float = 0
    stop_reason: str | None = None
    kill_at: float = 0


def count_gpus():
    if "AUTODEPLOY_GPUS" in os.environ:
        return int(os.environ["AUTODEPLOY_GPUS"])
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
        return sum(line.startswith("GPU ") for line in out.splitlines())
    except (OSError, subprocess.TimeoutExpired):
        return 0


def pids_of(run_id):
    """Every process started by a run, including ones that left its process group."""
    marker, pids = f"AUTODEPLOY_RUN_ID={run_id}".encode(), []
    for p in Path("/proc").iterdir():
        if p.name.isdigit() and int(p.name) != os.getpid():
            try:
                if marker in (p / "environ").read_bytes().split(b"\0"):
                    pids.append(int(p.name))
            except OSError:
                pass
    return pids


def ram_used_gb(run_id):
    """Private plus shared memory of a run. Pss splits shared pages, so DataLoader workers
    are not counted twice; file cache is left out because the kernel can reclaim it."""
    kb = 0
    for pid in pids_of(run_id):
        try:
            text = Path(f"/proc/{pid}/smaps_rollup").read_text()
        except OSError:
            continue
        kb += sum(int(n) for n in re.findall(r"^Pss_(?:Anon|Shmem):\s+(\d+)", text, re.M))
    return kb / 2**20  # GiB, like Podman and the kernel


def disk_used_gb(path):
    """du counts hard links once, which uv's cache is full of. It exits non-zero when files
    vanish while it runs, but still prints the total."""
    r = subprocess.run(["du", "-s", "--block-size=1", str(path)], capture_output=True, text=True, timeout=1800)
    return int(r.stdout.split()[0]) / 1e9


def kill_leftovers(run_id):
    for pid in pids_of(run_id):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


class Agent:
    def __init__(self):
        self.repo = Repo(REPO_URL, DATA / "repo.git")
        self.uploader = Uploader() if UPLOADS else None
        self.state_file = DATA / "state.json"
        self.runs = {}
        self.jobs = {}
        self.active = {}
        self.uploading = {}  # run_id -> Future
        self.sync_future = None
        self.disk_pool = concurrent.futures.ThreadPoolExecutor(1)  # du can take a while
        self.disk_future = None
        self.disk_used = None  # GB, None until first measured
        self.last_disk_check = float("-inf")
        self.total_gpus = count_gpus()
        self.last_poll = self.last_sync = self.last_push = float("-inf")
        self.pushed = None
        self.stopping = False
        self.booted = time.monotonic()

    # state

    def save(self):
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"runs": self.runs}, indent=1))
        tmp.replace(self.state_file)

    def load(self):
        if self.state_file.exists():
            self.runs = json.loads(self.state_file.read_text())["runs"]
        elif self.uploader:
            # A wiped volume must not rerun every job still listed in the repo.
            while not self.stopping:
                try:
                    old = self.uploader.restore_state()
                    self.runs = old["runs"] if old else {}
                    break
                except Exception as e:
                    log(f"cannot reach Hugging Face to check for earlier state, retrying: {e}")
                    time.sleep(min(60, POLL_SECONDS))
        for run_id, run in self.runs.items():
            if run["status"] == "running":  # the agent died while this ran
                run["crashes"] = run.get("crashes", 0) + 1
                if run["crashes"] >= MAX_CRASHES:
                    self.finish(run_id, "failed", error=f"runner died {MAX_CRASHES} times during this job")
                else:
                    run["status"] = "queued"
        if not self.stopping:
            self.save()

    def finish(self, run_id, status, **extra):
        run = self.runs[run_id]
        run.update(status=status, ended=time.time(), **extra)
        run["upload"] = "pending" if self.run_dir(run_id).exists() and self.uploader else "none"
        log(f"{run_id}: {status} {extra or ''}")
        self.save()

    def run_dir(self, run_id):
        return DATA / "runs" / run_id

    # polling

    def poll(self):
        try:
            self.repo.fetch()
            self.jobs = self.repo.scan()
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            log(f"poll failed, keeping current jobs: {e}")
            return
        for run_id, (name, path, job, error) in self.jobs.items():
            run = self.runs.get(run_id)
            if run is None or run["status"] == "cancelled":
                self.runs[run_id] = {"name": name, "status": "queued", "first_seen": time.time(),
                                     "attempt": 0, "failures": 0}
                log(f"{run_id}: queued")
                if error:
                    self.finish(run_id, "invalid", error=error)
        for run_id, run in self.runs.items():
            if run_id not in self.jobs:
                if run["status"] == "queued":
                    self.finish(run_id, "cancelled")
                elif run_id in self.active:
                    self.stop(run_id, "cancelled")
        self.save()

    # running

    def ram_for(self, job):
        """Reserved RAM: ram_gb, or by default an equal share per GPU with one share left over."""
        return job.ram_gb or round(RAM_CAP_GB / (self.total_gpus + 1) * job.gpus, 1) or min(8, RAM_CAP_GB / 8)

    def schedule(self):
        used = {g for a in self.active.values() for g in a.gpus}
        free_ram = RAM_CAP_GB - RAM_RESERVE_GB - sum(a.ram_gb for a in self.active.values())
        queued = [r for r, run in self.runs.items() if run["status"] == "queued" and r in self.jobs]
        if DISK_CAP_GB:
            if self.disk_used is None:
                return
            full = self.disk_used > DISK_HIGH_GB
            for run_id in queued:
                if full:
                    self.runs[run_id]["note"] = DISK_NOTE
                elif self.runs[run_id].get("note") == DISK_NOTE:
                    del self.runs[run_id]["note"]
            if full:
                return
        queued.sort(key=lambda r: (-self.jobs[r][2].priority, self.runs[r]["first_seen"], r))
        for run_id in queued:
            job = self.jobs[run_id][2]
            if job.gpus > self.total_gpus:
                self.runs[run_id]["note"] = f"needs {job.gpus} GPUs, server has {self.total_gpus}"
                continue
            ram = self.ram_for(job)
            if ram > RAM_CAP_GB - RAM_RESERVE_GB:
                self.runs[run_id]["note"] = f"needs {ram:g} GB RAM, jobs can use {RAM_CAP_GB - RAM_RESERVE_GB:g}"
                continue
            free = [g for g in range(self.total_gpus) if g not in used]
            if job.gpus > len(free) or ram > free_ram:
                break  # strict order, so a 2-GPU job is not starved by 1-GPU jobs
            if run_id in self.uploading:
                continue
            gpus = free[:job.gpus]
            used.update(gpus)
            free_ram -= ram
            try:
                self.start(run_id, job, gpus)
            except Exception as e:
                traceback.print_exc()
                self.finish(run_id, "failed", error=f"could not start: {e}")

    def start(self, run_id, job, gpus):
        run, d = self.runs[run_id], self.run_dir(run_id)
        (d / "out").mkdir(parents=True, exist_ok=True)
        self.repo.export(self.jobs[run_id][1], job, d / "code")
        run["attempt"] += 1
        env = {
            **os.environ,
            "WANDB_PROJECT": os.environ.get("WANDB_PROJECT") or "autodeploy",
            "WANDB_RUN_ID": run_id, "WANDB_NAME": run_id, "WANDB_RESUME": "allow",
            "WANDB_DIR": str(d),
            "HF_HOME": str(DATA / "hf"), "UV_CACHE_DIR": str(DATA / "uv"),
            "UV_PYTHON_INSTALL_DIR": str(DATA / "uv-python"),
            "PYTHONUNBUFFERED": "1",
            **job.env,
            "OUTPUT_DIR": str(d / "out"),
            "AUTODEPLOY_RUN_ID": run_id, "AUTODEPLOY_ATTEMPT": str(run["attempt"]),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)), "NUM_GPUS": str(len(gpus)),
            "RAM_GB": f"{self.ram_for(job):g}",
        }
        with open(d / "log.txt", "ab") as logf:
            logf.write(f"\n=== attempt {run['attempt']} on GPUs {gpus}: {job.run}\n".encode())
            logf.flush()
            proc = subprocess.Popen(["bash", "-c", OOM_FIRST, job.run], cwd=d / "code", env=env, stdout=logf,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        now = time.monotonic()
        self.active[run_id] = Active(proc, job, gpus, now, now, self.ram_for(job))
        run.pop("note", None)
        run.update(status="running", started=time.time(), gpus=gpus, ram_gb=self.ram_for(job), ignore=job.upload_ignore)
        self.save()
        log(f"{run_id}: started attempt {run['attempt']} on GPUs {gpus}")

    def stop(self, run_id, reason, grace=GRACE_SECONDS):
        a = self.active[run_id]
        if a.stop_reason:
            return
        log(f"{run_id}: stopping ({reason}), {grace:.0f}s to save a checkpoint")
        a.stop_reason, a.kill_at = reason, time.monotonic() + grace
        try:
            os.killpg(a.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    def supervise(self):
        now = time.monotonic()
        for run_id, a in list(self.active.items()):
            code = a.proc.poll()
            if code is None:
                if a.stop_reason and now > a.kill_at:
                    kill_leftovers(run_id)
                elif a.job.timeout_hours and now - a.started > a.job.timeout_hours * 3600:
                    self.stop(run_id, "timeout")
                elif now - a.last_ram_check >= RAM_CHECK_SECONDS:
                    a.last_ram_check = now
                    used, run = ram_used_gb(run_id), self.runs[run_id]
                    run["peak_ram_gb"] = round(max(used, run.get("peak_ram_gb", 0)), 1)
                    if used > a.ram_gb and not a.stop_reason:
                        run["error"] = f"used {used:.1f} GB RAM, limit is {a.ram_gb:g}; raise ram_gb"
                        self.stop(run_id, "ram", RAM_GRACE_SECONDS)
                continue
            kill_leftovers(run_id)
            del self.active[run_id]
            shutil.rmtree(self.run_dir(run_id) / "code", ignore_errors=True)
            run = self.runs[run_id]
            if a.stop_reason == "shutdown":
                run["status"] = "queued"
                self.save()
            elif a.stop_reason == "cancelled":
                self.finish(run_id, "cancelled", exit_code=code)
            elif a.stop_reason == "timeout":
                self.finish(run_id, "failed", exit_code=code, error="hit timeout_hours")
            elif a.stop_reason == "ram":
                self.finish(run_id, "failed", exit_code=code)  # a retry would do the same
            elif code == 0:
                self.finish(run_id, "done", exit_code=0)
            else:
                run["failures"] += 1
                if run["failures"] <= a.job.retries:
                    log(f"{run_id}: exit code {code}, retrying")
                    run.update(status="queued", exit_code=code)
                    self.save()
                else:
                    self.finish(run_id, "failed", exit_code=code)

    # uploading

    def submit_upload(self, run_id, ignore, final):
        self.uploading[run_id] = self.uploader.pool.submit(
            self.uploader.upload_run, run_id, self.run_dir(run_id), ignore, final)
        self.uploading[run_id].final = final

    def sync(self):
        if not self.uploader:
            return
        for run_id, fut in list(self.uploading.items()):
            if fut.done():
                del self.uploading[run_id]
                if fut.exception():
                    log(f"{run_id}: upload failed, will retry: {fut.exception()}")
                elif fut.final and self.runs[run_id].get("upload") == "pending":
                    self.runs[run_id]["upload"] = "done"
                    self.save()
        now = time.monotonic()
        for run_id, a in self.active.items():
            every = a.job.upload_every_min * 60
            if every and now - a.last_upload > every and run_id not in self.uploading:
                a.last_upload = now
                self.submit_upload(run_id, a.job.upload_ignore, False)
        if self.sync_future:
            if not self.sync_future.done():
                return
            if self.sync_future.exception():
                log(f"status upload failed, will retry: {self.sync_future.exception()}")
                self.last_push = float("-inf")
            self.sync_future = None
        statuses = self.statuses()
        if now - self.last_sync < SYNC_SECONDS and statuses == self.pushed:
            return
        self.last_sync = now
        for run_id, run in self.runs.items():
            if run.get("upload") == "pending" and run_id not in self.uploading:
                self.submit_upload(run_id, run.get("ignore", []), True)
        if statuses == self.pushed and not self.active and now - self.last_push < HEARTBEAT_SECONDS:
            return
        self.pushed, self.last_push = statuses, now
        files = {"state.json": json.dumps({
            "runs": self.runs, "heartbeat": time.time(), "gpus": self.total_gpus, "ram_gb": RAM_CAP_GB,
            "disk_free_gb": round(shutil.disk_usage(DATA).free / 1e9),
            "disk_gb": DISK_CAP_GB, "disk_used_gb": round(self.disk_used or 0, 1),
        }, indent=1).encode()}
        for run_id in self.active:
            with open(self.run_dir(run_id) / "log.txt", "rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - LOG_TAIL_BYTES))
                files[f"{run_id}/log.txt"] = f.read()
        self.sync_future = self.uploader.pool.submit(self.uploader.commit, files, "status")

    def statuses(self):
        return {r: (run["status"], run["attempt"], run.get("upload"), run.get("note")) for r, run in self.runs.items()}

    def clean(self):
        for run_id, run in self.runs.items():
            old = time.time() - run.get("ended", time.time()) > KEEP_DAYS * 86400
            if run["status"] in FINISHED and run.get("upload") == "done" and old:
                shutil.rmtree(self.run_dir(run_id), ignore_errors=True)

    def check_disk(self):
        if not DISK_CAP_GB:
            return
        now = time.monotonic()
        if self.disk_future is None:
            if now - self.last_disk_check >= DISK_CHECK_SECONDS:
                self.last_disk_check = now
                self.disk_future = self.disk_pool.submit(disk_used_gb, DATA)
            return
        if not self.disk_future.done():
            return
        future, self.disk_future = self.disk_future, None
        try:
            self.disk_used = future.result()
            if self.disk_used > DISK_HIGH_GB:
                self.free_disk()
        except Exception as e:  # must not block the queue or take the agent down
            log(f"disk check failed: {e}")
            self.disk_used = self.disk_used or 0

    def free_disk(self):
        """Delete what is uploaded or can be downloaded again, and nothing a job is using."""
        uploaded = [r for r, run in self.runs.items() if run["status"] in FINISHED and run.get("upload") == "done"
                    and r not in self.uploading and self.run_dir(r).exists()]
        for run_id in sorted(uploaded, key=lambda r: self.runs[r].get("ended", 0)):
            if self.disk_used <= DISK_HIGH_GB:
                return
            size = disk_used_gb(self.run_dir(run_id))
            shutil.rmtree(self.run_dir(run_id), ignore_errors=True)
            self.disk_used -= size
            log(f"{run_id}: deleted to free {size:.1f} GB, it is already uploaded")
        # Without this, caches alone could hold the queue forever.
        caches = [p for p in (DATA / "uv", DATA / "hf") if p.exists()]
        if self.disk_used > DISK_HIGH_GB and not self.active and caches:
            log("clearing the package and model caches to free disk space")
            for p in caches:
                shutil.rmtree(p, ignore_errors=True)
            self.last_disk_check = float("-inf")  # measure again now

    # self-update

    def update(self):
        """Adopt server/agent.py from the repo when idle. entrypoint.sh reverts it if it crashes."""
        if self.active or os.environ.get("AUTODEPLOY_SELF_UPDATE", "0") != "1":
            return False
        try:
            new = self.repo.show(AGENT_PATH)
        except (RuntimeError, subprocess.TimeoutExpired):
            return False
        d = DATA / "agent"
        rejected = d / "rejected.py"
        if new == Path(__file__).read_bytes() or (rejected.exists() and rejected.read_bytes() == new):
            return False
        d.mkdir(exist_ok=True)
        candidate = d / "candidate.py"
        candidate.write_bytes(new)
        if subprocess.run([sys.executable, str(candidate), "--self-check"], timeout=60).returncode:
            log("new agent version failed its self-check, ignoring it")
            candidate.replace(rejected)
            return False
        (d / "boots").unlink(missing_ok=True)
        candidate.replace(d / "current.py")
        log("adopted a new agent version, restarting")
        return True

    # main loop

    def main(self):
        DATA.mkdir(parents=True, exist_ok=True)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: setattr(self, "stopping", True))
        self.load()
        log(f"agent up: {self.total_gpus} GPU(s), {RAM_CAP_GB:g} GB RAM cap, polling every {POLL_SECONDS:.0f}s")
        while not self.stopping:
            polled = time.monotonic() - self.last_poll >= POLL_SECONDS
            if polled:
                self.last_poll = time.monotonic()
                self.poll()
                self.clean()
            self.supervise()
            self.check_disk()
            if polled and self.update():
                break
            self.schedule()
            self.sync()
            if time.monotonic() - self.booted > 120:
                (DATA / "agent" / "boots").unlink(missing_ok=True)
            time.sleep(TICK_SECONDS)
        for run_id in list(self.active):
            self.stop(run_id, "shutdown")
        while self.active:
            self.supervise()
            time.sleep(0.2)
        self.save()
        if self.uploader:
            self.uploader.pool.shutdown(wait=False, cancel_futures=True)
        log("agent stopped")
        sys.stdout.flush()
        os._exit(0)  # do not wait for a long upload; it resumes on the next start


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        sys.exit(0)
    if not REPO_URL:
        sys.exit("AUTODEPLOY_REPO is not set")
    Agent().main()
