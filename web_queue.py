"""Durable job ledger and supervised execution shared by local and Redis workers."""
import ctypes
import fcntl
import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import traceback
import time
import uuid
from contextlib import closing
from pathlib import Path
from statistics import median

from web_artifacts import read_json, read_result, release_status

HERE = Path(__file__).resolve().parent
TERMINAL = {"finished", "failed", "cancelled", "interrupted"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE,
    payload TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued',
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    exit_code INTEGER,
    error TEXT
)
"""


class IdempotencyConflict(ValueError):
    pass


def connect(path):
    db = sqlite3.connect(path, timeout=8)
    db.row_factory = sqlite3.Row
    return db


def production_command(root, payload, resume):
    args = [sys.executable, str(HERE / "generate_biology_video.py"), "--output", str(root)]
    if resume:
        return args + ["--resume"]
    return args + ["--request=" + payload["request"], "--duration", str(payload["duration"]),
                   "--backend", payload["backend"], "--budget", "30"]


def has_result(root):
    result = read_result(root)
    return release_status(result) is not None and type(result.get("release_approved")) is bool


def recoverable(root):
    """Leave uncertain provider calls for reconciliation in the original task."""
    if (root / "task.json").exists() and not isinstance(read_json(root / "task.json"), dict):
        return False
    path = root / "calls" / "model_calls.json"
    if path.exists():
        calls = read_json(path)
        if not isinstance(calls, list) or any(
            not isinstance(row, dict) or row.get("status") not in {"ok", "error", "verified"} for row in calls
        ):
            return False
    for submission in root.rglob("wan_*_submission.json"):
        record = read_json(submission)
        if not isinstance(record, dict) or not record.get("response"):
            return False
    path = root / "harness_state.sqlite"
    if path.exists():
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                if db.execute("SELECT 1 FROM tool_invocations WHERE status = 'PLANNED' LIMIT 1").fetchone():
                    return False
        except sqlite3.Error:
            return False
    return True


def finish(db, job, state, exit_code=None, error=None):
    db.execute(
        """UPDATE jobs SET state=CASE WHEN state='cancelling' THEN 'cancelled' ELSE ? END,
           finished_at=?, exit_code=?, error=CASE WHEN state='cancelling' THEN NULL ELSE ? END WHERE id=?""",
        (state, time.time(), exit_code, error, job),
    )


def signal_group(child, signum):
    try:
        os.killpg(child.pid, signum)
    except ProcessLookupError:
        pass


def stop_process_group(child):
    signal_group(child, signal.SIGTERM)
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        signal_group(child, signal.SIGKILL)
        child.wait()


def enable_subreaper():
    # Some rendering sandboxes start a separate session. Adopt them if the CLI exits first.
    set_child_subreaper = 36
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(set_child_subreaper, 1, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def stop_adopted_children():
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    deadline = time.monotonic() + 0.5
    while True:
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        signum = signal.SIGKILL if time.monotonic() >= deadline else signal.SIGTERM
        for raw_pid in children.read_text().split():
            try:
                os.kill(int(raw_pid), signum)
            except ProcessLookupError:
                pass
        time.sleep(0.02)


def execute(queue_path, job, parent_pid, command):
    """Supervise the CLI separately so abrupt server exit stops its process group."""
    stopping = threading.Event()

    def stop(_signum, _frame):
        stopping.set()

    signal.signal(signal.SIGTERM, stop)
    if os.getppid() != parent_pid:
        return
    enable_subreaper()
    with closing(connect(queue_path)) as db:
        if db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()["state"] == "cancelling":
            with db:
                finish(db, job, "cancelled")
            return
        child = subprocess.Popen(command, cwd=HERE, start_new_session=True)
        try:
            while child.poll() is None:
                row = db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()
                if row["state"] == "cancelling":
                    break
                if os.getppid() != parent_pid or stopping.wait(0.05):
                    return
        finally:
            if child.poll() is None:
                stop_process_group(child)
            stop_adopted_children()
        root = queue_path.parent / "tasks" / job
        complete = child.returncode == 0 and has_result(root)
        error = None if complete else ("RESULT_MISSING" if child.returncode == 0 else "PROCESS_FAILED")
        with db:
            finish(db, job, "finished" if complete else "failed", child.returncode, error)


class JobStore:
    def __init__(self, root, *, shared=False):
        self.root = root.resolve()
        self.tasks = self.root / "tasks"
        self.tasks.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "queue.sqlite"
        self.owner = (self.root / "worker.lock").open("a")
        try:
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(self.owner, mode | fcntl.LOCK_NB)
            with closing(connect(self.path)) as db, db:
                db.execute(SCHEMA)
        except BaseException:
            self.owner.close()
            raise

    def close(self):
        self.owner.close()

    def notify(self, job):
        raise NotImplementedError

    def submit(self, payload, key):
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with closing(connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT id,payload FROM jobs WHERE idempotency_key=?", (key,)).fetchone()
            if prior is not None:
                if prior["payload"] != encoded:
                    raise IdempotencyConflict("同一请求标识已用于其他参数。")
                return prior["id"], False
            job = uuid.uuid4().hex
            db.execute("INSERT INTO jobs (id,idempotency_key,payload,created_at) VALUES (?,?,?,?)",
                       (job, key, encoded, time.time()))
        self.notify(job)
        return job, True

    def get(self, job):
        with closing(connect(self.path)) as db:
            return db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()

    def list(self):
        with closing(connect(self.path)) as db:
            return db.execute("SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC").fetchall()

    def cancel(self, job):
        with closing(connect(self.path)) as db, db:
            changed = db.execute(
                """UPDATE jobs SET state=CASE WHEN state='queued' THEN 'cancelled' ELSE 'cancelling' END,
                   finished_at=CASE WHEN state='queued' THEN ? ELSE NULL END
                   WHERE id=? AND state IN ('queued', 'running')""", (time.time(), job)
            )
        if changed.rowcount:
            self.notify(job)
        return self.get(job)


class Queue(JobStore):
    def __init__(self, root, command=production_command):
        super().__init__(root)
        self.wake = threading.Event()
        self.stopping = threading.Event()
        self.executor = Executor(self, command, self.stopping)
        self.worker = threading.Thread(target=self._run, name="biovideo-worker")
        self.worker.start()

    def close(self):
        self.stopping.set()
        self.wake.set()
        self.worker.join()
        super().close()

    def notify(self, job):
        self.wake.set()

    def _run(self):
        while not self.stopping.is_set():
            try:
                self._advance()
            except (OSError, sqlite3.Error):
                traceback.print_exc()
            self.wake.wait(0.1)
            self.wake.clear()

    def _advance(self):
        with closing(connect(self.path)) as db:
            row = db.execute(
                """SELECT * FROM jobs WHERE state IN ('running','cancelling','queued')
                   ORDER BY state='queued', created_at, rowid LIMIT 1"""
            ).fetchone()
        if row is not None:
            self.executor.run(row["id"])


class Executor:
    """One at a time per worker. Every delivery rechecks state under the job lock."""

    def __init__(self, store, command, stopping):
        self.path = store.path
        self.tasks = store.tasks
        self.command = command
        self.stopping = stopping

    def run(self, job, *, recovery_only=False):
        # Treat a broker message only as an ID. Never run a command from Redis.
        if len(job) != 32 or any(c not in "0123456789abcdef" for c in job):
            return
        with closing(connect(self.path)) as db:
            if db.execute("SELECT 1 FROM jobs WHERE id=?", (job,)).fetchone() is None:
                return
            root = self.tasks / job
            root.mkdir(exist_ok=True)
            with (root / "web-execution.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return
                row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
                if row["state"] in TERMINAL or self.stopping.is_set():
                    return
                if row["state"] != "queued":
                    self._recover(db, row, root)
                    return
                if recovery_only:
                    return
                with db:
                    changed = db.execute(
                        """UPDATE jobs SET state='running', attempts=attempts+1,
                           started_at=COALESCE(started_at,?) WHERE id=? AND state='queued'""",
                        (time.time(), job),
                    ).rowcount
                if changed:
                    self._launch(db, row, root, lock)

    @staticmethod
    def _recover(db, row, root):
        with db:
            if row["state"] == "cancelling":
                finish(db, row["id"], "cancelled")
            elif has_result(root):
                finish(db, row["id"], "finished")
            elif row["attempts"] == 1 and recoverable(root):
                db.execute("UPDATE jobs SET state='queued' WHERE id=? AND state='running'", (row["id"],))
                # A concurrent cancellation takes precedence over retry.
                db.execute("UPDATE jobs SET state='cancelled', finished_at=? WHERE id=? AND state='cancelling'",
                           (time.time(), row["id"]))
            else:
                finish(db, row["id"], "interrupted", error="RECOVERY_REQUIRED")

    def _launch(self, db, row, root, lock):
        job = row["id"]
        try:
            cli = self.command(root, json.loads(row["payload"]), (root / "task.json").is_file())
            worker = [sys.executable, str(Path(__file__).resolve()), str(self.path), job, str(os.getpid()), *cli]
            with (root / "console.log").open("ab") as log:
                child = subprocess.Popen(worker, stdout=log, stderr=subprocess.STDOUT,
                                         pass_fds=(lock.fileno(),))
        except (OSError, ValueError):
            with db:
                finish(db, job, "failed", error="START_FAILED")
            return
        while child.poll() is None:
            if self.stopping.wait(0.05):
                child.terminate()
                child.wait()
                return


def timing(row):
    start = row["started_at"]
    finish_at = row["finished_at"]
    return {
        "queue_seconds": round(start - row["created_at"], 3) if start is not None else None,
        "total_seconds": round(finish_at - row["created_at"], 3) if finish_at is not None else None,
    }


def metrics(rows):
    completed = [timing(row) for row in rows if row["state"] in TERMINAL]
    result = {"completed_jobs": len(completed)}
    for key in ("queue_seconds", "total_seconds"):
        values = sorted(item[key] for item in completed if item[key] is not None)
        result[key] = {"count": len(values)}
        result[key]["p50"] = round(median(values), 3) if values else None
        result[key]["p95"] = values[math.ceil(len(values) * 0.95) - 1] if values else None
    return result


if __name__ == "__main__":
    queue_path, job_id, pid, *command = sys.argv[1:]
    execute(Path(queue_path), job_id, int(pid), command)
