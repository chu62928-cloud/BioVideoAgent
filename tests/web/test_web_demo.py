import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from web.demo import create_server
from web.jobs import recoverable


def put(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@contextmanager
def serve(manifest=None, data_dir=None, command=None):
    kwargs = {"command": command} if command else {}
    server = create_server("127.0.0.1", 0, data_dir, manifest, **kwargs)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        if server.queue:
            server.queue.close()
        server.server_close()


def http(base, path, payload=None, headers=None, method=None):
    headers = dict(headers or {})
    if payload is not None:
        headers.setdefault("Content-Type", "application/json")
    req = Request(base + path, data=json.dumps(payload).encode() if payload is not None else None,
                  headers=headers, method=method)
    try:
        response = urlopen(req, timeout=8)
    except HTTPError as error:
        response = error
    with response:
        content = response.read()
        if response.headers.get_content_type() == "application/json":
            content = json.loads(content)
        return response.status, response.headers, content


@pytest.fixture
def replay(tmp_path):
    task = tmp_path / "case"
    task.mkdir()
    manifest = tmp_path / "demo.json"
    put(manifest, [{"id": "case", "title": "课堂样例", "path": "case"}])
    video = task / "assets" / "lesson.mp4"
    video.parent.mkdir()
    video.write_bytes(b"controlled mp4 byte sequence")
    result = {"release_status": "VIDEO_APPROVED", "release_approved": True,
              "video_path": str(video), "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest()}
    put(task / "result.json", result)
    return task, manifest, video, result


def test_default_demo_runs_without_queue():
    with serve() as base:
        assert http(base, "/config")[2] == {"live": False, "demo_count": 0}
        code, headers, body = http(base, "/sample.gif")
        assert code == 200 and headers.get_content_type() == "image/gif" and body.startswith(b"GIF")
        assert http(base, "/runs")[2] == {"runs": []}


@pytest.mark.parametrize("unconfirmed", ["harness", "wan"])
def test_recovery_blocks_unconfirmed_submission_receipts(tmp_path, unconfirmed):
    if unconfirmed == "harness":
        with sqlite3.connect(tmp_path / "harness_state.sqlite") as db:
            db.execute("CREATE TABLE tool_invocations(status)")
            db.execute("INSERT INTO tool_invocations VALUES ('PLANNED')")
    else:
        put(tmp_path / "wan_i2v_submission.json", {"call_id": "test"})
    assert not recoverable(tmp_path)


def test_status_reads_all_three_trace_shapes(replay):
    task, manifest, video, result = replay
    rows = [
        {"tool_name": "source", "time": 1700000000, "domain_status": "COMPLETED", "observation": {"reason": "教材"}},
        {"tool": "render", "status": "REVISE", "scene_id": "scene_01"},
        {"review": "PASS", "scene_id": "scene_01"},
        {"tool_name": "reconcile_scene_contract", "observation": {"reason": "readable"}},
        {"tool_name": "inspect", "observation": None},
        {"different_shape": "ignore"}, ["skip"],
    ]
    (task / "trajectory.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n{", encoding="utf-8")
    put(task / "evidence.json", ["malformed", {"url": "javascript:alert(1)"},
         {"url": "https://example.org/textbook", "title": "教材"}, {"url": "https://example.org/textbook"}])
    with serve(manifest) as base:
        code, _, data = http(base, "/status/case")
        assert code == 200 and data["done"] and data["job_state"] == "replay"
        assert data["video_available"] and data["video_sha256"] == result["video_sha256"]
        assert [(row["tool"], row["status"]) for row in data["steps"]] == [
            ("source", "COMPLETED"), ("render", "REVISE"), ("request_l1_review", "PASS"),
            ("reconcile_scene_contract", None), ("inspect", None),
        ]
        assert data["unrecognized_steps"] == 3
        assert data["steps"][0]["time"] == 1700000000 and data["steps"][0]["reason"] == "教材"
        assert data["steps"][2]["kind"] == "review" and data["steps"][2]["scene"] == "scene_01"
        assert data["sources"] == [{"url": "https://example.org/textbook", "title": "教材"}]
        assert str(task) not in json.dumps(data)
        assert http(base, "/video/case")[2] == video.read_bytes()
        code, headers, body = http(base, "/video/case", headers={"Range": "bytes=1-4"})
        assert code == 206 and body == video.read_bytes()[1:5]
        assert headers["Content-Range"] == f"bytes 1-4/{video.stat().st_size}"
        code, headers, body = http(base, "/video/case", method="HEAD", headers={"Range": "bytes=-5"})
        assert code == 206 and headers["Content-Length"] == "5" and body == b""
        assert http(base, "/video/case", headers={"Range": "bytes=9999-"})[0] == 416
        assert http(base, "/runs", payload={}, headers={"Origin": base})[0] == 403
        assert http(base, "/status/case", headers={"Host": "other.example"})[0] == 403
    assert not (task / "teacher_review.sqlite").exists()


def test_legacy_release_aliases_and_relative_nested_path(replay):
    task, manifest, video, result = replay
    put(task / "result.json", {"status": result["release_status"], "release_approved": True,
        "video": str(video.relative_to(task)), "sha256": result["video_sha256"]})
    with serve(manifest) as base:
        assert http(base, "/status/case")[2]["video_available"]
        assert http(base, "/video/case")[2] == video.read_bytes()


@pytest.mark.parametrize("fault,reason", [
    ("unapproved", "unapproved"), ("approval_absent", "unapproved"), ("status_unapproved", "unapproved"),
    ("missing_hash", "binding_missing"), ("tampered", "hash_mismatch"), ("missing_video", "file_missing"),
    ("missing_result", "record_missing"), ("bad_result", "record_missing"), ("escape_absolute", "invalid_path"),
    ("escape_relative", "invalid_path"), ("escape_symlink", "invalid_path"), ("invalid_database", "teacher_unavailable"),
])
def test_unavailable_videos_are_withheld(replay, fault, reason):
    task, manifest, video, result = replay
    outside = task.parent / "outside.mp4"
    outside.write_bytes(video.read_bytes())
    if fault == "unapproved":
        result["release_approved"] = False
    elif fault == "approval_absent":
        del result["release_approved"]
    elif fault == "status_unapproved":
        result["release_status"] = "RESUMABLE"
    elif fault == "missing_hash":
        del result["video_sha256"]
    elif fault == "tampered":
        video.write_bytes(b"changed")
    elif fault == "missing_video":
        video.unlink()
    elif fault == "escape_absolute":
        result["video_path"] = str(outside)
    elif fault == "escape_relative":
        result["video_path"] = "../outside.mp4"
    elif fault == "escape_symlink":
        link = task / "link.mp4"
        link.symlink_to(outside)
        result["video_path"] = "link.mp4"
    elif fault == "invalid_database":
        (task / "teacher_review.sqlite").write_bytes(b"not an SQLite file")
    put(task / "result.json", result)
    if fault == "missing_result":
        (task / "result.json").unlink()
    if fault == "bad_result":
        (task / "result.json").write_text("{", encoding="utf-8")
    with serve(manifest) as base:
        data = http(base, "/status/case")[2]
        assert data["video_status"] == reason and data["video_url"] is None and not data["video_available"]
        assert http(base, "/video/case")[0] == 404


def test_teacher_decisions_checked_without_change(replay):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    from scripts.review_lesson import review

    task, manifest, video, result = replay
    digest = result["video_sha256"]
    assert review(task)["status"] == "pending"
    with serve(manifest) as base:
        assert http(base, "/video/case")[2] == video.read_bytes()
        assert review(task, "revise", digest, "补充人工复核意见")["status"] == "revise"
        database = task / "teacher_review.sqlite"
        before = database.read_bytes()
        assert http(base, "/status/case")[2]["video_status"] == "teacher_revise"
        assert http(base, "/video/case")[0] == 404
        assert database.read_bytes() == before
        replacement = b"approved replacement content"
        video.write_bytes(replacement)
        put(task / "result.json", result | {"video_sha256": hashlib.sha256(replacement).hexdigest()})
        assert http(base, "/video/case")[2] == replacement


@pytest.fixture
def fake_runner(tmp_path):
    runner = tmp_path / "fake_runner.py"
    runner.write_text(
        """
import json, subprocess, sys, time
from pathlib import Path

root, task, resume = sys.argv[1:]
root = Path(root)
with (root / 'test-executions.log').open('a') as out:
    out.write(resume + '\\n')
(root / 'task.json').write_text('{}')
if task == 'blocked' and resume == 'fresh':
    detached = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'], start_new_session=True)
    (root / 'detached.pid').write_text(str(detached.pid))
if task == 'uncertain':
    (root / 'calls').mkdir(exist_ok=True)
    (root / 'calls' / 'model_calls.json').write_text('[{"status":"pending"}]')
time.sleep(15 if task in {'blocked','uncertain'} and resume == 'fresh' else 0.18)
result = {"release_status": "RESUMABLE", "release_approved": False}
(root / 'result.json').write_text(json.dumps(result))
""", encoding="utf-8",
    )
    return runner


def submit(base, topic, key=None):
    headers = {"Origin": base}
    if key:
        headers["Idempotency-Key"] = key
    return http(base, "/runs", {"request": topic, "duration": 15, "backend": "manim"}, headers)


def wait_for(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(0.025)
    pytest.fail("expected state did not arrive")


def get_state(base, job, state):
    value = http(base, "/status/" + job)[2]
    return value if value["job_state"] == state else None


def test_parallel_submission_retries_one_job_and_cancels_two(tmp_path, fake_runner):
    directory = tmp_path / "queue"

    def command(root, payload, resume):
        return [sys.executable, str(fake_runner), str(root), payload["request"], "resume" if resume else "fresh"]

    with serve(data_dir=directory, command=command) as base:
        with ThreadPoolExecutor(max_workers=8) as pool:
            duplicates = list(pool.map(lambda _: submit(base, "blocked", "same-key"), range(12)))
        assert sorted(code for code, _, _ in duplicates) == [200] * 11 + [201]
        jobs = {data["id"] for _, _, data in duplicates}
        assert len(jobs) == 1
        active = jobs.pop()
        detached = directory / "tasks" / active / "detached.pid"
        wait_for(detached.exists)
        detached_pid = int(detached.read_text())
        assert submit(base, "different", "same-key")[0] == 409
        queued = submit(base, "second")[2]["id"]
        assert get_state(base, queued, "queued")
        assert http(base, "/runs/" + queued + "/cancel", method="POST")[0] == 403
        assert http(base, "/runs/" + queued + "/cancel", headers={"Origin": base}, method="POST")[2]["job_state"] == "cancelled"
        assert http(base, "/runs/" + active + "/cancel", headers={"Origin": base}, method="POST")[2]["job_state"] in {"cancelling", "cancelled"}
        wait_for(lambda: get_state(base, active, "cancelled"))
        assert http(base, "/video/" + active)[0] == 404
        wait_for(lambda: not Path(f"/proc/{detached_pid}").exists())
        assert not (directory / "tasks" / queued / "test-executions.log").exists()
        assert (directory / "tasks" / active / "test-executions.log").read_text() == "fresh\n"
        assert http(base, "/metrics")[2]["completed_jobs"] == 2


def launch_service(tmp_path, fake_runner, directory):
    launch = tmp_path / "launch.py"
    launch.write_text(
        """
import signal
import sys
from pathlib import Path
from web.demo import create_server

# A background test runner can inherit SIGINT ignored from its launching shell.
signal.signal(signal.SIGINT, signal.default_int_handler)
runner, data = map(Path, sys.argv[1:])
def command(root, payload, resume):
    return [sys.executable, str(runner), str(root), payload["request"], "resume" if resume else "fresh"]
server = create_server('127.0.0.1', 0, data, command=command)
print(server.server_port, flush=True)
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    server.queue.close()
    server.server_close()
""", encoding="utf-8",
    )
    repo = Path(__file__).resolve().parents[2]
    proc = subprocess.Popen([sys.executable, str(launch), str(fake_runner), str(directory)],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                            env=os.environ | {"PYTHONPATH": str(repo)})
    try:
        port = int(proc.stdout.readline())
    except ValueError:
        proc.kill()
        proc.wait(timeout=5)
        raise
    finally:
        proc.stdout.close()
    return proc, f"http://127.0.0.1:{port}"


@pytest.mark.parametrize("topic,outcome", [("blocked", "finished"), ("uncertain", "interrupted")])
def test_abrupt_restart_retains_queue_and_reuses_safe_checkpoint(tmp_path, fake_runner, topic, outcome):
    directory = tmp_path / "restart"
    first, base = launch_service(tmp_path, fake_runner, directory)
    second = None
    try:
        active = submit(base, topic, "original")[2]["id"]
        task_root = directory / "tasks" / active
        wait_for(lambda: (task_root / "task.json").exists())
        if outcome == "interrupted":
            wait_for(lambda: (task_root / "calls" / "model_calls.json").exists())
        queued = submit(base, "next", "persisted")[2]["id"]
        assert get_state(base, queued, "queued")
        first.kill()
        first.wait(timeout=5)
        second, base = launch_service(tmp_path, fake_runner, directory)
        assert submit(base, topic, "original")[2]["id"] == active
        assert submit(base, "next", "persisted")[2]["id"] == queued
        active_status = wait_for(lambda: get_state(base, active, outcome))
        queued_status = wait_for(lambda: get_state(base, queued, "finished"))
        assert queued_status["attempts"] == 1
        assert queued_status["queue_seconds"] > 0 and queued_status["total_seconds"] >= queued_status["queue_seconds"]
        if outcome == "finished":
            assert active_status["attempts"] == 2
            assert (task_root / "test-executions.log").read_text().splitlines() == ["fresh", "resume"]
        else:
            assert active_status["attempts"] == 1 and active_status["error"] == "RECOVERY_REQUIRED"
            assert (task_root / "test-executions.log").read_text().splitlines() == ["fresh"]
        assert http(base, "/video/" + active)[0] == 404
    finally:
        for proc in (first, second):
            if proc and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=8)
