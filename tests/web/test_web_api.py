"""Public HTTP and worker integration with a private Redis and controlled CLI."""
import os
import shutil
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

redis = pytest.importorskip("redis")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from tests.web.test_web_demo import fake_runner, replay, wait_for
from web.api import create_app

HOST = "http://127.0.0.1:8765"


def test_replay_and_download_respect_release_and_digest(replay):
    _, manifest, video, result = replay
    with TestClient(create_app(manifest=manifest), base_url=HOST) as api:
        assert api.get("/config").json() == {"live": False, "demo_count": 1}
        assert api.get("/").status_code == 200
        assert api.get("/runs").json()["runs"][0]["id"] == "case"
        assert api.get("/status/case").json()["video_sha256"] == result["video_sha256"]
        assert api.head("/video/case").headers["content-length"] == str(video.stat().st_size)
        part = api.get("/video/case", headers={"Range": "bytes=2-6"})
        assert part.status_code == 206 and part.content == video.read_bytes()[2:7]
        assert api.get("/video/case", headers={"Range": "bytes=999-"}).status_code == 416
        assert api.get("/runs", headers={"Host": "elsewhere"}).status_code == 403
        assert api.post("/runs", headers={"Origin": HOST}, json={}).status_code == 403
        video.write_bytes(b"tampered")
        assert api.get("/video/case").status_code == 404
        assert api.get("/status/case").json()["video_status"] == "hash_mismatch"


@contextmanager
def broker(directory, port):
    """An isolated non-persistent Redis; never use the developer's configured instance."""
    if not shutil.which("redis-server"):
        pytest.skip("redis-server not in PATH")
    server = subprocess.Popen(
        ["redis-server", "--bind", "127.0.0.1", "--port", str(port), "--dir", str(directory),
         "--appendonly", "no", "--save", ""],
        stdout=subprocess.DEVNULL, cwd=directory,
    )
    url = f"redis://127.0.0.1:{port}/0"
    try:
        def ready():
            assert server.poll() is None
            try:
                with redis.Redis.from_url(url, socket_connect_timeout=0.2) as client:
                    return client.ping()
            except redis.ConnectionError:
                return False
        wait_for(ready)
        yield url
    finally:
        server.terminate()
        server.wait(timeout=8)


@pytest.fixture
def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def post(api, topic, key):
    return api.post("/runs", json={"request": topic, "duration": 15, "backend": "auto"},
                    headers={"Origin": HOST, "Idempotency-Key": key})


def live(directory, url):
    return TestClient(create_app(data_dir=directory, redis_url=url), base_url=HOST)


def test_submit_before_workers_start_is_durable_and_idempotent(tmp_path, port):
    with broker(tmp_path, port) as url, live(tmp_path, url) as api:
        with ThreadPoolExecutor(8) as pool:
            replies = list(pool.map(lambda _: post(api, "example", "k"), range(12)))
        assert sorted(r.status_code for r in replies) == [200] * 11 + [201]
        job, = {r.json()["id"] for r in replies}
        assert post(api, "other", "k").status_code == 409
        assert api.get("/status/" + job).json()["job_state"] == "queued"
        assert api.post("/runs", json={}).status_code == 403
        assert api.post("/runs", json={}, headers={"Origin": HOST}).status_code == 400
        assert post(api, "x" * 8192, "big").status_code == 400
        assert api.post(f"/runs/{job}/cancel", headers={"Origin": HOST}).json()["job_state"] == "cancelled"
        assert api.get("/video/" + job).status_code == 404
        assert api.get("/metrics").json()["completed_jobs"] == 1


@contextmanager
def worker(directory, url, runner):
    script = """
import sys
from pathlib import Path
from web.worker import run_worker
def command(root, payload, resume):
    return [sys.executable, sys.argv[2], str(root), payload["request"], "resume" if resume else "fresh"]
run_worker(Path(sys.argv[1]), command=command)
"""
    proc = subprocess.Popen([sys.executable, "-B", "-c", script, str(directory), str(runner)],
                            cwd=Path(__file__).resolve().parents[2],
                            env={**os.environ, "BIOVIDEO_REDIS_URL": url})
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=8)


def status(api, job, state):
    data = api.get("/status/" + job).json()
    return data if data["job_state"] == state else None


def test_two_workers_cancel_independently_and_free_one_slot(tmp_path, port, fake_runner):
    with broker(tmp_path, port) as url, live(tmp_path, url) as api,\
            worker(tmp_path, url, fake_runner), worker(tmp_path, url, fake_runner):
        a, b = [post(api, "blocked", key).json()["id"] for key in ("first", "second")]
        for job in (a, b):
            wait_for((tmp_path / "tasks" / job / "detached.pid").exists, timeout=6)
            assert status(api, job, "running")["attempts"] == 1
        c = post(api, "short", "third").json()["id"]
        assert status(api, c, "queued")
        assert api.post(f"/runs/{a}/cancel", headers={"Origin": HOST}).is_success
        wait_for(lambda: status(api, a, "cancelled"))
        assert wait_for(lambda: status(api, c, "finished"))["attempts"] == 1
        assert status(api, b, "running")
        assert api.get("/video/" + c).status_code == 404
        assert api.post(f"/runs/{b}/cancel", headers={"Origin": HOST}).is_success
        wait_for(lambda: status(api, b, "cancelled"))
        assert api.post("/runs/missing/cancel", headers={"Origin": HOST}).status_code == 404


@pytest.mark.parametrize("topic,expected", [("blocked", "finished"), ("uncertain", "interrupted")])
def test_worker_crash_resumes_only_with_confirmed_receipts(tmp_path, port, fake_runner, topic, expected):
    with broker(tmp_path, port) as url, live(tmp_path, url) as api:
        with worker(tmp_path, url, fake_runner) as first:
            job = post(api, topic, "checkpoint").json()["id"]
            task = tmp_path / "tasks" / job
            marker = "detached.pid" if topic == "blocked" else "calls/model_calls.json"
            wait_for((task / marker).exists)
            first.kill()
            first.wait(timeout=5)
        with worker(tmp_path, url, fake_runner):
            state = wait_for(lambda: status(api, job, expected), timeout=9)
            assert post(api, topic, "checkpoint").json()["id"] == job
            if expected == "interrupted":
                assert state["error"] == "RECOVERY_REQUIRED" and state["attempts"] == 1
            else:
                assert state["attempts"] == 2
                assert not Path("/proc", (task / "detached.pid").read_text()).exists()
            assert api.get("/video/" + job).status_code == 404


def test_lost_broker_backfills_queued_and_offline_submissions(tmp_path, port, fake_runner):
    with broker(tmp_path, port) as url, live(tmp_path, url) as api:
        job = post(api, "before", "a").json()["id"]
    # No Redis persistence. The API must keep accepting durable jobs while it is down.
    with live(tmp_path, url) as api:
        offline = post(api, "offline", "b").json()["id"]
        assert status(api, offline, "queued")
        assert post(api, "offline", "b").json()["id"] == offline
        with broker(tmp_path, port), worker(tmp_path, url, fake_runner):
            for item in (job, offline):
                assert wait_for(lambda: status(api, item, "finished"), timeout=6)["attempts"] == 1
            assert api.get("/metrics").json()["completed_jobs"] == 2


def test_no_mixed_queue_modes_and_broker_visibility(tmp_path, port):
    from web.jobs import Queue
    url = f"redis://127.0.0.1:{port}/0"
    with live(tmp_path, url) as api:
        with pytest.raises(BlockingIOError):
            Queue(tmp_path)
        assert api.get("/metrics").json()["broker_available"] is False
        job = post(api, "offline", "off").json()["id"]
        assert api.get("/metrics").json()["queued_jobs"] == 1
        with broker(tmp_path, port):
            assert api.get("/metrics").json()["broker_available"] is True
        assert api.post(f"/runs/{job}/cancel", headers={"Origin": HOST}).is_success
        assert api.get("/metrics").json()["queued_jobs"] == 0


def test_frontend_restart_keeps_running_job_and_serves_approved_video(tmp_path, port, fake_runner):
    # The stub writes a controlled artifact at the public producer boundary.
    fake_runner.write_text("""import hashlib, json, sys, time
from pathlib import Path
task = Path(sys.argv[1])
(task / "task.json").write_text("{}")
time.sleep(3.0)
video = task / "lesson.mp4"
video.write_bytes(b"controlled movie")
(task / "result.json").write_text(json.dumps({
    "release_status": "VIDEO_APPROVED", "release_approved": True,
    "video_path": video.name, "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest()
}))
""")
    with broker(tmp_path, port) as url, worker(tmp_path, url, fake_runner), worker(tmp_path, url, fake_runner):
        with live(tmp_path, url) as api:
            job = post(api, "movie", "stable").json()["id"]
            wait_for(lambda: status(api, job, "running"))
            assert api.get("/video/" + job).status_code == 404
        with live(tmp_path, url) as api:
            assert post(api, "movie", "stable").json()["id"] == job
            info = wait_for(lambda: status(api, job, "finished"))
            assert info["attempts"] == 1
            assert api.get(info["video_url"]).content == b"controlled movie"
            assert api.get("/metrics").json()["running_jobs"] == 0
