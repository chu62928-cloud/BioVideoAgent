"""Local HTTP and Redis fixtures for regression tests and opt-in queue measurements."""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from web.demo import create_server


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


@contextmanager
def broker(directory, port):
    """An isolated non-persistent Redis; never use the developer's configured instance."""
    redis = pytest.importorskip("redis")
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
