"""Opt-in local comparison: python -m pytest -s tests/web/benchmark_web.py."""
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from urllib.error import URLError

from tests.web.test_web_demo import fake_runner, http, serve, submit, wait_for
from tests.web.test_web_api import broker, port, worker


@contextmanager
def frontend(root, url):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        api_port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{api_port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "web.api", "--enable-live", "--port", str(api_port),
         "--data-dir", str(root)],
        env={**os.environ, "BIOVIDEO_REDIS_URL": url},
        cwd=Path(__file__).resolve().parents[2], stdout=subprocess.DEVNULL,
    )
    try:
        def ready():
            assert proc.poll() is None
            try:
                return http(base, "/config")[2]["live"]
            except URLError:
                return False
        wait_for(ready)
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=8)


def batch(base):
    started = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(lambda i: submit(base, f"task-{i}", f"id-{i}"), range(16)))
    assert all(code == 201 for code, _, _ in replies)
    ids = {data["id"] for _, _, data in replies}
    assert len(ids) == 16
    peak = 0

    def done():
        nonlocal peak
        jobs = http(base, "/runs")[2]["runs"]
        peak = max(peak, sum(row["job_state"] == "running" for row in jobs))
        return len(jobs) == 16 and all(row["job_state"] == "finished" for row in jobs)

    wait_for(done, timeout=60)
    elapsed = time.perf_counter() - started
    assert all(http(base, "/status/" + job)[2]["attempts"] == 1 for job in ids)
    return {"batch_seconds": round(elapsed, 3), "peak": peak, **http(base, "/metrics")[2]}


def test_compare(tmp_path, port, fake_runner):
    def command(root, payload, resume):
        return [sys.executable, str(fake_runner), str(root), payload["request"],
                "resume" if resume else "fresh"]

    arms = ["legacy", "redis_1", "redis_2"]
    samples = {key: [] for key in arms}
    with broker(tmp_path, port) as url:
        for repeat in range(3):
            for key in arms[repeat:] + arms[:repeat]:
                root = tmp_path / f"{key}-{repeat}"
                with ExitStack() as stack:
                    if key == "legacy":
                        base = stack.enter_context(serve(data_dir=root, command=command))
                    else:
                        base = stack.enter_context(frontend(root, url))
                        for _ in range(int(key[-1])):
                            stack.enter_context(worker(root, url, fake_runner))
                        time.sleep(0.6)
                    result = batch(base)
                    assert result["completed_jobs"] == 16
                    assert result["peak"] == (2 if key == "redis_2" else 1)
                    samples[key].append(result)
                    print(key, repeat, result, flush=True)
    report = {"parallel_clients": 8, "tasks_per_batch": 16, "simulated_sleep_s": 0.18,
              "external_api_calls": 0, "samples": samples,
              "median_batch_seconds": {k: median(row["batch_seconds"] for row in v)
                                       for k, v in samples.items()}}
    dest = Path(os.getenv("BIOVIDEO_QUEUE_REPORT", str(tmp_path / "benchmark.json")))
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(report["median_batch_seconds"])
