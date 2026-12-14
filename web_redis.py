"""Redis schedules opaque IDs. The local SQLite ledger owns job state and payloads."""
import argparse
import hashlib
import logging
import os
import signal
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from web_queue import Executor, JobStore, connect, production_command

logger = logging.getLogger(__name__)


class RedisQueue(JobStore):
    def __init__(self, root, url):
        self.client = redis.Redis.from_url(
            url, decode_responses=True, socket_timeout=2, socket_connect_timeout=0.5,
            retry=Retry(NoBackoff(), 0),
        )
        super().__init__(root, shared=True)
        namespace = hashlib.sha256(str(self.root).encode()).hexdigest()[:24]
        self.ready = f"biovideo:{namespace}:ready"

    def close(self):
        self.client.close()
        super().close()

    def broker_available(self):
        try:
            return bool(self.client.ping())
        except redis.RedisError:
            return False

    def notify(self, job):
        row = self.get(job)
        try:
            if row["state"] == "queued":
                self.client.zadd(self.ready, {job: row["created_at"]}, nx=True)
            else:
                self.client.zrem(self.ready, job)
        except redis.RedisError:
            # The database commit succeeded. Backfill after reconnect, even if the API exits.
            logger.warning("Redis unavailable. Job %s retained in the durable ledger.", job)

    def reconcile(self, executor):
        # A supervising subprocess inherits the job lock until its renderers stop.
        # Recovery can proceed only after that lock is released.
        with closing(connect(self.path)) as db:
            active = db.execute("SELECT id FROM jobs WHERE state IN ('running','cancelling')").fetchall()
        for row in active:
            executor.run(row["id"], recovery_only=True)

        # Rebuild the ready set after a lost POST notification, an empty Redis
        # restart, or a worker exit between BZPOPMIN and the SQLite claim.
        with closing(connect(self.path)) as db:
            queued = db.execute("SELECT id,created_at FROM jobs WHERE state='queued'").fetchall()
        if queued:
            self.client.zadd(self.ready, {row["id"]: row["created_at"] for row in queued}, nx=True)


def run_worker(root, *, command=production_command):
    """Run a single independent CLI supervisor. Start N processes for N slots."""
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    with closing(RedisQueue(root, os.environ["BIOVIDEO_REDIS_URL"])) as queue:
        executor = Executor(queue, command, stopping)
        check_at = 0
        while not stopping.is_set():
            try:
                if time.monotonic() >= check_at:
                    queue.reconcile(executor)
                    check_at = time.monotonic() + 2
                delivery = queue.client.bzpopmin(queue.ready, timeout=1)
                if delivery:
                    executor.run(delivery[1])
            except (redis.RedisError, OSError, sqlite3.Error):
                logger.warning("Worker temporarily unavailable. Retrying in one second.")
                stopping.wait(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--enable-live", action="store_true", required=True)
    args = parser.parse_args()
    if not os.getenv("BIOVIDEO_REDIS_URL"):
        parser.error("Set BIOVIDEO_REDIS_URL before starting a worker.")
    run_worker(args.data_dir)


if __name__ == "__main__":
    main()
