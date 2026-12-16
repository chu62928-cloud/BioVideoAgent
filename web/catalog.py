"""Shared read model for live jobs, archived lessons and byte-range playback."""
import io
import json
import re
import sqlite3
from pathlib import Path
from typing import NamedTuple

from .artifacts import read_json, read_result, sources, steps, task_info, verify_video
from .jobs import TERMINAL, timing

DEMO_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")
KEY = re.compile(r"[A-Za-z0-9._:-]{1,128}\Z")


def load_demos(path):
    if path is None:
        return {}
    path = path.resolve(strict=True)
    records = read_json(path)
    if not isinstance(records, list):
        raise ValueError("演示清单必须是 JSON 数组。")
    demos = {}
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("演示清单中的每条记录必须为对象。")
        job = item.get("id")
        title = item.get("title")
        directory = item.get("path")
        if (not isinstance(job, str) or not DEMO_ID.fullmatch(job) or job in demos
                or job == "sample" or re.fullmatch(r"[0-9a-f]{32}", job)
                or not isinstance(title, str) or not title.strip()
                or not isinstance(directory, str) or not directory):
            raise ValueError("演示需要唯一的 id、title 和 path。")
        demos[job] = ((path.parent / directory).resolve(), title.strip())
    return demos


def byte_range(value, length):
    if value is None:
        return None
    match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", value)
    if match is None or not any(match.groups()):
        raise ValueError("Invalid range")
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(int(last), length - 1) if last else length - 1
    else:
        start, end = max(0, length - int(last)), length - 1
    if start > end or start >= length:
        raise ValueError("Unsatisfiable range")
    return start, end


def list_runs(queue, manifest):
    demos = [{"id": name, "title": title, "job_state": "replay"} for name, (_, title) in manifest.items()]
    jobs = [{"id": row["id"], "title": json.loads(row["payload"])["request"], "job_state": row["state"]}
            for row in queue.list()] if queue else []
    return {"runs": jobs + demos}


class RunView(NamedTuple):
    root: Path
    title: str
    row: sqlite3.Row | None
    playable: bool
    result: dict


def lookup(queue, demos, job):
    row = queue.get(job) if queue else None
    if row is not None:
        root = queue.tasks / job
        title = json.loads(row["payload"])["request"]
    elif job in demos:
        root, title = demos[job]
    else:
        return None
    playable = row is None or row["state"] == "finished"
    result = read_result(root) if playable else {}
    return RunView(root, title, row, playable, result)


def describe(job, root, title, row, playable, result):
    video_status, digest = verify_video(root, result) if playable else ("waiting", None)
    trajectory, unrecognized = steps(root)
    payload = task_info(result) | {
        "id": job, "title": title, "job_state": row["state"] if row else "replay",
        "done": row is None or row["state"] in TERMINAL,
        "video_status": video_status, "video_available": video_status == "available",
        "video_url": "/video/" + job if video_status == "available" else None,
        "video_sha256": digest if video_status == "available" else None,
        "steps": trajectory, "unrecognized_steps": unrecognized, "sources": sources(root),
    }
    if row:
        payload.update(timing(row), attempts=row["attempts"], error=row["error"], exit_code=row["exit_code"])
    return payload


def video_content(root, result, range_header):
    with io.BytesIO() as snapshot:
        status, _ = verify_video(root, result, snapshot)
        if status != "available":
            return None
        content = snapshot.getvalue()
        headers = {"Accept-Ranges": "bytes"}
        try:
            part = byte_range(range_header, len(content))
        except ValueError:
            headers["Content-Range"] = f"bytes */{len(content)}"
            return b"", 416, headers
        if part is None:
            return content, 200, headers
        start, end = part
        headers["Content-Range"] = f"bytes {start}-{end}/{len(content)}"
        return content[start:end + 1], 206, headers
