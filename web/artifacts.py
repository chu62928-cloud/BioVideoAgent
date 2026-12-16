"""Read task artifacts and enforce the same content binding for status and playback."""
import hashlib
import json
import math
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return default


def read_result(root):
    result = read_json(root / "result.json")
    return result if isinstance(result, dict) else {}


def string(value):
    return value if isinstance(value, str) and value else None


def release_status(result):
    return string(result.get("release_status", result.get("status")))


def task_info(result):
    failure = result.get("failure")
    if isinstance(failure, dict):
        failure = {field: string(failure.get(field)) for field in ("stage", "reason")}
    else:
        failure = None
    return {"release_status": release_status(result), "task_state": string(result.get("task_state")),
            "failure": failure}


def steps(root):
    rows = []
    unrecognized = 0
    try:
        with (root / "trajectory.jsonl").open(encoding="utf-8", errors="replace") as trace:
            for line in trace:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    unrecognized += 1
                    continue
                if not isinstance(row, dict):
                    unrecognized += 1
                    continue
                verdict = string(row.get("review"))
                tool = string(row.get("tool_name")) or string(row.get("tool"))
                if not tool and not verdict:
                    unrecognized += 1
                    continue
                observation = row.get("observation")
                reason = string(observation.get("reason")) if isinstance(observation, dict) else None
                timestamp = row.get("time")
                if type(timestamp) not in (int, float) or abs(timestamp) > 8.64e12 or not math.isfinite(timestamp):
                    timestamp = None
                rows.append({
                    "kind": "review" if verdict else "action", "time": timestamp,
                    "tool": tool or "request_l1_review", "scene": string(row.get("scene_id")),
                    "status": string(row.get("domain_status")) or string(row.get("status")) or verdict,
                    "execution_status": string(row.get("execution_status")),
                    "reason": reason or string(row.get("reason")),
                })
    except OSError:
        pass
    return rows, unrecognized


def sources(root):
    evidence = read_json(root / "evidence.json")
    if not isinstance(evidence, list):
        return []
    seen = {}
    for item in evidence:
        url = string(item.get("url")) if isinstance(item, dict) else None
        if not url:
            continue
        try:
            parsed = urlsplit(url)
            if parsed.scheme in ("http", "https") and parsed.hostname and not parsed.username:
                seen.setdefault(url, string(item.get("title")) or parsed.hostname)
        except ValueError:
            continue
    return [{"url": url, "title": title} for url, title in seen.items()]


def teacher_decision(root, digest):
    path = root / "teacher_review.sqlite"
    if not path.exists() and not path.is_symlink():
        return "unreviewed"
    if not path.resolve().is_relative_to(root):
        return "unavailable"
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
            saver = SqliteSaver(db)
            # Read an existing checkpoint without running the adapter's schema setup.
            saver.is_setup = True
            record = saver.get_tuple({"configurable": {"thread_id": digest}})
        if record is None:
            return "unreviewed"
        decision = record.checkpoint["channel_values"].get("decision")
        writes = [value for _, channel, value in record.pending_writes if channel == "decision"]
        if decision == "revise" or "revise" in writes:
            return "revise"
        return "accept" if decision == "accept" else "pending"
    except (ImportError, LookupError, OSError, RuntimeError, TypeError, ValueError, sqlite3.Error):
        return "unavailable"


def open_inside(root, relative):
    """Open a regular file through the verified directory without following links."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    parent = os.open(root, flags)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise OSError("Expected a regular video file")
        return os.fdopen(fd, "rb")
    finally:
        os.close(parent)


def verify_video(root, result, snapshot=None):
    if not result:
        return "record_missing", None
    if result.get("release_approved") is not True or release_status(result) != "VIDEO_APPROVED":
        return "unapproved", None
    name = string(result.get("video_path", result.get("video")))
    expected = string(result.get("video_sha256", result.get("sha256")))
    if not name or not expected:
        return "binding_missing", None
    root = root.resolve()
    try:
        path = (root / name).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return "file_missing", None
    if path.suffix.lower() != ".mp4" or not path.is_relative_to(root):
        return "invalid_path", None
    try:
        sha = hashlib.sha256()
        with open_inside(root, path.relative_to(root)) as handle:
            while chunk := handle.read(1024 * 1024):
                sha.update(chunk)
                if snapshot is not None:
                    snapshot.write(chunk)
    except OSError:
        return "file_missing", None
    if sha.hexdigest() != expected:
        return "hash_mismatch", None
    teacher = teacher_decision(root, expected)
    if teacher == "revise":
        return "teacher_revise", expected
    if teacher == "unavailable":
        return "teacher_unavailable", expected
    if snapshot is not None:
        snapshot.seek(0)
    return "available", expected
