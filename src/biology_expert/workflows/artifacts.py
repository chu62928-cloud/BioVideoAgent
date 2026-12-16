"""Persist run state and version bindings without discarding prior candidates."""
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

TERMINAL = {"TERMINAL_APPROVED", "TERMINAL_FAILED"}


def load(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as tmp:
        try:
            json.dump(value, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        except BaseException:
            tmp.close()
            Path(tmp.name).unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def advance_working(before, after, defect):
    """Require the observed target change and preserve every prior positive check."""
    previous = before.get("checks", {})
    current = after.get("checks", {})
    return (
        defect in previous and previous[defect] is False and current.get(defect) is True
        and all(current.get(check) is True for check, passed in previous.items() if passed is True)
    )


class RunState:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "checkpoint.json"
        self.data = {"state":"RESUMABLE","scenes":{}} | load(self.path,{})

    def event(self, name, status, observation, scene=None):
        row = {
            "time": time.time(), "tool_name": name, "domain_status": status,
            "observation": observation, "scene_id": scene,
        }
        with (self.root / "trajectory.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.data["latest"] = row
        save(self.path, self.data)

    def commit(self, scene_id, candidate):
        self.data["scenes"][scene_id] = candidate
        self.event("working_candidate", "COMMITTED", candidate, scene_id)

    def finish(self, result):
        save(self.root / "result.json", result)
        self.data["state"] = result["task_state"]
        self.event("run_state", result["task_state"], {"release_status": result["release_status"]})

