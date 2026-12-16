import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

CLI = Path(__file__).resolve().parents[2] / "scripts/review_lesson.py"


def run(root, *args, success=True):
    proc = subprocess.run([sys.executable, str(CLI), str(root), *args], capture_output=True,
                          text=True, encoding="utf-8")
    if success:
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)
    assert proc.returncode != 0
    return proc.stderr


def record(root, name="final.mp4", data=b"candidate", approved=True):
    (root / name).write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    result = {"release_approved": approved, "release_status": "VIDEO_APPROVED" if approved else "VIDEO_CANDIDATE",
              "video_path": name, "video_sha256": digest}
    (root / "result.json").write_text(json.dumps(result))
    return digest


@pytest.mark.parametrize(("decision", "note"), [("accept", ""), ("revise", "Revisit the arrow in scene 2.")])
def test_durable_decision(tmp_path, decision, note):
    digest = record(tmp_path)
    assert run(tmp_path)["status"] == "pending"
    options = ("--decision", decision, "--sha256", digest, "--note", note)
    assert run(tmp_path, *options)["status"] == decision
    assert run(tmp_path, *options) == run(tmp_path)
    assert "already recorded" in run(tmp_path, "--decision", "revise", "--sha256", digest,
                                     "--note", "Another decision", success=False)


def test_candidate_replaced(tmp_path):
    first = record(tmp_path)
    run(tmp_path)
    (tmp_path / "final.mp4").write_bytes(b"modified")
    assert "does not match" in run(tmp_path, success=False)
    second = record(tmp_path, data=b"new candidate")
    assert "reviewed video hash" in run(tmp_path, "--decision", "accept", "--sha256", first, success=False)
    assert run(tmp_path) == {"status": "pending", "sha256": second, "video": "final.mp4"}


def test_draft_and_unopened_candidate(tmp_path):
    record(tmp_path, approved=False)
    assert "automatic course checks" in run(tmp_path, success=False)
    digest = record(tmp_path)
    assert "Open this candidate" in run(tmp_path, "--decision", "accept", "--sha256", digest, success=False)
