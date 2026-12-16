import json
from pathlib import Path
import subprocess
import sys

import pytest

from biology_expert.state import digest
from biology_expert.workflows.artifacts import save, load
from scripts.review_lesson import prepare_revision, review


def referred(root):
    film = root/"harness_assembly/UNVERIFIED_DRAFT.mp4"
    film.parent.mkdir(parents=True)
    film.write_bytes(b"controlled-referral")
    identity = {"video_sha256": digest(film), "review_input_sha256": "f"*64}
    report = identity | {"teacher_review_required": True, "motion": identity,
                         "comparison": identity | {"verdict": "TEACHER_REVIEW", "findings": ["check order"]},
                         "verdict": "UNMEASURED"}
    save(root/"blind_fidelity_report.json", report | {"report_sha256": digest(report)})
    save(root/"result.json", {"release_approved": False})
    save(root/"task.json", {"request": "Show a response", "engine": "v6", "audience": "grades 10-12",
                            "language": "en", "backend": "auto", "workflow": "agent", "duration": 15,
                            "require_mixed": False, "budget": 75, "render_strategy": "auto"})
    return film


def test_referral_never_publishes_and_tampering_fails(tmp_path):
    film = referred(tmp_path)
    with pytest.raises(ValueError):
        review(tmp_path)
    assert review(tmp_path, dispute=True)["status"] == "pending"
    assert review(tmp_path, "accept", digest(film), dispute=True)["status"] == "accept"
    assert not load(tmp_path/"result.json")["release_approved"]
    film.write_bytes(b"other")
    with pytest.raises(ValueError, match="matching disputed"):
        review(tmp_path, dispute=True)


def test_revision_has_separate_state_and_legal_cli_resume(tmp_path):
    root, new = tmp_path/"run", tmp_path/"new"
    film = referred(root)
    review(root, dispute=True)
    r = review(root, "revise", digest(film), "Check timing", dispute=True)
    prepare_revision(root, new, r)
    assert load(new/"revision_source.json")["parent_video_sha256"] == digest(film)
    assert not (new/"result.json").exists()
    assert "Check timing" not in load(root/"task.json")["request"]
    cli = Path(__file__).resolve().parents[2]/"generate_biology_video.py"
    out = subprocess.check_output([sys.executable, str(cli), "--output", str(new), "--resume", "--dry-run"])
    assert "Check timing" in json.loads(out)["request"]
    assert not json.loads(out)["external_video_submission"]
    with pytest.raises(FileExistsError):
        prepare_revision(root, new, r)
