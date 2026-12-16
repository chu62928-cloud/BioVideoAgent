"""Bind a verified event to a frozen claim and carry its frames into shot review."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from ..state import digest
from ..workflows.artifacts import load, save


def bind_event(root, audit, claim_id, video):
    facts = load(root / "fact_sheet.json")
    if not facts or not facts.get("verified"):
        raise ValueError("Freeze the fact sheet before importing an event")
    claim = next((c for c in facts["claims"] if c["id"] == claim_id), None)
    if claim is None:
        raise ValueError(f"Unknown frozen claim {claim_id}")
    result = load(audit / "result.json")
    passes = result.get("passes", [])
    if (result.get("status") != "located" or [p["stage"] for p in passes] != ["coarse", "fine"]
            or not all(p.get("identity", {}).get("confirmed") is True for p in passes)
            or result["video_sha256"] != digest(video)):
        raise ValueError("Expected a located event with verified identity and matching source video")
    evidence = result["evidence"]
    if len(evidence) != 3 or passes[-1]["match"] != evidence:
        raise ValueError("Expected three verified event frames")
    times = [r["seek_seconds"] for r in evidence]
    if not all(math.isfinite(t) for t in times) or not 0 <= times[0] < times[1] < times[2]:
        raise ValueError("Invalid playback times")
    header = {"claim_id": claim_id, "claim_sha256": digest(claim), "event": result["event"],
              "source": result["source"], "video_sha256": result["video_sha256"], "seconds": times}
    parent = root / "evidence" / "verified_events"
    parent.mkdir(parents=True, exist_ok=True)
    key = digest([header, [row["sha256"] for row in evidence]])
    folder = parent / key
    if not folder.exists() and any((root / name).exists() for name in ("storyboard.json", "result.json")):
        raise ValueError("Import new event evidence into a task before planning")
    with TemporaryDirectory(dir=parent) as scratch:
        stage = Path(scratch) / key
        stage.mkdir()
        frames = []
        for i, row in enumerate(evidence):
            if type(row["frame"]) is not int:
                raise ValueError("Invalid frame index")
            frame = stage / f"{i}.jpg"
            frame.write_bytes((audit / "fine" / f"frame-{row['frame']}.jpg").read_bytes())
            if digest(frame) != row["sha256"]:
                raise ValueError("Event frame hash mismatch")
            frames.append({"file": str((folder / frame.name).relative_to(root)), "sha256": row["sha256"]})
        save(stage / "reference.json", header | {"frames": frames})
        try:
            stage.rename(folder)
        except OSError:
            if load(folder / "reference.json") != header | {"frames": frames}:
                raise
            verify_package(root, folder / "reference.json")
    return folder


def verify_package(root, path):
    row = load(path)
    frames = row["frames"]
    header = {key: value for key, value in row.items() if key != "frames"}
    if len(frames) != 3 or digest([header, [f["sha256"] for f in frames]]) != path.parent.name:
        raise ValueError("Bound event manifest changed")
    for i, frame in enumerate(frames):
        expected = path.parent / f"{i}.jpg"
        if root / frame["file"] != expected or digest(expected) != frame["sha256"]:
            raise ValueError("Bound event frame changed")
    return row


def attach_events(scene, events):
    matching = [r for r in events if r["claim_id"] in scene["observable_contract"]["claim_ids"]]
    return scene | {"verified_events": matching} if matching else scene


def verified_events(root, facts):
    claims = {c["id"]: digest(c) for c in facts["claims"]}
    events = []
    for path in sorted((root / "evidence/verified_events").glob("*/reference.json")):
        row = verify_package(root, path)
        if claims.get(row["claim_id"]) == row["claim_sha256"]:
            events.append(row)
    return events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task", "audit", "video"):
        parser.add_argument(name, type=Path)
    parser.add_argument("claim_id")
    args = parser.parse_args()
    import fcntl
    with (args.task / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(bind_event(args.task, args.audit, args.claim_id, args.video))
