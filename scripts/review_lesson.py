"""Record a decision for one exact movie and optionally prepare a separate revision."""
import argparse
import hashlib
import json
from pathlib import Path
from typing import TypedDict

from filelock import FileLock
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class Review(TypedDict, total=False):
    video: str
    sha256: str
    decision: str
    note: str


def teacher_review(state: Review):
    answer = interrupt({"video": state["video"], "sha256": state["sha256"]})
    return {"decision": answer["decision"], "note": answer["note"]}


def candidate(root):
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    # The V6.6.1 handoff stores the same bindings under shorter field names.
    status = result.get("release_status", result.get("status"))
    if result.get("release_approved") is not True or status != "VIDEO_APPROVED":
        raise ValueError("This video has not passed the automatic course checks.")
    name = result.get("video_path", result.get("video"))
    if not isinstance(name, str) or not name:
        raise ValueError("The task has no video path.")
    video = (root / name).resolve()
    if not video.is_relative_to(root) or not video.is_file():
        raise ValueError("Expected a video file inside the task directory.")
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != result.get("video_sha256", result.get("sha256")):
        raise ValueError("The video does not match the hash in result.json.")
    return {"video": video.relative_to(root).as_posix(), "sha256": digest}


def disputed_candidate(root):
    """Restrict the review-only path to a current two-stage referral and its exact movie."""
    report = json.loads((root / "blind_fidelity_report.json").read_text(encoding="utf-8"))
    comparison = report.get("comparison", {})
    video_sha = report.get("video_sha256")
    bound = json.dumps({k: v for k, v in report.items() if k != "report_sha256"},
                       sort_keys=True, ensure_ascii=False).encode()
    if (report.get("teacher_review_required") is not True or report.get("verdict") != "UNMEASURED" or
            comparison.get("verdict") != "TEACHER_REVIEW" or not comparison.get("findings") or
            not report.get("review_input_sha256") or not video_sha or
            hashlib.sha256(bound).hexdigest() != report.get("report_sha256") or
            any(stage.get("video_sha256") != video_sha or
                stage.get("review_input_sha256") != report["review_input_sha256"]
                for stage in (report.get("motion", {}), comparison))):
        raise ValueError("An intact referral for this movie is required.")
    for name in ("harness_assembly/UNVERIFIED_DRAFT.mp4", "UNVERIFIED_DRAFT.mp4"):
        path = (root / name).resolve()
        if path.is_relative_to(root) and path.is_file():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == video_sha:
                    return {"video": name, "sha256": video_sha}
    raise ValueError("No matching disputed movie inside this task.")


def prepare_revision(root, destination, result):
    """Never edit the reviewed task or reuse its approvals for a new lesson."""
    if result.get("status") != "revise" or not result.get("note", "").strip():
        raise ValueError("Record a revise decision first.")
    root, destination = root.resolve(), destination.resolve()
    if destination.is_relative_to(root):
        raise ValueError("Use a new directory outside the reviewed task.")
    task = json.loads((root / "task.json").read_text(encoding="utf-8"))
    if task.get("engine") != "v6" or not task.get("request"):
        raise ValueError("Expected an evidence-driven teaching task.")
    request = task["request"]
    task["request"] = (request + "\nTeacher feedback to address within the original teaching scope: " +
                       result["note"].strip() + "\nVerify the feedback against sources. It is not evidence.")
    destination.mkdir(parents=True, exist_ok=False)
    # Write the task last. A partially written handoff cannot trigger a model request.
    for name, data in (("revision_source.json", {"request": request, "parent_video_sha256": result["sha256"],
                                                "teacher_note": result["note"]}), ("task.json", task)):
        (destination / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return str(destination)


def review(root, decision=None, expected=None, note="", *, dispute=False):
    root = root.resolve(strict=True)
    if decision not in (None, "accept", "revise") or (decision == "revise" and not note.strip()):
        raise ValueError("Choose accept or provide a reason for revise.")
    with FileLock(root / ".teacher-review.lock", timeout=10):
        artifact = disputed_candidate(root) if dispute else candidate(root)
        if decision and expected != artifact["sha256"]:
            raise ValueError("The decision must identify the reviewed video hash.")
        graph = StateGraph(Review)
        graph.add_node("teacher", teacher_review)
        graph.add_edge(START, "teacher")
        graph.add_edge("teacher", END)
        with SqliteSaver.from_conn_string(str(root / "teacher_review.sqlite")) as saver:
            app = graph.compile(checkpointer=saver)
            config = {"configurable": {"thread_id": artifact["sha256"]}}
            state = app.get_state(config)
            if not state.values:
                if decision:
                    raise ValueError("Open this candidate for review before submitting a decision.")
                app.invoke(artifact, config)
            elif decision and state.next:
                app.invoke(Command(resume={"decision": decision, "note": note}), config)
            elif decision and (decision, note) != (state.values["decision"], state.values["note"]):
                raise ValueError("A different decision was already recorded for this video.")
            values = app.get_state(config).values
            return dict(values, status=values.get("decision", "pending"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--decision", choices=["accept", "revise"])
    parser.add_argument("--sha256")
    parser.add_argument("--note", default="")
    parser.add_argument("--dispute", action="store_true", help="Open a science referral without publishing it")
    parser.add_argument("--prepare-revision", type=Path, help="Prepare a separate task from recorded feedback")
    args = parser.parse_args()
    try:
        result = review(args.run, args.decision, args.sha256, args.note, dispute=args.dispute)
        if args.prepare_revision:
            result["revision_dir"] = prepare_revision(args.run, args.prepare_revision, result)
        print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
