"""Repair cuts and assemble an approved sequence."""
import json

from ..agents.reviewer import contact_sheet
from ..planning.guidance import GENERATIVE
from ..rendering.media import probe
from ..rendering.overlay_composer import encode_args, ffmpeg
from ..state import digest
from .artifacts import load, save
from .cut_revision import revise_cut_plan
from .video_continuity import observed_indicator, review_cuts


def repair_cuts(lesson, scenes, facts, blueprint, video, media):
    # A candidate must pass scene review, resolve its cut, and preserve every
    # previously passed cut before it can replace the working scene.
    for index, scene in enumerate(scenes[1:]):
        report = load(lesson.root / media["continuity"]["report"])
        if len(report["cuts"]) <= index:
            continue
        cut = report["cuts"][index]
        if cut["status"] != "REVISE":
            continue
        sid = scene["scene_id"]
        baseline = lesson.state.data["scenes"][sid]
        review = cut.get("review", {})
        feedback = {"frame_evidence": cut.get("evidence", []), "source_report": media["continuity"]["report"],
                    "previous_render": lesson.prior_cut_state(scene), "cut": cut["scenes"], "checks": review.get("checks"), "fix": review.get("fix"),
                    "instrument": cut.get("indicator_reset"), "contract": cut.get("context")}
        folder = lesson.root / "scenes" / sid / ("cut_repair_" + digest(feedback)[:16])
        budget = lesson.models.ledger
        if not budget.remaining("qwen", sid, "l1_review") or not budget.remaining("deepseek"):
            continue
        save(folder / "cut_feedback.json", feedback)
        before = baseline | {"cut_feedback": feedback, "actionable_fix": json.dumps(feedback, ensure_ascii=False),
                             "defect_category": "MOTION"}
        prepared = lesson.with_entity_anchors(scene | {"visual_morphology_reference": blueprint})
        try:
            trial_scenes = list(scenes)
            plan_binding = None
            cue = (review.get("checks") or {}).get("transition_cue", {})
            if cue.get("status") == "FAIL":
                board = lesson.active_storyboard(load(lesson.root / "storyboard.json"))
                proposed = revise_cut_plan(board, sid, feedback, facts, lesson.task, lesson.ask)
                path = folder / "proposed_storyboard.json"
                save(path, proposed)
                if proposed["review"]["decision"] != "PASS":
                    lesson.state.event("cut_plan_revision", "REVISE", proposed["review"], sid)
                    continue
                trial_scenes = proposed["scenes"]
                scene = trial_scenes[index + 1]
                prepared = lesson.with_entity_anchors(scene | {"visual_morphology_reference": blueprint})
                plan_binding = {"file": lesson.relative(path), "sha256": digest(proposed),
                                "parent_sha256": digest(board)}
            after = lesson.evaluate(prepared, facts, folder, before,
                                  "visual_spec" if scene["modality_route"] == GENERATIVE else "manim")
            if not after.get("passed") or after.get("video_sha256") == baseline["video_sha256"]:
                continue
            assembly = folder / "assembly"
            _, info = lesson.stitch(trial_scenes, replacements={sid: after}, assembly=assembly)
            new = load(lesson.root / info["continuity"]["report"])
            if (new.get("error") or any(row["status"] == "UNMEASURED" for row in new["cuts"])
                or len(new["cuts"]) != len(report["cuts"]) or new["cuts"][index]["status"] != "PASS"
                or any(a["status"] == "PASS" and b["status"] != "PASS"
                       for a, b in zip(report["cuts"], new["cuts"]))):
                lesson.state.event("cut_repair", "ROLLED_BACK", {"cut": index, "report": info["continuity"]}, sid)
                continue
            if plan_binding:
                history = list(baseline.get("plan_revision_history", []))
                if baseline.get("approved_cut_revision"):
                    history.append(baseline["approved_cut_revision"])
                after = after | {"approved_cut_revision": plan_binding, "plan_revision_history": history}
                scenes[:] = trial_scenes
            elif baseline.get("approved_cut_revision"):
                after = after | {k: baseline[k] for k in ("approved_cut_revision", "plan_revision_history") if k in baseline}
            lesson.state.commit(sid, after)
            video, media = lesson.stitch(scenes)
            if media["continuity"]["passed"]:
                break
        except Exception as error:
            lesson.state.event("cut_repair", "FAILED", {"reason": str(error)[:600]}, sid)
    return video, media


def stitch(lesson, scenes, *, replacements=None, assembly=None):
    destination = assembly or lesson.root
    destination.mkdir(parents=True, exist_ok=True)
    storyboard = load(lesson.root / "storyboard.json")
    expected_duration = lesson.task["duration"]
    if storyboard is not None:
        expected_duration = sum(scene["duration"] for scene in storyboard["scenes"])
        if storyboard.get("total_duration", expected_duration) != expected_duration:
            raise ValueError("Frozen storyboard total_duration differs from its scene durations")
    working = lesson.state.data["scenes"] | (replacements or {})
    candidates = [working.get(scene["scene_id"], {}) for scene in scenes]
    clips, missing = [], []
    for scene, candidate in zip(scenes, candidates):
        if candidate.get("video") and lesson.valid_artifact(candidate, "video", "video_sha256"):
            clips.append(lesson.root / candidate["video"])
        else:
            missing.append(scene["scene_id"])
            clips.append(lesson.missing_scene_card(scene))
    approved = not missing and all(item.get("passed") and item.get("l0", {}).get("passed") is True
                                   and item.get("l1", {}).get("verdict") == "PASS" for item in candidates)
    target = destination / "UNVERIFIED_DRAFT.mp4"
    inputs = [part for clip in clips for part in ("-i", clip)]
    streams = "".join(f"[{index}:v]" for index in range(len(clips)))
    ffmpeg("-y", *inputs, "-filter_complex", f"{streams}concat=n={len(clips)}:v=1:a=0[out]",
           "-map", "[out]", *encode_args(), target)
    info = probe(target)
    if (info["width"], info["height"], info["fps"]) != (1280, 720, "30/1") or (
        abs(info["duration"] - expected_duration) > .12
    ):
        raise ValueError("Final video dimensions, frame rate or duration differ from the plan")
    frames = []
    for scene in scenes:
        for part in (.25, .75):
            at = scene["start"] + scene["duration"]*part
            frames.append((target, at, f"{scene['scene_id']} | {at:.2f} s"))
    contact_sheet(frames, destination / "final_video_overview.jpg", columns=len(scenes))
    lesson.state.event("stitch", "DECODED", info | {"sha256": digest(target),
                                                 "expected_duration": expected_duration,
                                                 "placeholder_scenes": missing})
    if approved:
        folder = destination / "continuity" / digest(target)
        markers = [(observed_indicator(item, lesson.root, True), observed_indicator(item, lesson.root, False))
                   for item in candidates]
        report = review_cuts(target, scenes, clips, folder, lesson.models, indicators=markers)
        info["continuity"] = {"passed": report["passed"], "report": lesson.relative(folder / "report.json")}
        lesson.state.event("cut_continuity", "PASS" if report["passed"] else "REVISE", info["continuity"])
        if report["passed"] and assembly is None:
            from .production import review_lesson_fidelity

            fidelity = review_lesson_fidelity(lesson, load(lesson.root / "fact_sheet.json", {}), target, scenes=scenes)
            info["blind_fidelity"] = fidelity
            if fidelity["verdict"] == "PASS":
                approved_path = destination / "final_video.mp4"
                target.replace(approved_path)
                target = approved_path
    if missing:
        save(lesson.root / "draft_assembly.json", {"placeholder_scenes": missing})
    return target, info


def missing_scene_card(lesson, scene):
    folder = lesson.root / "draft_cards" / scene["scene_id"]
    folder.mkdir(parents=True, exist_ok=True)
    duration = scene["duration"]
    base = folder / "neutral_plate.mp4"
    ffmpeg("-y", "-f", "lavfi", "-i", f"color=0x080d15:s=1280x720:r=30:d={duration}",
           *encode_args(), base)
    message = ("待审核分镜，画面缺失" if lesson.task.get("language", "").startswith("zh")
               else "Unverified draft: scene footage unavailable.")
    card = {"duration": duration, "title": scene["title"],
            "captions": [{"start": 0, "end": duration, "text": message}]}
    movie, layout = lesson.overlay.compose(card, base, duration, folder)
    save(folder / "layout.json", layout)
    if movie is None:
        raise ValueError("Missing-scene draft card cannot fit its safe zones")
    return movie
