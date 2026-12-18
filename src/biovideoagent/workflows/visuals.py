"""Generate and recover natural footage using approved keyframes."""
from subprocess import TimeoutExpired

import requests
from openai import APIError

from ..models.gateway import BudgetExhausted
from ..planning.style import MACRO
from ..rendering.plugins.wan_visual_engine import (
    WanError,
    compact_retry_needed,
    review_keyframe,
    wan_error_details,
)
from ..rendering.media import probe
from ..rendering.overlay_composer import encode_args, ffmpeg
from ..retrieval.textbook_figures import scoped_references
from ..state import digest
from .artifacts import load, save
from .repair_policy import NO_APPROVED_KEYFRAME


def continuity_keyframe(lesson, scene, folder):
    sid = scene["scene_id"]
    previous_id = scene.get("continuity_from_scene_id")
    previous = lesson.state.data["scenes"].get(previous_id, {})
    if (previous.get("passed") is not True or previous.get("render_mode") != "WAN_I2V"
        or not previous.get("raw")):
        return None, None
    raw = lesson.root / previous["raw"]
    asset = load(raw.parent / "video_asset.json", {})
    if raw.name != "wan_raw.mp4" or not raw.is_file() or asset.get("sha256") != digest(raw):
        return None, None
    target = folder / "continuity"
    target.mkdir(parents=True, exist_ok=True)
    key = target / "continuity_keyframe.png"
    report = target / "keyframe_review.json"
    if report.exists():
        return lesson.approved_keyframe(folder)
    budget = lesson.models.ledger
    if not (budget.remaining("qwen", sid, "keyframe_review")
            and budget.remaining("qwen", sid, "l1_review") >= 2):
        return None, None
    try:
        ffmpeg("-y", "-sseof", "-0.30", "-i", raw, "-an", "-c:v", "png",
               "-threads", "1", "-update", "1", key)
        refs = scoped_references(scene, lesson.morphology_report, lesson.root)
        morphology = scene["observable_contract"]["initial_state"]
        approval = review_keyframe(lesson.models, scene, {"entity_morphology": morphology}, key,
                                   **({"references": refs} if refs else {}))
        approval |= {"keyframe_source": "continuity_end_frame", "continuity_from_scene_id": previous_id,
                     "source_video_sha256": asset["sha256"]}
        save(report, approval)
        if approval["passed"]:
            spec = {"entity_morphology": morphology}
            save(target / "approved_spec.json", spec)
            lesson.register_entity_anchors(scene, spec, key, approval)
        lesson.state.event("continuity_keyframe", "PASS" if approval["passed"] else "FALLBACK", approval, sid)
    except PermissionError:
        raise
    except (ValueError, RuntimeError, OSError, APIError, requests.RequestException, TimeoutExpired) as error:
        lesson.state.event("continuity_keyframe", "FALLBACK", {"reason": str(error)[:400]}, sid)
        return None, None
    return (key, approval) if approval["passed"] else (None, None)


def wan_slots(lesson, provider, sid):
    ledger = lesson.models.ledger
    return min(ledger.remaining(provider, sid),
               max(0, ledger.remaining(provider) - lesson.future_generated_scenes))


def generate_visual(lesson, scene, facts, folder, before, repair=False):
    from ..agents.reviewer import media_metrics

    sid = scene["scene_id"]
    feedback = before.get("actionable_fix") if before else None
    budget = lesson.models.ledger
    key, approval = lesson.approved_keyframe(folder)
    if key:
        approved_spec = load(key.parent / "approved_spec.json")
        if approved_spec:
            lesson.register_entity_anchors(scene, approved_spec, key, approval)
    if key is None and repair and before:
        prior_folder = lesson.root / before["attempt"]
        prior_key, prior_review = lesson.approved_keyframe(prior_folder)
        if prior_key and not before.get("cut_feedback") and not lesson.needs_topology_revision(before):
            key, approval = prior_key, prior_review
    pending = any(folder.glob("i2v_*/wan_i2v_submission.json"))
    if not lesson.wan_slots("wan_i2v", sid) and not pending:
        if key:
            return lesson.fallback(sid, scene, folder, key, "I2V retries exhausted", approval=approval)
        raise BudgetExhausted("I2V quota exhausted and no approved image is available")
    if key is None and not repair:
        key, approval = lesson.continuity_keyframe(scene, folder)
    if key is None:
        for n in range(1, budget.scene_caps["wan_t2i"] + 1):
            image_dir = folder / f"t2i_{n}"
            old = load(image_dir / "keyframe_review.json")
            if old:
                feedback = old.get("actionable_fix")
                continue
            if load(image_dir / "rejected.json"):
                continue
            if not lesson.wan_slots("wan_t2i", sid) and not (image_dir / "wan_t2i_submission.json").exists():
                break
            if (not budget.remaining("qwen", sid, "keyframe_review")
                or not budget.remaining("qwen", sid, "l1_review")):
                raise BudgetExhausted("Keyframe and video review slots are required")
            spec = lesson.compiler.compile(image_dir, scene, facts, feedback, phase="initial")
            try:
                key = lesson.wan.keyframe(scene, spec, image_dir)
            except PermissionError:
                raise
            except (WanError, requests.RequestException, OSError) as error:
                rejected = load(image_dir / "rejected.json", {}) | {
                    "reason": str(error)[:500], **wan_error_details(error)}
                save(image_dir / "rejected.json", rejected)
                lesson.state.event("wan_t2i", "FAILED", rejected, sid)
                continue
            refs = scoped_references(scene, lesson.morphology_report, lesson.root)
            approval = review_keyframe(lesson.models, scene, spec, key, **({"references": refs} if refs else {}))
            approval["keyframe_source"] = "wan_t2i"
            save(image_dir / "keyframe_review.json", approval)
            lesson.state.event("keyframe_review", "PASS" if approval["passed"] else "REVISE", approval, sid)
            if approval["passed"]:
                save(image_dir / "approved_spec.json", spec)
                lesson.register_entity_anchors(scene, spec, key, approval)
                break
            feedback = approval.get("actionable_fix")
        if not approval or not approval.get("passed"):
            detail = str(feedback or "").removeprefix(NO_APPROVED_KEYFRAME).strip()
            if not lesson.wan_slots("wan_t2i", sid):
                lesson.state.event("wan_t2i", "BUDGET_SKIPPED", {"last_feedback": detail}, sid)
            raise ValueError(f"{NO_APPROVED_KEYFRAME} {detail}".rstrip())
    motion_scene = scene
    if scene.get("visual_scale") == MACRO:
        approved_spec = load(key.parent / "approved_spec.json", {})
        if approved_spec.get("entity_morphology"):
            motion_scene = scene | {"approved_initial_morphology": approved_spec["entity_morphology"]}
    spec = lesson.compiler.compile(folder, motion_scene, facts, before.get("actionable_fix") if before else None)
    strict = bool(before and compact_retry_needed(
        load(lesson.root / before["attempt"] / "i2v_1/rejected.json", {})))
    for n in range(1, (2 if repair else budget.scene_caps["wan_i2v"] + 1)):
        attempt = folder / f"i2v_{n}"
        rejected = load(attempt / "rejected.json")
        if rejected:
            strict |= compact_retry_needed(rejected)
            feedback = rejected.get("provider_message") or rejected["reason"]
            continue
        if not lesson.wan_slots("wan_i2v", sid) and not (attempt / "wan_i2v_submission.json").exists():
            break
        active = lesson.compiler.compile(attempt, motion_scene, facts, feedback) if n > 1 and feedback else spec
        try:
            lesson.state.event("wan_i2v", "REPAIR_SUBMISSION" if repair else "SUBMISSION",
                             {"feedback": feedback, "i2v_remaining": lesson.wan_slots("wan_i2v", sid),
                              "keyframe_sha256": digest(key), "keyframe_source": approval.get("keyframe_source", "wan_t2i")}, sid)
            candidate = lesson.wan.motion(scene, active, key, approval, attempt,
                                        **({"strict": True} if strict else {}))
            info, metrics = probe(candidate), media_metrics(candidate)
            if not (3.8 <= info["duration"] <= 5.2 and metrics["motion_score"] >= .00065
                    and not metrics["jump_times"]):
                raise ValueError("Wan candidate failed duration, motion or continuity: " + str(metrics))
            lesson.state.event("wan_i2v", "RENDERED", {"attempt": n, "metrics": metrics}, sid)
            return "WAN_I2V", candidate
        except PermissionError:
            raise
        except (ValueError, WanError, RuntimeError, OSError, requests.RequestException) as error:
            feedback = str(error)[:800]
            rejected = load(attempt / "rejected.json", {}) | {
                "reason": feedback, **wan_error_details(error)}
            save(attempt / "rejected.json", rejected)
            strict |= compact_retry_needed(rejected)
            feedback = rejected.get("provider_message") or feedback
            lesson.state.event("wan_i2v", "REJECTED", {"attempt": n, **rejected}, sid)
    if not lesson.wan_slots("wan_i2v", sid):
        return lesson.fallback(sid, scene, folder, key, feedback or "I2V retries exhausted", approval=approval)
    raise ValueError("I2V did not produce usable footage; eligible retry was not completed")


def needs_topology_revision(before):
    feedback = (before.get("actionable_fix") or "").casefold()
    return any(term in feedback for term in ("topology", "outside", "disconnected", "floating",
                                             "severed", "separated vessel", "not inside"))


def fallback(lesson, sid, scene, folder, key, reason, *, approval=None):
    if lesson.wan_slots("wan_i2v", sid):
        raise ValueError("Static downgrade requires exhausted I2V budget for this scene")
    folder.mkdir(parents=True, exist_ok=True)
    lesson.state.event("visual_fallback", "DEGRADED_STATIC",
                     {"reason": reason, "keyframe_sha256": digest(key), "keyframe_source": (approval or {}).get("keyframe_source", "wan_t2i")}, sid)
    movie = folder / "fallback_raw.mp4"
    ffmpeg("-y", "-loop", 1, "-framerate", 30, "-i", key, "-t", scene["duration"],
           *encode_args(), movie)
    return "DEGRADED_STATIC", movie


def approved_keyframe(folder):
    for item in [folder / "continuity/keyframe_review.json", *sorted(folder.glob("t2i_*/keyframe_review.json"))]:
        if not item.is_file():
            continue
        review = load(item)
        keyframe = item.with_name("continuity_keyframe.png" if item.parent.name == "continuity" else "keyframe.png")
        if (review.get("passed") is True and review.get("spatial_topology_pass") is True
            and keyframe.is_file() and review["keyframe_sha256"] == digest(keyframe)):
            return keyframe, review
    return None, None
