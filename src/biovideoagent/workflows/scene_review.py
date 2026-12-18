"""Measure, review and repair one rendered scene."""
import json
from subprocess import TimeoutExpired

import requests
from openai import APIError

from ..agents.reviewer import (
    critic,
    full_review_sheet,
    l0_check,
    l0_feedback,
    repair_sheet,
    sample_sheet,
    visual_measurements,
)
from ..models.gateway import BudgetExhausted
from biovideoagent.models.clients.transport import http_status
from ..planning.guidance import GENERATIVE
from ..planning.style import scene_context
from ..rendering.diagram_renderer import (
    SHAPES,
    diagram_prompt,
    normalized_code_sha256,
    render_diagram,
    validate_manim,
)
from ..rendering.media import probe
from ..retrieval.textbook_figures import scoped_references
from ..review.annotation_repair import apply_positions, apply_source_edits, positions
from ..review.relative_width import audit as audit_relative_width
from ..review.scene_relations import comparison, observations
from ..review.visible_relations import measure_video
from ..state import digest
from .artifacts import load, save
from .repair_policy import IdenticalDiagram


def evaluate(lesson, scene, facts, folder, before=None, route=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "evaluation.json"
    previous = load(path)
    required = scene.get("observable_contract", {}).get("visible_relations")
    cached_contract = (previous or {}).get("l0", {}).get("visible_relation_contract")
    width_rule = scene.get("observable_contract", {}).get("relative_width")
    width_valid = not width_rule or (previous or {}).get("relative_width", {}).get("requirement") == width_rule
    if previous and width_valid and (not required or cached_contract == digest([required, scene.get("entity_style_guide", [])])) and (not previous.get("video")
                     or lesson.valid_artifact(previous, "video", "video_sha256")):
        return previous
    sid = scene["scene_id"]
    artifact = load(folder / "visual.json")
    if artifact and lesson.valid_artifact(artifact, "raw", "raw_sha256"):
        mode, raw = artifact["render_mode"], lesson.root / artifact["raw"]
    else:
        try:
            if route in {"overlay", "research", "l1_schema_recheck", "relation_recheck"} and before.get("raw"):
                mode, raw = before["render_mode"], lesson.root / before["raw"]
            elif route == "degraded_static":
                choices = [lesson.approved_keyframe(path) for path in (folder.parent / "repair_1",
                                                                     folder.parent / "initial")]
                key, approval = next(((key, review) for key, review in choices if key), (None, None))
                if not key:
                    raise ValueError("No topology-approved fallback image")
                mode, raw = lesson.fallback(sid, scene, folder, key, "I2V retries exhausted", approval=approval)
            elif scene["modality_route"] == GENERATIVE:
                mode, raw = lesson.generate_visual(scene, facts, folder, before, repair=route in {"visual_spec", "billing_recovery"})
            else:
                inputs = scene_context(scene, facts)
                prior_code = None
                if before:
                    source_folder = lesson.root / before["attempt"]
                    source_path = source_folder / "model_lesson.py"
                    if not source_path.is_file():
                        source_path = source_folder / "lesson.py"
                    if source_path.is_file():
                        prior_code = source_path.read_text(encoding="utf-8")
                    inputs.update(repair_feedback=before.get("actionable_fix"),
                                  previous_code=None if before.get("fresh_generation") else prior_code)
                    if before.get("fresh_generation"):
                        inputs["repair_feedback"] += (
                            " | Rebuild a simple compact source from the scene contract; "
                            "do not reuse the previous code or forbidden labels.")
                use_ir = "duration" in scene and route not in {"revalidate_code", "width_geometry_repair"} and (
                    not (folder / "lesson.py").is_file() or (folder / "diagram_ir.json").is_file()
                )
                code = lesson.generate_diagram_ir(scene, facts, folder, before) if use_ir else None
                if code is not None:
                    pass
                elif route == "revalidate_code":
                    code = inputs["previous_code"]
                elif route is None and (folder / "lesson.py").exists():
                    source = folder / "model_lesson.py"
                    code = (source if source.is_file() else folder / "lesson.py").read_text(encoding="utf-8")
                    lesson.state.event("diagram_code", "REUSED_INTERRUPTED_CODE",
                                     {"source_sha256": digest(code)}, sid)
                else:
                    prompt = diagram_prompt()
                    inputs["diagram_labels"] = scene.get("diagram_labels", [])
                    reference = lesson.geometry_reference(scene)
                    if reference:
                        inputs["verified_geometry_reference"] = reference
                        prompt += "\nReuse the shapes, positions and connections of shared entities from verified_geometry_reference. Implement only the current timeline and allowlisted text."
                    purpose = "diagram_repair" if before else "diagram_code"
                    if route == "width_geometry_repair":
                        prompt += (" Draw the size reference as an independent stationary structure. Animate the subject "
                                   "width relative to it through the specified interval. Keep the identifiable silhouettes "
                                   "distinct throughout; use a fixed camera, one centered view and static labels with clearance. "
                                   "For a fixed-framing requirement preserve reference width exactly. Show the cause visibly "
                                   "and use the audited dimensions in the feedback to correct the motion.")
                    if scene.get("observable_contract", {}).get("visible_relations"):
                        prompt += ("\nGive each region an opaque flat fill in its exact palette color. For boundary_follows "
                                   "reuse one ordered path for both the filled silhouette edge and its neighboring stroke "
                                   "through every pose. For terminal_inside join each branch to the trunk and extend its "
                                   "tip visibly inside its assigned region, beyond the contour by several stroke widths. "
                                   "Preserve recognizable profiles. Apply the measured fix to shapes, not labels.")
                    elif before and any(issue.get("type") == "structure_occlusion" for issue in (
                            (before.get("l0", {}).get("in_canvas") or {}).get("issues") or [])):
                        prompt += "\nRepair the foreground and background shape paths and layer placement identified by the measured obstruction. Preserve their recognizable profiles throughout motion. Use the supplied textbook morphology."
                    elif before and (before.get("defect_category") == "LAYOUT" or (
                        before.get("l1", {}).get("checks", {}).get("mechanism_pass") is True
                        and before.get("l1", {}).get("checks", {}).get("visual_clarity_pass") is False
                        and any(word in (before.get("actionable_fix") or "").lower()
                                for word in ("overlap", "occlusion", "obscured", "labels collide", "obstruct"))
                    )):
                        prompt += (
                            "\nResolve the measured layout defects together with all reported motion, "
                            "morphology and mechanism defects. Preserve verified properties. Adjust "
                            "label coordinates, font sizes or auxiliary panel placement for clearance."
                        )
                    errors = lesson.prior_repair_errors(folder) if before else []
                    inputs.update(attempt=lesson.relative(folder), prior_repair_errors=errors,
                                  prior_repair_errors_sha256=digest(errors))
                    if errors:
                        save(folder / "prior_repair_errors.json", errors)
                        lesson.state.event("diagram_repair", "PRIOR_CODE_ERRORS", {"errors": errors}, sid)
                    if route == "manim":
                        code = None
                        if (inputs.get("previous_code")
                                and before.get("raw") and lesson.models.ledger.remaining("deepseek") >= 2):
                            code = lesson.choose_diagram_repair(scene, facts, before, prior_code, folder)
                        if code is None:
                            code = lesson.generate_distinct_repair(prompt, inputs, prior_code, folder, sid)
                    else:
                        code = lesson.ask_diagram_code(purpose, prompt, inputs, sid, {"used": False})
                raw = render_diagram(code, folder, labels=scene.get("diagram_labels", ()), facts=facts, scene=scene)
                mode = "MANIM"
            if raw is None:
                raise ValueError("No audited visual plate available")
            save(folder / "visual.json", {"render_mode": mode, "raw": lesson.relative(raw),
                                          "raw_sha256": digest(raw)})
        except IdenticalDiagram as error:
            return lesson.save_candidate(scene, folder, {"passed": False, "checks": before["checks"],
                "defect_category": before["defect_category"], "repair_validation": "NO_VISUAL_CHANGE",
                "actionable_fix": str(error), "relation_observations": before.get("relation_observations", [])})
        except PermissionError:
            raise
        except (SyntaxError, ValueError, RuntimeError, OSError, KeyError, TimeoutExpired, APIError, requests.RequestException) as error:
            category = "MORPHOLOGY" if scene["modality_route"] == GENERATIVE else "CODE"
            return lesson.save_candidate(scene, folder, {
                "passed": False, "checks": {"morphology_pass" if category == "MORPHOLOGY"
                                            else "decode_and_duration": False},
                "defect_category": category, "actionable_fix": str(error)[:1600],
                "retryable": not isinstance(error, BudgetExhausted),
            })
    current = scene
    if mode == "DEGRADED_STATIC":
        caption = ("静态示意：未展示运动过程" if lesson.task.get("language", "").startswith("zh")
                   else "Static illustration only. Movement is not shown.")
        current = scene | {"captions": [{"text": caption, "start": 0, "end": scene["duration"]}]}
    if route == "overlay" and mode != "DEGRADED_STATIC" and not scene.get("states"):
        cues = scene["captions"]
        # Reflow captions into disjoint time windows while retaining the original wording.
        duration = scene["duration"]
        current = scene | {"captions": [cue | {"start": index*duration/len(cues),
                   "end": (index+1)*duration/len(cues)} for index, cue in enumerate(cues)]}
    if route == "l1_schema_recheck":
        movie = lesson.root / before["video"]
        geometry = load(lesson.root / before["attempt"] / "layout.json")
    else:
        if mode == "MANIM":
            compiled = load(raw.parent / "compiled_layout.json", {})
            current = current | {"measured_diagram": True, "flow_layout": (raw.parent / "object_registry.json").is_file(), "symbol_legend": compiled.get("symbol_legend", [])}
        movie, geometry = lesson.overlay.compose(current, raw, probe(raw)["duration"], folder)
    save(folder / "layout.json", geometry)
    if movie is None:
        return lesson.save_candidate(scene, folder, {"passed": False, "checks": {"layout": False},
            "defect_category": "LAYOUT", "actionable_fix": "Timed text cannot fit its safe zone",
            "raw": lesson.relative(raw), "render_mode": mode})
    canvas = load(raw.parent / "render_canvas_l0.json", {"pass": False, "issues": [
        {"type": "missing_in_canvas_audit"}]}) if mode == "MANIM" else None
    l0 = l0_check(movie, raw, scene["duration"], geometry, canvas)
    visible_feedback = []
    required = scene.get("observable_contract", {}).get("visible_relations", [])
    if required:
        readings = measure_video(raw, scene) if mode == "MANIM" else {}
        save(folder / "visible_relations.json", {"raw_sha256": digest(raw), "rows": readings})
        for relation in required:
            row = readings.get(relation["id"], {})
            if not row.get("passed"):
                first = next((v for v in row.get("samples", []) if v["status"] != "PASS"), None)
                if relation["kind"] == "first_arrival":
                    visible_feedback.append({"required": relation, "first_contact_s": row.get("first_contact_s")})
                else:
                    visible_feedback.append({"required": relation, "first_failure": first or "unmeasured"})
        l0["checks"]["visible_relations"] = not visible_feedback
        l0["visible_relation_contract"] = digest([required, scene.get("entity_style_guide", [])])
        if visible_feedback:
            l0["passed"] = False
            l0["category"] = "MORPHOLOGY"
    relations = observations(scene, canvas, video_sha256=digest(movie))
    # Only visual relations the compiler owns are eligible for mechanical enforcement.
    # State and generative observations still require their independent reviews.
    explicit = {row["id"] for row in scene.get("observable_contract", {}).get("relations", [])}
    relation_failures = [row for row in relations if row["status"] == "FAIL" and (
        row["kind"] in {"contact", "separation", "state"} or row["id"] in explicit)]
    if relations and any(row["kind"] in {"contact", "separation", "state"} or row["id"] in explicit
                         for row in relations if row["status"] != "UNMEASURED"):
        l0["checks"]["rendered_relations"] = not relation_failures
    # Explicit painted-contour requirements need bound measurements even on
    # a freeform plate. A visual verdict cannot supply a missing measurement.
    missing_contours = [row for row in relations if row["id"] in explicit
                        and row["kind"] in {"contact", "separation"} and row["status"] == "UNMEASURED"]
    if missing_contours:
        relation_failures.extend(missing_contours)
        l0["checks"]["rendered_relations"] = False
    if relation_failures:
        l0["passed"] = False
        l0["category"] = l0["category"] or "LAYOUT"
    save(folder / "l0.json", l0)
    sheet = sample_sheet(movie, scene | {"review_tile_width": 960}, folder / "contact_sheet.jpg")
    record = {**({"entity_visual_anchor": scene["entity_visual_anchor"]} if scene.get("entity_visual_anchor") else {}),
              "passed": False, "video": lesson.relative(movie), "video_sha256": digest(movie),
              "contact_sheet": lesson.relative(sheet), "raw": lesson.relative(raw), "render_mode": mode,
              "l0": l0, "checks": l0["checks"], "defect_category": l0["category"]}
    ir_folder = lesson.root / before["attempt"] if route == "l1_schema_recheck" else folder
    measurements = visual_measurements(canvas, load(ir_folder / "diagram_ir.json", {}),
                                       record["video_sha256"])
    if relations:
        record["relation_observations"] = relations
        measurements = measurements | {"relationships": relations}
    differences = comparison((before or {}).get("relation_observations", []), relations) if before else []
    if differences:
        record["relation_comparison"] = differences
        statuses = {row["status"] for row in differences}
        if "REGRESSION" in statuses:
            record["repair_validation"] = "REGRESSION"
        elif statuses & {"RESOLVED", "IMPROVED"}:
            record["repair_validation"] = "IMPROVED"
        lesson.state.event("scene_relationships", record.get("repair_validation", "OBSERVED"),
                         {"attempt": lesson.relative(folder), "comparisons": differences}, sid)
    previous = (before or {}).get("visual_measurements") or {}
    if measurements or previous:
        report = {"candidate": measurements, "baseline": previous}
        save(folder / "visual_measurements.json", report)
        record["visual_measurements"] = measurements
    same_motion_plate = (
        before and before.get("defect_category") in {"MORPHOLOGY", "MOTION"}
        and (before.get("l0", {}).get("category") is not None
             or (before.get("l1") or {}).get("mechanism_pass") is False)
        and before.get("raw") and (lesson.root / before["raw"]).is_file()
        and digest(lesson.root / before["raw"]) == digest(raw)
    )
    if (before and (before.get("video_sha256") == record["video_sha256"] or same_motion_plate)
            and before.get("defect_category") in {"MORPHOLOGY", "MOTION", "LAYOUT"}
            and route not in {"l1_schema_recheck","relation_recheck"} and not before.get("review_error")):
        return lesson.save_candidate(scene, folder, record | {
            "repair_validation": "NO_VISUAL_CHANGE", "defect_category": before["defect_category"],
            "checks": before["checks"], "actionable_fix": before.get("actionable_fix"),
        })
    if mode == "DEGRADED_STATIC":
        return lesson.save_candidate(scene, folder, record | {"passed": False,
            "actionable_fix": "Only a static illustration is available; mechanism unverified."})
    program_fixes = []
    if not l0["passed"]:
        program_fixes.append(l0_feedback(l0, scene["observable_contract"].get("visible_action")) + (" Fix the measured structural relationship: " +
            json.dumps(visible_feedback) if visible_feedback else "") + (" Verify rendered relationships: " +
            json.dumps(relation_failures[:4], ensure_ascii=False) if relation_failures else ""))
    try:
        if "relative_width" in current["observable_contract"]:
            width = audit_relative_width(lesson.models, current, raw, folder)
            save(folder / "relative_width.json", width)
            record["relative_width"] = width
            l0["checks"]["relative_width"] = width["status"] == "PASS"
            if width["status"] != "PASS":
                l0.update(passed=False, category=l0["category"] or "MOTION")
                record["defect_category"] = l0["category"]
                if width["status"] == "REVISE":
                    program_fixes.append(width["repair"] + " Evidence: " +
                        json.dumps({key:width[key] for key in ("requirement","defect","time_range","samples")}))
                else:
                    program_fixes.append("Resolve the subject and reference boundaries: " + width["reason"])
                    record.update(review_status="NOT_COMPLETED", review_error=width["reason"])
            save(folder / "l0.json", l0)
            measurements = measurements | {"endpoint_width": width}
        supplement = load(folder / "supplemental_evidence.json") if route == "research" else None
        prior_findings = ((before or {}).get("final_review") or (before or {}).get("l1") or {}).get("findings")
        if prior_findings:
            supplement = {"research": supplement, "prior_findings_to_verify": prior_findings}
        refs = scoped_references(current, lesson.morphology_report, lesson.root)
        kwargs = {"references": refs} if refs else {}
        if measurements:
            kwargs["measurements"] = {"candidate": measurements, "baseline": previous}
        review_image = sheet
        if before and before.get("video") and lesson.valid_artifact(before, "video", "video_sha256"):
            window = (before.get("l1") or {}).get("time_range")
            if not (isinstance(window, list) and len(window) == 2
                    and all(type(value) in (float, int) for value in window)
                    and 0 <= window[0] < window[1] <= scene["duration"]):
                window = None
            review_image = repair_sheet(lesson.root / before["video"], movie, sheet, scene["duration"],
                                        folder / "contact_sheet_repair.jpg", window)
            record["repair_contact_sheet"] = lesson.relative(review_image)
        review = critic(lesson.models, current, facts, review_image, movie, supplement=supplement, **kwargs)
        if review.get("evidence_conflict"):
            save(folder / "l1_disputed.json", review)
            record["disputed_review"] = review
            if lesson.models.ledger.remaining("qwen", sid, "l1_review"):
                window = review.get("time_range")
                if not (isinstance(window, list) and len(window) == 2
                        and all(type(v) in (int, float) for v in window)
                        and 0 <= window[0] < window[1] <= scene["duration"]):
                    window = None
                detail = sample_sheet(movie, scene | {"review_tile_width": 960}, folder / "disputed_detail.jpg", window)
                board = full_review_sheet(sheet, detail, folder / "contact_sheet_independent.jpg")
                recheck = critic(lesson.models, current, facts, board, movie, supplement=supplement, **kwargs)
                if recheck.get("video_sha256") != record["video_sha256"]:
                    raise ValueError("Independent review did not use the working video")
                review = recheck
        save(folder / "l1.json", review)
        result = review
        if review["verdict"] == "UNCERTAIN" and lesson.models.ledger.remaining("qwen", sid, "l2_review"):
            requested = review.get("time_range")
            local = (requested if isinstance(requested, list) and len(requested) == 2
                     and all(type(x) in (int, float) for x in requested)
                     and 0 <= requested[0] < requested[1] <= scene["duration"]
                     else (0, scene["duration"]))
            followup = sample_sheet(movie, scene, folder / "contact_sheet_l2.jpg", local)
            result = critic(lesson.models, current, facts, followup, movie, "l2_review", supplement, **kwargs)
            save(folder / "l2.json", result)
        if program_fixes:
            return lesson.save_candidate(scene, folder, record | {
                "passed": False, "l1": review, "final_review": result,
                "checks": result["checks"] | l0["checks"], "defect_category": l0["category"],
                "actionable_fix": " ".join(filter(None, [*program_fixes, result.get("actionable_fix")])),
                "program_fixes": program_fixes})
        return lesson.save_candidate(scene, folder, record | {
            "passed": review["verdict"] == "PASS" and result["verdict"] == "PASS", "l1": review, "final_review": result,
            "checks": l0["checks"] | result["checks"], "defect_category": result["defect_category"],
            "actionable_fix": result.get("actionable_fix"),
        })
    except PermissionError:
        raise
    except (BudgetExhausted, ValueError, RuntimeError, OSError, APIError) as error:
        if program_fixes:
            record.update(program_fixes=program_fixes, actionable_fix=" ".join(program_fixes))
        status = http_status(error)
        return lesson.save_candidate(scene, folder, record | {"review_error": str(error)[:1300],
            "review_status": "SERVICE_UNAVAILABLE" if isinstance(error, APIError) else "NOT_COMPLETED",
            "review_http_status": status})


def choose_diagram_repair(lesson, scene, facts, before, source, folder):
    slots = positions(source)
    sid = scene["scene_id"]
    history = []
    for path in sorted(folder.parent.glob("*/diagram_action.json")):
        previous = load(path)
        evaluation = load(path.with_name("evaluation.json"), {})
        history.append({key: previous.get(key) for key in ("tool", "reason", "candidate", "fallback_reason")}
                       | {"passed": evaluation.get("passed"), "observed": evaluation.get("actionable_fix")})
    plan = lesson.ask("annotation_action",
                    "Choose move_labels (edits:{id:[x,y]}), patch_source (edits:[{first_line,last_line,replacement}] inclusive baseline line numbers, fully indented Python without line numbers), or revise_diagram. Return {tool,reason,edits}. Select the smallest effective changes addressing all measured defects. "
                    "Move only text when this can fix the measured issues and preserve attached leaders. "
                    "For paths, leaders or motion patch the baseline with exact source edits. Choose full regeneration only when the representation itself must change. Preserve successful checks. Avoid failed edits.",
                    {"scene": scene, "numbered_source": list(enumerate(source.splitlines(), 1)), "passing_checks": [k for k,v in before.get("checks", {}).items() if v is True], "repair_feedback": before.get("actionable_fix"),
                     "issues": (before.get("l0", {}).get("in_canvas") or {}).get("issues", [])[:20],
                     "positions": {key: {"label": row[0], "xyz": row[1]} for key, row in slots.items()},
                     "allowed_shapes": sorted(SHAPES), "prior_actions": history})
    candidate = None
    action = {"baseline": digest(source), "tool": plan.get("tool"), "reason": plan.get("reason")}
    if plan.get("tool") in ("move_labels", "patch_source"):
        try:
            candidate = (apply_positions(source, slots, plan.get("edits")) if plan["tool"] == "move_labels"
                         else apply_source_edits(source, plan.get("edits")))
            validate_manim(candidate, labels=scene.get("diagram_labels", ()), facts=facts)
            if any(item.get("candidate") == digest(candidate) for item in history):
                raise ValueError("Previously attempted annotation edit")
            action.update(edits=plan["edits"], candidate=digest(candidate))
        except (ValueError, SyntaxError) as error:
            candidate = None
            action["fallback_reason"] = str(error)
    save(folder / "diagram_action.json", action)
    lesson.state.event("diagram_action", "LOCAL_EDIT" if candidate else "REVISE_DIAGRAM", action, sid)
    return candidate


def generate_distinct_repair(lesson, prompt, inputs, prior_code, folder, sid):
    blocked = {}
    if prior_code is not None:
        blocked[normalized_code_sha256(prior_code)] = "working_baseline"
    for previous in sorted(folder.parent.glob("*/evaluation.json")):
        if previous.parent == folder or load(previous, {}).get("passed") is not False:
            continue
        for name in ("lesson.py", "model_lesson.py", "duplicate_code_1.txt", "duplicate_code_2.txt"):
            source = previous.with_name(name)
            if source.is_file():
                blocked[normalized_code_sha256(source.read_text(encoding="utf-8"))] = previous.parent.name
    guidance = ("Make a substantive change to the animation structure that addresses the repair "
                "diagnosis. Changing comments or formatting or repeating the old script is insufficient.")
    recovery = {"used": False}
    for attempt in (1, 2):
        code = lesson.ask_diagram_code("diagram_repair", prompt, inputs | {"generation": attempt}, sid, recovery)
        candidate_sha = normalized_code_sha256(code)
        if candidate_sha not in blocked:
            return code
        (folder / f"duplicate_code_{attempt}.txt").write_text(code, encoding="utf-8")
        lesson.state.event("repair_route", "DUPLICATE_CODE_BLOCKED", {
            "attempt": lesson.relative(folder), "generation": attempt, "normalized_sha256": candidate_sha,
            "matched_attempt": blocked[candidate_sha], "reason": guidance,
        }, sid)
        inputs = inputs | {"repair_feedback": f"{inputs.get('repair_feedback') or ''} {guidance}"}
    raise ValueError("Duplicate Manim repair blocked before rendering. " + guidance)
