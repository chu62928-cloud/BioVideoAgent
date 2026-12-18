"""Choose replacements when a scene cannot use its planned renderer."""
import json
from copy import deepcopy
from subprocess import TimeoutExpired

import requests
from openai import APIError

from ..agents.reviewer import sample_sheet
from ..planning.audit import _grade_plan_audit
from ..planning.guidance import DIAGRAM, GENERATIVE, PLAN_AUDIT
from ..planning.renderer_choice import SUITABILITY, generation_available, proposed_scene
from ..planning.validation import validate_plan
from ..rendering.diagram_ir import diagram_presentation
from ..retrieval.event_references import attach_events
from ..retrieval.textbook_figures import scoped_references
from ..review.scene_relations import align_contour_timing, prior_leader_paths
from ..state import digest
from .artifacts import advance_working, load, save
from .repair_policy import _repaired_check, repair_route


def try_diagram_replacements(lesson, board, facts, blueprint):
    for index, scene in enumerate(board["scenes"]):
        sid = scene["scene_id"]
        working = lesson.state.data["scenes"].get(sid, {})
        rule = scene.get("observable_contract", {}).get("relative_width")
        if (lesson.task.get("backend", "auto") != "auto" or scene["modality_route"] != GENERATIVE
                or working.get("passed") or not rule or scene.get("verified_events")
                or scene.get("continuity_from_scene_id") or scene.get("renderer_fallback")
                or any(s.get("continuity_from_scene_id") == sid for s in board["scenes"])):
            continue
        evidence = {}
        for path in sorted((lesson.root / "scenes" / sid).glob("*/evaluation.json")):
            row = load(path)
            width = row.get("relative_width", {})
            if (row.get("render_mode") == "WAN_I2V" and width.get("status") == "REVISE"
                    and width.get("requirement") == rule and row.get("raw")
                    and (lesson.root / row["raw"]).is_file() and digest(lesson.root / row["raw"]) == width["raw_sha256"]):
                evidence[width["raw_sha256"]] = {"attempt": row["attempt"], "fix": row["actionable_fix"]}
        if len(evidence) < 2:
            continue
        folder = lesson.root / "scenes" / sid / ("diagram_switch_" + digest([board, facts, lesson.task.get("request"), evidence])[:16])
        folder.mkdir(parents=True, exist_ok=True)
        try:
            path = folder / "storyboard.json"
            choice = load(folder / "decision.json")
            if choice is None:
                choice = lesson.ask("renderer_suitability", """Determine whether a schematic preserves the original
teaching objective. Return JSON {decision:TRY_DIAGRAM|KEEP_FOOTAGE,reason:string,design:string,labels:[string]}.
Infer the learning objective from the request and frozen claims. A chosen camera angle or the initial renderer alone does not establish a requirement for real footage. If observation of natural appearance, specimen identity, actual movement or reference footage is essential,
choose KEEP_FOOTAGE. For a mechanism that can be illustrated, describe a recognizable single schematic
view and its visible cause and response. Use neutral English structure names only. Omit results, direction, actions and parenthetical qualifiers from every label. Preserve every requirement,
timing, claim, scale of the subject and the sampled relative-width test.""",
                    {"request": lesson.task.get("request"), "scene": scene, "frozen_claims": facts["claims"],
                     "failures": evidence, "neighboring_shots": [s["title"] for s in board["scenes"]]})
                save(folder / "decision.json", choice)
            if choice.get("decision") != "TRY_DIAGRAM" or not all(isinstance(choice.get(k), str)
                    and choice[k].strip() for k in ("reason","design")):
                continue
            labels = scene.get("diagram_labels")
            if not scene.get("diagram_labels"):
                # Prefer short labels grounded in the already identified objects.
                proposed_labels = choice.get("labels")
                if not isinstance(proposed_labels, list):
                    continue
                labels = [label for label in proposed_labels if isinstance(label, str)
                          and 0 < len(label.split()) <= 6 and len(label) <= 35
                          and any(label.casefold() in rule[key].casefold() for key in ("subject","reference"))]
            if not isinstance(labels, list) or not all(isinstance(label,str) and label.strip() for label in labels):
                continue
            proposal = load(path)
            if proposal is None:
                candidate = deepcopy(board)
                replacement = scene | {"modality_route": DIAGRAM, "route_reason": choice["reason"],
                    "design": choice["design"], "diagram_labels": labels,
                    "renderer_fallback": {"source": GENERATIVE, "failed_attempts": list(evidence)}}
                replacement["view_mode"] = "schematic"
                candidate["scenes"][index] = replacement
                candidate.pop("review", None)
                response = lesson.ask("scene_plan_review", """Return JSON {decision:PASS|REVISE,blocker_issues:[string],minor_notes:[string]}. Independently assess this post-render substitution using the measured failures. An organ may be shown schematically for a mechanism objective. Check whether the schematic fully preserves the original teaching objective, observable contract,
neighboring cuts and request, including appearance and observational requirements. Reject if live
observation is required or the schematic cannot demonstrate any original requirement.""",
                    {"task": lesson.task, "fact_sheet": facts, "original_scene": scene, "measured_failures": evidence, "current_proposal": candidate})
                if response.get("decision") != "PASS":
                    lesson.state.event("diagram_switch", "PLAN_REJECTED", response, sid)
                    continue
                proposal = candidate | {"review": _grade_plan_audit(response)}
                save(path, proposal)
            if proposal["review"]["decision"] != "PASS":
                continue
            prepared = proposal["scenes"][index] | {"visual_morphology_reference": blueprint}
            after = lesson.evaluate(prepared, facts, folder)
            if (not after.get("passed") and after.get("video") and after.get("actionable_fix")
                    and after.get("defect_category") in {"MOTION", "MORPHOLOGY", "LAYOUT"}):
                after = lesson.evaluate(prepared, facts, folder / "repair", after, "manim")
            if after.get("relative_width", {}).get("status") in {"REVISE", "UNMEASURED"} and after.get("diagram_pipeline") == "ir_compiler":
                after = lesson.evaluate(prepared, facts, folder / "geometry_repair", after, "width_geometry_repair")
            if (after.get("render_mode") != "MANIM" or not after.get("passed")
                    or after.get("relative_width", {}).get("status") != "PASS"
                    or after.get("l0", {}).get("passed") is not True or after.get("l1", {}).get("verdict") != "PASS"):
                lesson.state.event("diagram_switch", "ROLLED_BACK", {"attempt": after.get("attempt")}, sid)
                continue
            binding = {"file": lesson.relative(path), "sha256": digest(proposal), "parent_sha256": digest(board)}
            lesson.state.commit(sid, after | {"approved_cut_revision": binding})
            board = proposal
            lesson.state.event("diagram_switch", "ACCEPTED", binding, sid)
        except PermissionError:
            raise
        except (ValueError, RuntimeError, OSError, APIError, requests.RequestException) as error:
            lesson.state.event("diagram_switch", "FAILED", {"reason": str(error)[:600]}, sid)
    return board


def try_generated_replacements(lesson, board, facts, blueprint):
    for index, scene in enumerate(board["scenes"]):
        sid = scene["scene_id"]
        working = lesson.state.data["scenes"].get(sid, {})
        ledger = lesson.models.ledger
        if not working or working.get("passed") or scene["modality_route"] == GENERATIVE:
            continue
        if not ledger.remaining("qwen") and not ledger.remaining("deepseek"):
            continue
        # Preserve the measurable contract. A generative plate has no object masks.
        precise = any(r.get("kind") in {"contact", "separation", "leader"}
                      for r in scene.get("observable_contract", {}).get("relations", []))
        root = lesson.root / "scenes" / sid
        evidence = []
        for path in sorted(root.glob("*/evaluation.json")):
            row = load(path)
            review = row.get("l1") or {}
            failed_visual = (review.get("verdict") == "REVISE" and
                             (row.get("defect_category") in {"MORPHOLOGY", "MOTION"}
                              or review.get("morphology_pass") is False or review.get("mechanism_pass") is False))
            failed_motion = row.get("l0", {}).get("checks", {}).get("motion") is False
            overlaps = [issue for issue in ((row.get("l0", {}).get("in_canvas") or {}).get("issues") or [])
                        if issue.get("type") == "structure_occlusion"]
            if (row.get("render_mode") == "MANIM" and (failed_visual or failed_motion or overlaps)
                    and row.get("actionable_fix") and lesson.valid_artifact(row, "video", "video_sha256")):
                item = {key: row[key] for key in ("attempt", "video_sha256", "actionable_fix")}
                if overlaps:
                    item["painted_overlaps"] = overlaps
                evidence.append(item)
        # A structured capability rejection plus a verified freeform visual
        # failure also establishes that both low-cost routes were tried.
        freeform_failure = any(load(lesson.root / item["attempt"] / "diagram_pipeline.json", {}).get(
            "pipeline") == "fallback_freeform" for item in evidence)
        if not evidence or (len({row["video_sha256"] for row in evidence}) < 2 and not freeform_failure
                            and not any(item.get("painted_overlaps") for item in evidence)):
            continue
        refs = scoped_references(scene, lesson.morphology_report, lesson.root)
        folder = root / ("renderer_switch_" + digest([board, evidence, [digest(ref) for ref in refs]])[:16])
        paid = not precise and not scene.get("observable_contract", {}).get("visible_relations") and generation_available(scene, board, lesson.task, ledger)
        # Regenerate the evidence board from the hash-verified movie rather than
        # accepting an unrelated or manually replaced contact sheet.
        visual = next((item for item in reversed(evidence)
                       if (lesson.root / item["attempt"] / "contact_sheet.jpg").is_file() or item.get("painted_overlaps")), None)
        if visual:
            folder.mkdir(parents=True, exist_ok=True)
            original = load(lesson.root / visual["attempt"] / "evaluation.json")
            try:
                image = sample_sheet(lesson.root / original["video"], scene, folder / "route_frames.jpg")
            except PermissionError:
                raise
            except (ValueError, RuntimeError, OSError, TimeoutExpired) as error:
                lesson.state.event("renderer_switch", "UNMEASURED", {"reason": str(error)[:400]}, sid)
                continue
            source = lesson.root / visual["attempt"] / "model_lesson.py"
            context = {"scene": scene, "attempts": evidence, "frozen_claims": facts["claims"],
                       "pictured_attempt": visual["attempt"], "wan_executable": paid,
                       "requires_object_measurement": precise,
                       "drawing_script": source.read_text()[:12000] if source.is_file() else None}

        decision_path = folder / ("suitability.json" if paid else "manim_only.json")
        try:
            choice = load(decision_path)
            if choice is None:
                instruction = SUITABILITY
                if visual:
                    if not ledger.remaining("qwen", sid, "renderer_suitability"):
                        lesson.state.event("renderer_switch", "BUDGET_SKIPPED", {"reason": "visual selection quota"}, sid)
                        continue
                    instruction += (" Inspect image 1, actual frames from pictured_attempt. Compare any "
                                    "following textbook image for recognizable contours. Inspect the supplied "
                                    "script and measured overlap. Explain which visible defect this choice addresses.")
                    choice = lesson.models.vision("renderer_suitability", instruction, image, sid,
                                                context=context, references=refs)
                    choice = choice | {"frames_sha256": digest(image), "video_sha256": visual["video_sha256"],
                                       "reference_sha256": [digest(ref) for ref in refs]}
                else:
                    choice = lesson.ask("renderer_suitability", instruction,
                                      {"scene": scene, "attempts": evidence, "facts": facts, "wan_available": paid})
                save(decision_path, choice)
            if choice.get("decision") not in {"TRY_WAN", "KEEP_MANIM"} or choice.get("failed_attempt") not in {
                    item["attempt"] for item in evidence}:
                lesson.state.event("renderer_switch", "UNMEASURED", choice, sid)
                continue
            if choice["decision"] == "TRY_WAN" and not paid:
                lesson.state.event("renderer_switch", "WAN_UNAVAILABLE", {
                    "reason": "required_object_measurement" if precise else "backend_duration_or_budget",
                    "recommendation": choice}, sid)
            replacement = proposed_scene(scene, choice, evidence) if paid else None
            if replacement is None:
                lesson.state.event("renderer_switch", "MANIM_REPAIR", choice, sid)
                fix = choice.get("manim_fix")
                if (isinstance(fix, str) and fix.strip() and ledger.remaining("deepseek") and ledger.remaining("qwen", sid, "l1_review")
                        and choice.get("failed_attempt") in {item["attempt"] for item in evidence}
                        and working.get("attempt")):
                    # This is the final cheap candidate; a cached evaluation also binds retries on resume.
                    cited = load(lesson.root / choice["failed_attempt"] / "evaluation.json")
                    baseline = cited | {"actionable_fix": fix}
                    diagram_scene = scene | {"visual_morphology_reference": blueprint}
                    after = lesson.evaluate(diagram_scene, facts, folder / "manim", baseline, "manim")
                    if (after.get("passed") and after.get("l0", {}).get("passed")
                            and after.get("l1", {}).get("verdict") == "PASS"):
                        lesson.state.commit(sid, after)
                continue
            path = folder / "storyboard.json"
            proposal = load(path)
            if proposal is None:
                candidate = deepcopy(board)
                candidate["scenes"][index] = replacement
                validated = validate_plan(candidate, facts, lesson.task["duration"], lesson.task["backend"],
                                          lesson.task.get("scene_max_duration"),
                                          budget_config=lesson.task.get("budget_overrides"),
                                          duration_range=board.get("duration_range"), registry=lesson.renderers,
                                          reviewed_fallbacks={s["scene_id"] for s in candidate["scenes"]
                                                             if s.get("renderer_fallback")})
                candidate["scenes"][index] = attach_events(validated["scenes"][index], scene.get("verified_events", [])) | {"renderer_fallback": replacement["renderer_fallback"]}
                candidate.pop("review", None)
                audit = _grade_plan_audit(lesson.ask("scene_plan_review", PLAN_AUDIT +
                    "\nVerify every frozen claim and motion can be demonstrated by this paid route. "
                    "Reject essential exact symbols or required labels that the new plate cannot deliver.",
                    {"task": lesson.task, "fact_sheet": facts, "current_proposal": candidate,
                     "original_scene": scene, "renderer_decision": choice}))
                proposal = candidate | {"review": audit}
                save(path, proposal)
            if proposal["review"]["decision"] != "PASS":
                lesson.state.event("renderer_switch", "PLAN_REJECTED", proposal["review"], sid)
                continue
            prepared = lesson.with_entity_anchors(proposal["scenes"][index] |
                                                {"visual_morphology_reference": blueprint, "trial_renderer": True})
            after = lesson.evaluate(prepared, facts, folder)
            if (after.get("render_mode") != "WAN_I2V" or not after.get("passed")
                    or not after.get("l0", {}).get("passed") or after.get("l1", {}).get("verdict") != "PASS"):
                lesson.state.event("renderer_switch", "ROLLED_BACK", {"attempt": lesson.relative(folder)}, sid)
                continue
            key, approval = lesson.approved_keyframe(folder)
            if key:
                spec = load(key.parent / "approved_spec.json")
                if spec:
                    lesson.register_entity_anchors(proposal["scenes"][index], spec, key, approval)
            binding = {"file": lesson.relative(path), "sha256": digest(proposal), "parent_sha256": digest(board)}
            lesson.state.commit(sid, after | {"approved_cut_revision": binding})
            board = proposal
            lesson.state.event("renderer_switch", "ACCEPTED", binding, sid)
        except PermissionError:
            raise
        except (ValueError, RuntimeError, OSError, APIError, requests.RequestException) as error:
            lesson.state.event("renderer_switch", "FAILED", {"reason": str(error)[:600]}, sid)
    return board


def geometry_reference(lesson, scene):
    presentation, _ = diagram_presentation(scene)
    if not presentation.get("required_geometry"):
        return None
    needed = {r["entity"]: r["geometry"] for r in scene.get("entity_style_guide", [])}
    for sid, row in reversed(list(lesson.state.data["scenes"].items())):
        if (sid == scene["scene_id"] or not row.get("passed") or row.get("render_mode") != "MANIM"
                or row.get("diagram_pipeline") == "ir_compiler" or not row.get("raw")
                or not lesson.valid_artifact(row, "video", "video_sha256")):
            continue
        original = load(lesson.root / "storyboard.json", {})
        prior = next((s for s in original.get("scenes", []) if s["scene_id"] == sid), {})
        shared = [r["entity"] for r in prior.get("entity_style_guide", [])
                  if needed.get(r["entity"]) == r["geometry"]]
        source = (lesson.root / row["raw"]).parent / "lesson.py"
        if shared and source.is_file():
            return {"scene_id": sid, "shared_entities": shared, "source": source.read_text()[:24000]}
    return None


def dispatch_diagram_followups(lesson, scenes, facts, blueprint):
    states = lesson.state.data["scenes"]
    diagrams = [scene for scene in scenes if scene["modality_route"] != GENERATIVE
                and scene["scene_id"] in states and not states[scene["scene_id"]].get("passed")]
    diagrams.sort(key=lambda scene: states[scene["scene_id"]].get("l0", {}).get("passed") is True)
    for scene in diagrams:
        sid = scene["scene_id"]
        working = states[sid]
        folder = lesson.root / "scenes" / sid / "diagram_followup"
        prior_ir = load(lesson.root / working["attempt"] / "diagram_ir.json") if working.get("attempt") else None
        contour_retry = bool(prior_ir and align_contour_timing(scene, prior_ir) != prior_ir
                             and any(row["status"] == "FAIL" and row["kind"] in {"contact", "separation"}
                                     for row in working.get("relation_observations", [])))
        if contour_retry:
            folder = folder.parent / "contour_timing_repair"
            previous = load(folder / "evaluation.json", {})
            if previous and not previous.get("video") and not (folder / "compiled_layout.json").exists():
                folder = folder.parent / "contour_timing_only"
        corrected_review = False
        if prior_ir and prior_ir.get("archetype") == "nested_compartments" and (contour_retry or (working.get("l1") or {}).get("verdict") == "REVISE"):
            candidate = load(folder / "evaluation.json", {}) if contour_retry else working
            if candidate.get("l0", {}).get("passed") and (candidate.get("l1") or {}).get("verdict") == "REVISE":
                measured = candidate.get("visual_measurements", {}).get("samples", [])
                recorded = {key for sample in measured for key in sample["geometry"]}
                layers = {row["id"] for row in prior_ir.get("compartments", [])}
                if layers - recorded and lesson.valid_artifact(candidate, "video", "video_sha256"):
                    working = candidate
                    folder = folder.parent / "complete_outline_review"
                    corrected_review = True
        if (folder / "decision.json").exists() and lesson.task.get("budget_overrides", {}).get("video_review_limit", 2) > 2:
            # Carry the most recent independent diagnosis into a new candidate.
            reviewed = load(folder / "evaluation.json", {})
            if reviewed.get("video_sha256") == working.get("video_sha256") and reviewed.get("actionable_fix"):
                working = working | {"actionable_fix": reviewed["actionable_fix"]}
            index = 1
            while (folder.parent / f"additional_repair_{index}" / "decision.json").exists():
                index += 1
            folder = folder.parent / f"additional_repair_{index}"
            corrected_review = False
        details = {"previous_attempt": working.get("attempt"), "attempt": lesson.relative(folder)}
        category = working.get("defect_category")
        route = repair_route(category, scene)
        if category == "LAYOUT" and working["checks"].get("layout") is False:
            route = "overlay"
        if corrected_review:
            route = "l1_schema_recheck"
        check = _repaired_check(category, working)
        reason = None
        if (folder / "decision.json").is_file():
            reason = "followup_limit"
        elif not lesson.models.ledger.remaining("deepseek") and not prior_leader_paths(working) and not contour_retry:
            reason = "deepseek_budget"
        elif not lesson.models.ledger.remaining("qwen", sid, "l1_review"):
            reason = "l1_review_limit_or_budget"
        elif route not in {"manim", "overlay", "l1_schema_recheck"} or not check:
            reason = "no_supported_diagram_repair_route"
        elif route == "overlay" and not working.get("raw"):
            reason = "missing_raw_plate"
        if reason:
            lesson.state.event("diagram_repair_followup", "SKIPPED", details | {"reason": reason}, sid)
            continue
        lesson.state.event("diagram_repair_followup", "SELECTED", details | {"route": route}, sid)
        lesson.state.event("repair_route", "SELECTED", details | {"route": route, "category": category}, sid)
        after = lesson.evaluate(scene | {"visual_morphology_reference": blueprint}, facts, folder, working, route)
        advance = advance_working(working, after, check) or lesson.improves_diagram_l0(working, after) or (
            after["passed"] and all(after["checks"].get(k) is True
                                   for k, v in working["checks"].items() if v is True))
        if after.get("repair_validation") in {"NO_VISUAL_CHANGE", "REGRESSION"}:
            advance = False
        decision = details | {"route": route, "category": category,
                              "repair_validation": after.get("repair_validation"),
                              "working_sha256": working.get("video_sha256"),
                              "candidate_sha256": after.get("video_sha256"),
                              "status": "COMMITTED" if advance else "ROLLED_BACK"}
        if advance:
            lesson.state.commit(sid, after)
        save(folder / "decision.json", decision)
        lesson.state.event("diagram_repair_followup", decision["status"], decision, sid)
