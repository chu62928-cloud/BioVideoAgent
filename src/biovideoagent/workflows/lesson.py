"""Coordinate research, planning, scene production and final release."""
import json
import re
import traceback
from pathlib import Path

import requests
from openai import APIError

from ..agents.planner import Planner
from ..agents.researcher import Researcher
from ..models.gateway import PhaseModels
from ..planning.audit import _grade_plan_audit
from ..planning.guidance import GENERATIVE
from ..planning.style import entity_key, scene_context, scope_entity_style_guide
from ..planning.visual_limits import CapabilityGap
from ..planning.visual_spec import VisualSpecCompiler
from ..rendering.plugins.wan_visual_engine import WanVisualEngine
from ..rendering.overlay_composer import OverlayComposer
from ..retrieval.sources import research_scene_gap
from ..retrieval.textbook_figures import build_morphology_reference, scoped_references
from ..state import digest
from . import assembly as movie_assembly
from . import diagrams, routing, scene_review, visuals
from .artifacts import RunState, advance_working, load, save
from .repair_policy import _repaired_check, l1_schema_needs_recheck, repair_route


class LessonRun:
    """Own one lesson's state and orchestrate its independently testable production stages.

    Methods on this class remain the extension points used by the recovery loop.
    Stage functions receive the live lesson so that a resumed run shares its ledger
    and budget with every rendering route.
    """
    def __init__(self, root, task, models=None):
        self.root, self.task = Path(root), task
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = RunState(self.root)
        self.models = models or PhaseModels(self.root, task["budget"], task.get("budget_overrides"))
        self.wan = WanVisualEngine(self.models.ledger)
        self.overlay = OverlayComposer()
        self.compiler = VisualSpecCompiler(self.ask)
        self.morphology_report = {}
        self.future_generated_scenes = 0
        self.diagram_registry_path = self.root / "diagram_registry.json"

    @property
    def approved_entity_anchors(self):
        return load(self.root / "approved_entity_anchors.json", {})

    def with_entity_anchors(self, scene):
        if scene["modality_route"] != GENERATIVE:
            return scene
        guide = scope_entity_style_guide(scene, scene.get("entity_style_guide", []))
        registry = self.approved_entity_anchors
        anchors = {}
        for item in guide:
            key = entity_key(item["entity"])
            anchor = registry.get(key)
            if anchor and anchor["source_scene_id"] < scene["scene_id"]:
                anchors[key] = anchor
        if anchors:
            self.state.event("entity_visual_anchor", "APPLIED", anchors, scene["scene_id"])
            return scene | {"entity_visual_anchor": anchors}
        return scene

    def register_entity_anchors(self, scene, spec, keyframe, approval):
        if (scene.get("trial_renderer") or scene.get("modality_route") != GENERATIVE or approval.get("passed") is not True
            or approval.get("spatial_topology_pass") is not True
            or approval.get("keyframe_sha256") != digest(keyframe)):
            return
        guide = scope_entity_style_guide(scene, scene.get("entity_style_guide", []))
        eligible = {entity_key(item["entity"]): item for item in guide}
        registry = self.approved_entity_anchors
        added = {}
        rows = approval.get("entity_appearances")
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict) or not isinstance(row.get("entity"), str):
                continue
            key = entity_key(row["entity"])
            if key not in eligible or key in registry or key in added:
                continue
            fields = ("outline_geometry", "layer_order", "material")
            appearance = {field: row.get(field) for field in fields}
            palette = row.get("layer_palette")
            if (not all(isinstance(value, str) and value.strip() for value in appearance.values())
                or not isinstance(palette, list) or not palette or any(
                    not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color) for color in palette)
                or eligible[key]["color"].upper() not in {color.upper() for color in palette}):
                continue
            appearance["layer_palette"] = [color.upper() for color in palette]
            added[key] = {"entity": eligible[key]["entity"], "appearance": appearance,
                          "source_scene_id": scene["scene_id"],
                          "keyframe_sha256": approval["keyframe_sha256"], "approved_spec_sha256": digest(spec)}
        if added:
            save(self.root / "approved_entity_anchors.json", registry | added)
            self.state.event("entity_visual_anchor", "REGISTERED", added, scene["scene_id"])

    def ask(self, purpose, instruction, context):
        scene = context.get("scene", {}).get("scene_id")
        if purpose == "scene_plan_review" and self.morphology_report and context.get("current_proposal"):
            context = self.plan_renderer_evidence(context)
            review = self.models.ask(purpose, instruction, context, scene)
            conflicts = []
            shots = {shot["scene_id"]: shot for shot in context["current_proposal"]["scenes"]}
            for row in context.get("renderer_evidence", {}).get("scenes", []):
                shot = shots[row["scene_id"]]
                if shot.get("visual_scale") == "micro_cellular" and row.get("depicted_scale") == "organ_or_organism":
                    conflicts.append(f"{shot['scene_id']}: The referenced subject is at organ or organism scale. "
                                     "Correct the cellular scale declaration and retain recognizable landmarks "
                                     "in the appropriate schematic or natural view.")
            if conflicts:
                audit = _grade_plan_audit(review)
                return audit | {"decision": "REVISE", "blocker_issues": audit["blocker_issues"] + conflicts}
            return review
        return self.models.ask(purpose, instruction, context, scene)

    def plan_renderer_evidence(self, context):
        board = context["current_proposal"]
        from ..harness.archetypes import ArchetypeRegistry
        registered=ArchetypeRegistry().plugins
        legacy=[shot for shot in board["scenes"] if shot.get("archetype") not in registered]
        if not legacy:
            return context
        refs = []
        pictured = {}
        for shot in legacy:
            paths = scoped_references(shot, self.morphology_report, self.root)
            if paths:
                pictured[shot["scene_id"]] = [digest(path) for path in paths]
                refs.extend(path for path in paths if path not in refs)
        if not refs:
            return context
        brief = {"request": self.task.get("request"), "scenes": legacy, "reference_by_scene": pictured,
                 "ordered_images": [digest(ref) for ref in refs]}
        cache = self.root / "planning_evidence" / (digest({"version": 3, **brief}) + ".json")
        finding = load(cache)
        if finding is None and self.models.ledger.remaining("qwen"):
            try:
                finding = self.models.vision("renderer_suitability",
                    "Assess drawing feasibility from the scripts and the corresponding textbook images. "
                    "Return JSON {scenes:[{scene_id,preferred_renderer:MANIM|WAN,visible_goal,reason,depicted_scale:organ_or_organism|cellular|other,"
                    "required_precise_measurement}]}. Prefer Manim if simple geometry faithfully depicts "
                    "the teaching objective. Consider Wan for recognizable complex shape and deformation. "
                    "Identify conflicting measurement and appearance needs for the planner. "
                    "A label or exact numeric indicator can accompany an unrecognizable drawing. Identify the "
                    "minimum distinguishing profile and landmarks a learner would need without labels. Infer biological "
                    "scale from the subject and references independently of the script scale label and drawing style. "
                    "Explicit contour measurements require bound geometry; arbitrary freeform shapes and "
                    "generated plates cannot currently prove those measurements. Ground each recommendation in an identifiable structure or motion. " + json.dumps(brief),
                    refs[0], None, references=refs[1:])
                rows = finding.get("scenes")
                if (isinstance(rows, list) and len(rows) == len(board["scenes"])
                        and all(isinstance(row, dict) and row.get("preferred_renderer") in {"MANIM", "WAN"}
                                and row.get("depicted_scale") in {"organ_or_organism", "cellular", "other"}
                                and isinstance(row.get("reason"), str) and row["reason"].strip() for row in rows)
                        and {row.get("scene_id") for row in rows} == {shot["scene_id"] for shot in board["scenes"]}):
                    save(cache, finding)
                else:
                    raise ValueError("Missing per-scene visual assessment")
            except PermissionError:
                raise
            except (ValueError, RuntimeError, OSError, APIError, requests.RequestException) as error:
                self.state.event("planning_renderer_evidence", "UNMEASURED", {"reason": str(error)[:300]})
                return context
        if finding is None and not self.models.ledger.remaining("qwen"):
            self.state.event("planning_renderer_evidence", "BUDGET_SKIPPED", {"images": brief["ordered_images"]})
        if finding:
            self.state.event("planning_renderer_evidence", "ASSESSED", {"file": self.relative(cache),
                             "images": brief["ordered_images"]})
            return context | {"renderer_evidence": finding}
        return context

    def run(self):
        from ..planning.visual_intent import freeze_visual_intent
        from ..review.blind_fidelity import (
            REPORT_NAME,
            bound_pass,
            fidelity_status,
            read_report,
        )
        from ..review.evidence_review import EvidenceHold, verify

        previous = load(self.root / "result.json", {})
        if previous.get("task_state") == "TERMINAL_FAILED":
            return previous
        if (previous.get("task_state") == "TERMINAL_APPROVED" and previous.get("video_path")
                and self.valid_artifact(previous, "video_path", "video_sha256")):
            sha = previous["video_sha256"]
            if bound_pass(read_report(self.root), sha):
                return previous
            # A legacy movie needs the current upstream evidence checks too.
            self.state.finish(previous | {"task_state": "RESUMABLE", "release_approved": False,
                                          "release_status": "EVIDENCE_REVIEW_REQUIRED",
                                          "acceptance_status": "REVISE", "artifact_class": "UNVERIFIED_DRAFT"})
        stage, failure, video, media = "research", None, None, None
        try:
            facts = Researcher().run(self.root, self.task, self.ask, self.state.event)
            stage = "planning"
            intent = freeze_visual_intent(self.root, self.task["request"], facts, self.ask, self.state.event)
            if not facts.get("claims"):
                from ..harness.archetypes import ArchetypeRegistry
                from ..planning.visual_limits import check_visual_intent_capabilities
                check_visual_intent_capabilities(intent, ArchetypeRegistry().capability_manifest())
            verify(self.root, self.task["request"], facts, intent, self.ask, self.state.event, phase="intent")
            self.morphology_report = build_morphology_reference(self.root, self.task, facts, self.models, self.state.event)
            blueprint = self.morphology_report["visual_morphology_reference"]
            storyboard = Planner(self.ask, self.state.event).run(
                self.root, self.task, facts, intent, blueprint
            )
            stage = "render_and_review"
            storyboard = self.active_storyboard(storyboard)
            from .production import dispatch
            managed = dispatch(self,storyboard,facts)
            if managed is not None:
                return managed
            scenes = list(storyboard["scenes"])
            ledger = self.models.ledger
            try:
                for index, scene in enumerate(scenes):
                    pending = [later for later in scenes[index+1:] if not self.state.data["scenes"]
                               .get(later["scene_id"], {}).get("video")]
                    generated = sum(later["modality_route"] == GENERATIVE for later in pending)
                    ledger.first_pass_reserve = {"deepseek": len(pending) * 2 + generated,
                                                 "qwen": len(pending) + generated,
                                                 "wan_t2i": generated, "wan_i2v": generated}
                    ledger.protected_scenes = [later["scene_id"] for later in pending]
                    self.future_generated_scenes = generated
                    self.run_scene(self.with_entity_anchors(scene | {"visual_morphology_reference": blueprint}),
                                   facts, first_pass=True)
            finally:
                ledger.first_pass_reserve = {}
                self.future_generated_scenes = 0
            for scene in sorted(scenes, key=lambda row: bool(self.state.data["scenes"]
                                .get(row["scene_id"], {}).get("video"))):
                self.run_scene(self.with_entity_anchors(scene | {"visual_morphology_reference": blueprint}), facts)
            self.dispatch_diagram_followups(scenes, facts, blueprint)
            storyboard = self.try_diagram_replacements(storyboard, facts, blueprint)
            scenes = self.try_generated_replacements(storyboard, facts, blueprint)["scenes"]
            if any(self.state.data["scenes"].get(s["scene_id"], {}).get("video") for s in scenes):
                stage = "stitch"
                video, media = self.stitch(scenes)
                if media.get("continuity") and not media["continuity"]["passed"]:
                    video, media = self.repair_cuts(scenes, facts, blueprint, video, media)
        except EvidenceHold as error:
            issue = error.report
            outcome = {"task_state": "RESUMABLE", "release_status": issue["status"], "release_approved": False,
                       "failure": {"stage": issue["phase"], "reason": str(error),
                                   "issues": [{k: v for k, v in i.items() if k != "candidate_sources"}
                                              for i in issue["issues"]]},
                       "cost": self.models.ledger.summary()}
            self.state.event("science_review", issue["status"], outcome["failure"])
            self.state.finish(outcome)
            return outcome
        except CapabilityGap as error:
            outcome = {"task_state": "RESUMABLE", "release_status": "CAPABILITY_GAP",
                       "release_approved": False, "generation_status": "NOT_RENDERED",
                       "failure": {"stage": stage, "reason": str(error), **error.details},
                       "cost": self.models.ledger.summary()}
            self.state.event(stage, "CAPABILITY_GAP", outcome["failure"])
            self.state.finish(outcome)
            return outcome
        except Exception as error:
            failure = {"stage": stage, "type": type(error).__name__, "reason": str(error)[:1400]}
            self.state.event(stage, "FAILED", failure)
            (self.root / "failure_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        if (media or {}).get("blind_fidelity", {}).get("verdict") in ("FAIL", "UNMEASURED"):
            fidelity = media["blind_fidelity"]
            failure = {"stage": "blind_fidelity_review", "reason": fidelity_status(fidelity), "report": REPORT_NAME}
        working = self.state.data["scenes"]
        approved = bool(video and video.name == "final_video.mp4" and working and
                        all(candidate["passed"] and candidate.get("l0", {}).get("passed") is True
                            and candidate.get("l1", {}).get("verdict") == "PASS"
                            for candidate in working.values()))
        fallback = any(candidate.get("render_mode") == "FALLBACK_ANIMATED_KEYFRAME"
                       for candidate in working.values())
        terminal_failure = not approved and self.models.ledger.remaining("deepseek") == 0 and not video
        outcome = {
            "task_state": "TERMINAL_APPROVED" if approved else
                          "TERMINAL_FAILED" if terminal_failure else "RESUMABLE",
            "release_status": failure["reason"] if failure and failure["stage"] == "blind_fidelity_review" else
                              "FALLBACK_APPROVED" if approved and fallback else
                              "VIDEO_APPROVED" if approved else "VIDEO_CANDIDATE" if video else "RENDER_FAILED",
            "generation_status": "RENDERED" if video else "NOT_RENDERED",
            "release_approved": approved,
            "acceptance_status": "VIDEO_APPROVED" if approved and not fallback else "REVISE",
            "artifact_class": ("APPROVED" if approved else "UNVERIFIED_DRAFT" if video else None),
            "video_path": video.name if video else None, "video_sha256": digest(video) if video else None,
            "media": media, "failure": failure, "scenes": working,
            "cost": self.models.ledger.summary(),
        }
        self.state.finish(outcome)
        return outcome

    def try_diagram_replacements(self, board, facts, blueprint):
        return routing.try_diagram_replacements(self, board, facts, blueprint)

    def try_generated_replacements(self, board, facts, blueprint):
        return routing.try_generated_replacements(self, board, facts, blueprint)

    def geometry_reference(self, scene):
        return routing.geometry_reference(self, scene)

    def dispatch_diagram_followups(self, scenes, facts, blueprint):
        return routing.dispatch_diagram_followups(self, scenes, facts, blueprint)

    def ask_diagram_code(self, purpose, prompt, inputs, sid, recovery):
        try:
            return self.ask(purpose, prompt, inputs)["code"]
        except ValueError as error:
            if ("No complete diagram code object" not in str(error)
                and "MODEL_OUTPUT_TRUNCATED" not in str(error)) or recovery["used"]:
                raise
            if not self.models.ledger.remaining("deepseek"):
                raise
            recovery["used"] = True
            self.state.event("diagram_code_format_retry", "SELECTED", {"purpose": purpose, "error": str(error)}, sid)
        instruction = ("Return only one complete Markdown fenced Python code block containing "
                       "class Lesson(Scene):. Include imports and the whole construct method. "
                       "Do not return JSON, commentary, or incomplete code.")
        _, separator, rules = prompt.partition("TEXT ALLOWLIST")
        revised = instruction + ("\nTEXT ALLOWLIST" + rules if separator else "\n" + prompt)
        return self.ask(purpose, revised, inputs | {"format_retry": True})["code"]

    def valid_artifact(self, candidate, path_key, digest_key):
        path = self.root / candidate[path_key]
        return path.is_file() and candidate.get(digest_key) == digest(path)

    def run_scene(self, scene, facts, *, first_pass=False):
        sid = scene["scene_id"]
        working = self.state.data["scenes"].get(sid)
        if working and (not working.get("video")
                        or not self.valid_artifact(working, "video", "video_sha256")):
            working = None
        width_rule = scene.get("observable_contract", {}).get("relative_width")
        if working and working.get("passed") and width_rule and working.get("relative_width", {}).get("requirement") != width_rule:
            directory = self.root / "scenes" / sid / ("width_recheck_" + digest([working["video_sha256"], width_rule])[:16])
            working = self.evaluate(scene, facts, directory, working, "relation_recheck")
            self.state.commit(sid, working)
        if working and working["passed"]:
            required = scene.get("observable_contract", {}).get("visible_relations")
            if required and working.get("l0", {}).get("visible_relation_contract") != digest([required,scene.get("entity_style_guide", [])]):
                directory = self.root / "scenes" / sid / ("relation_recheck_" + digest([working["video_sha256"],required,scene.get("entity_style_guide", [])])[:16])
                checked = self.evaluate(scene, facts, directory, working, "relation_recheck")
                self.state.commit(sid, checked)
                return checked
            canvas = (working.get("l0") or {}).get("in_canvas") or {}
            if (working.get("render_mode") == "MANIM" and working.get("diagram_pipeline") != "ir_compiler"
                    and scene.get("entity_style_guide") and "paint_audit_version" not in canvas and working.get("attempt")):
                directory = self.root / "scenes" / sid / ("paint_recheck_" + working["video_sha256"][:16])
                checked = self.evaluate(scene, facts, directory, working, "revalidate_code")
                self.state.commit(sid, checked)
                return checked
            return working
        scene_dir = self.root / "scenes" / sid
        if (working and not first_pass and working.get("render_mode") == "DEGRADED_STATIC"
                and scene["modality_route"] == GENERATIVE and self.wan_slots("wan_i2v", sid)):
            source = self.root / working["attempt"]
            rejections = [load(path, {}) for path in source.glob("i2v_*/rejected.json")]
            recovery = scene_dir / "billing_recovery"
            if (any(row.get("provider_code") == "INSUFFICIENT_BALANCE_FOR_POSTPAY_ORDER" for row in rejections)
                    and self.approved_keyframe(source)[0] and not (recovery / "evaluation.json").exists()):
                recovered = self.evaluate(scene, facts, recovery, working, "billing_recovery")
                if recovered.get("render_mode") == "WAN_I2V" and recovered.get("video"):
                    self.state.commit(sid, recovered)
                    return recovered
        if first_pass:
            if working:
                return working
            initial = self.evaluate(scene, facts, scene_dir / "initial", load(scene_dir / "prior_feedback.json"))
            self.state.commit(sid, initial)
            self.state.event("first_pass", "EVALUATED", {"video": initial.get("video"),
                             "protected_scenes": getattr(self.models.ledger, "protected_scenes", [])}, sid)
            return initial
        if working and l1_schema_needs_recheck(working, scene) and (
            self.models.ledger.remaining("qwen", sid, "l1_review")
        ):
            recheck = scene_dir / "l1_schema_recheck"
            prior = recheck / "prior_evaluation.json"
            if not prior.exists():
                save(prior, working)
                self.state.event("l1_schema_recheck", "SELECTED",
                                 {"video_sha256": working["video_sha256"]}, sid)
            reviewed = self.evaluate(scene, facts, recheck, working, "l1_schema_recheck")
            if reviewed["passed"] and reviewed["video_sha256"] == working["video_sha256"]:
                self.state.commit(sid, reviewed)
                return reviewed
        base_folder = scene_dir / "initial"
        seed = load(scene_dir / "prior_feedback.json")
        initial = self.evaluate(scene, facts, base_folder, seed)
        if (scene["modality_route"] != GENERATIVE and initial.get("defect_category") == "CODE"
            and not initial.get("video") and not (base_folder / "retry.json").exists()):
            # Persist a separate bounded syntax/runtime correction; keep the rejected source.
            retry = scene_dir / "preflight_repair"
            initial = self.evaluate(scene, facts, retry, initial, "manim")
            save(base_folder / "retry.json", {"attempt": initial["attempt"]})
        elif scene["modality_route"] != GENERATIVE and (base_folder / "retry.json").exists():
            retry = load(base_folder / "retry.json")
            initial = load(self.root / retry["attempt"] / "evaluation.json", initial)
        if not working:
            working = initial
            self.state.commit(sid, initial)
        if working["passed"]:
            return working
        folder = scene_dir / "repair_1"
        if (folder / "decision.json").exists() and working["defect_category"] == "CODE":
            recovered = (self.recover_valid_diagram(scene, facts, scene_dir, working)
                         or self.recover_provider_code(scene, facts, scene_dir, working))
            if recovered:
                working = recovered
                if working["passed"]:
                    return working
                folder = scene_dir / "repair_2"
        elif working.get("attempt", "").endswith("/code_revalidation"):
            folder = scene_dir / "repair_2"
        if (working.get("video") and working.get("l1", {}).get("verdict") in {"REVISE", "UNCERTAIN"}
            and self.models.ledger.remaining("qwen", sid, "l1_review") > 0
            and not working.get("attempt", "").endswith("/initial")):
            folder = scene_dir / "l1_repair"
        category = working.get("defect_category")
        route = repair_route(category, scene)
        if category == "LAYOUT" and working["checks"].get("layout") is False:
            route = "overlay"
        before_key = _repaired_check(category, working)
        if not route or not before_key:
            return working
        failure_feedback = None
        if (folder / "decision.json").exists():
            rejected = load(folder / "evaluation.json", {})
            geometry_only = (
                category == "LAYOUT" and working["checks"].get("in_canvas_layout") is False
                and all(value is True for key, value in working["l0"]["checks"].items()
                        if key != "in_canvas_layout")
                and self.models.ledger.remaining("deepseek")
            )
            if route == "manim" and rejected.get("video") and geometry_only:
                folder = scene_dir / "canvas_repair"
                if rejected["attempt"] != working["attempt"]:
                    failure_feedback = {
                        "actionable_fix": f"{working['actionable_fix']}\n"
                                          f"Prior repair failed with: {rejected.get('actionable_fix', '')}",
                        "attempt": rejected["attempt"],
                    }
            elif route != "manim" or rejected.get("video"):
                return working
            elif folder.name == "repair_2" and (rejected.get("actionable_fix") or "").startswith("Unsupported Manim"):
                folder = scene_dir / "repair_3"
                feedback = rejected.get("actionable_fix")
                failure_feedback = {"actionable_fix": f"{working['actionable_fix']}\nLatest rejection: {feedback}",
                                    "attempt": rejected["attempt"]}
            elif category == "CODE" and not working.get("video"):
                folder = scene_dir / "contract_repair"
                new_source = (folder / "decision.json").exists()
                if new_source:
                    folder = scene_dir / "fresh_code_repair"
                runtime = load(folder / "evaluation.json", {})
                if ((folder / "decision.json").exists() and runtime.get("actionable_fix")
                    and not runtime.get("video") and (folder / "probe.log").exists()):
                    folder = scene_dir / "runtime_repair"
                failures = [load(p, {}) for p in sorted(scene_dir.glob("*/evaluation.json"))
                            if p.parent != folder]
                latest_code = next((item for item in reversed(failures) if item.get("attempt")
                                    and (self.root / item["attempt"] / "lesson.py").exists()), working)
                notes = list(dict.fromkeys(str(item.get("actionable_fix") or item.get("review_error"))
                             for item in failures if not item.get("passed")))
                if folder.name == "runtime_repair":
                    detail = load(scene_dir / "fresh_code_repair/evaluation.json", {})
                    latest_code = detail if detail.get("attempt") else latest_code
                    stderr_path = scene_dir / "fresh_code_repair/probe.log"
                    from ..rendering.diagram_renderer import render_error
                    specific = render_error(stderr_path.read_text(encoding="utf-8", errors="replace"))
                    notes = [specific] + notes[-5:]
                    new_source = False
                failure_feedback = {"actionable_fix": "Correct these distinct validator failures: " + " | ".join(notes),
                                    "attempt": latest_code["attempt"], "fresh_generation": new_source}
            else:
                return working
            if (folder / "decision.json").exists():
                return working
        if category == "EVIDENCE":
            context = scene_context(scene, facts) | {"repair_feedback": working.get("actionable_fix")}
            try:
                supplement = research_scene_gap(folder, self.task, context, self.ask)
            except PermissionError:
                raise
            except (ValueError, RuntimeError, KeyError, OSError, APIError, requests.RequestException) as error:
                supplement = {"passed": False, "review": {"reason": str(error)[:500]}}
            self.state.event("repair_route", "EVIDENCE_GAP", supplement["review"], sid)
            if not supplement["passed"]:
                save(folder / "decision.json", {"status": "FROZEN_FACT_REVIEW_REQUIRED", "route": route})
                return working
        decision = {"route": route, "category": category, "working_sha256": working.get("video_sha256")}
        self.state.event("repair_route", "SELECTED", decision, sid)
        after = self.evaluate(scene, facts, folder, working | (failure_feedback or {}), route)
        advance = advance_working(working, after, before_key) or self.improves_diagram_l0(working, after) or (
            after["passed"] and not working["passed"] and
            all(after["checks"].get(k) is True for k, v in working["checks"].items() if v is True))
        if after.get("repair_validation") in {"NO_VISUAL_CHANGE", "REGRESSION"}:
            advance = False
        decision.update(status="COMMITTED" if advance else "ROLLED_BACK",
                        repair_validation=after.get("repair_validation"),
                        candidate_sha256=after.get("video_sha256"))
        if advance:
            self.state.commit(sid, after)
        if (scene["modality_route"] == GENERATIVE and not after["passed"]
            and not self.wan_slots("wan_i2v", sid) and after.get("render_mode") != "DEGRADED_STATIC"):
            self.evaluate(scene, facts, scene_dir / "degraded_static", after, "degraded_static")
        save(folder / "decision.json", decision)
        self.state.event("repair_route", decision["status"], decision, sid)
        return after if advance else working

    def recover_provider_code(self, scene, facts, scene_dir, working):
        return diagrams.recover_provider_code(self, scene, facts, scene_dir, working)

    def recover_valid_diagram(self, scene, facts, scene_dir, working):
        return diagrams.recover_valid_diagram(self, scene, facts, scene_dir, working)

    def prior_repair_errors(self, folder):
        return diagrams.prior_repair_errors(self, folder)

    def improves_diagram_l0(self, before, after):
        return diagrams.improves_diagram_l0(self, before, after)

    def prior_cut_state(self, scene):
        return diagrams.prior_cut_state(self, scene)

    def generate_diagram_ir(self, scene, facts, folder, before):
        return diagrams.generate_diagram_ir(self, scene, facts, folder, before)

    def evaluate(self, scene, facts, folder, before=None, route=None):
        return scene_review.evaluate(self, scene, facts, folder, before, route)

    def choose_diagram_repair(self, scene, facts, before, source, folder):
        return scene_review.choose_diagram_repair(self, scene, facts, before, source, folder)

    def generate_distinct_repair(self, prompt, inputs, prior_code, folder, sid):
        return scene_review.generate_distinct_repair(self, prompt, inputs, prior_code, folder, sid)

    def continuity_keyframe(self, scene, folder):
        return visuals.continuity_keyframe(self, scene, folder)

    def wan_slots(self, provider, sid):
        return visuals.wan_slots(self, provider, sid)

    def generate_visual(self, scene, facts, folder, before, repair=False):
        return visuals.generate_visual(self, scene, facts, folder, before, repair)

    @staticmethod
    def needs_topology_revision(before):
        return visuals.needs_topology_revision(before)

    def fallback(self, sid, scene, folder, key, reason, *, approval=None):
        return visuals.fallback(self, sid, scene, folder, key, reason, approval=approval)

    @staticmethod
    def approved_keyframe(folder):
        return visuals.approved_keyframe(folder)

    def relative(self, path):
        return path.relative_to(self.root).as_posix()

    def save_candidate(self, scene, folder, record):
        pipeline = load(folder / "diagram_pipeline.json", {})
        record = record | {"attempt": self.relative(folder), "scene_id": scene["scene_id"]}
        if pipeline:
            record.update(diagram_pipeline=pipeline["pipeline"], diagram_archetype=pipeline.get("archetype"),
                          diagram_ir=pipeline.get("ir"))
        save(folder / "evaluation.json", record)
        self.state.event("scene_evaluation", "PASS" if record["passed"] else "REVISE", record, scene["scene_id"])
        return record

    def active_storyboard(self, board):
        revisions = []
        for record in self.state.data["scenes"].values():
            revisions.extend(record.get("plan_revision_history", []))
            if record.get("approved_cut_revision"):
                revisions.append(record["approved_cut_revision"])
        by_parent = {r["parent_sha256"]: r for r in revisions}
        while revision := by_parent.pop(digest(board), None):
            board = load(self.root / revision["file"])
            if digest(board) != revision["sha256"] or board["review"]["decision"] != "PASS":
                raise ValueError("Approved plan revision no longer matches its storyboard")
        return board

    def repair_cuts(self, scenes, facts, blueprint, video, media):
        return movie_assembly.repair_cuts(self, scenes, facts, blueprint, video, media)

    def stitch(self, scenes, *, replacements=None, assembly=None):
        return movie_assembly.stitch(self, scenes, replacements=replacements, assembly=assembly)

    def missing_scene_card(self, scene):
        return movie_assembly.missing_scene_card(self, scene)
