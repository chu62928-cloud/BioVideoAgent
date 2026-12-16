"""Orchestrate research, planning, production and release for one lesson."""
import json
import re
import traceback
from subprocess import TimeoutExpired
from pathlib import Path
from copy import deepcopy

import requests
from openai import APIError

from ..review.annotation_repair import apply_positions, apply_source_edits, positions
from ..legacy.code2video_adapter import probe
from ..rendering.diagram_compiler import compile_diagram_ir_to_manim
from ..renderers.flow_chain import FLOW_PROMPT, LayoutConflict, compile_flow
from ..rendering.diagram_ir import IR_PROMPT, SharedDiagramRegistry, diagram_presentation
from ..rendering.diagram_renderer import (SHAPES, diagram_prompt, normalized_code_sha256, preflight_diagram_contract, render_diagram,
                               unwrap_code_fence, validate_manim)
from ..rendering.overlay_composer import OverlayComposer, encode_args, ffmpeg, symbol_legend
from ..review.relative_width import audit as audit_relative_width
from ..agents.reviewer import contact_sheet, critic, l0_check, l0_feedback, sample_sheet, visual_measurements, repair_sheet, full_review_sheet
from ..review.scene_relations import align_contour_timing, check_compiled_states, compiled_relations, comparison, observations, prior_leader_paths
from ..retrieval.event_references import attach_events
from ..agents.planner import CapabilityGap, DIAGRAM, MACRO, GENERATIVE, entity_key, Planner, scene_context, scope_entity_style_guide
from ..state import digest
from ..models.transport import http_status
from ..models.gateway import BudgetExhausted, PhaseModels, decode_diagram_response
from ..retrieval.textbook_figures import build_morphology_reference, scoped_references
from ..agents.researcher import Researcher
from ..retrieval.sources import research_scene_gap
from ..planning.renderer_choice import SUITABILITY, generation_available, proposed_scene
from ..agents.planner import PLAN_AUDIT, validate_plan, _grade_plan_audit
from .cut_revision import revise_cut_plan
from .cut_state import closing_state, inherit_opening, observed_positions
from .video_continuity import observed_indicator, review_cuts
from .artifacts import RunState, TERMINAL, advance_working, load, save
from ..shared_paths import GUIDANCE as SHARED_PATH_GUIDANCE, compile_paths
from ..review.visible_relations import measure_video
from ..planning.visual_spec import VisualSpecCompiler
from ..renderers.wan_visual_engine import (WanError, WanVisualEngine, compact_retry_needed,
                                review_keyframe, wan_error_details)

NO_APPROVED_KEYFRAME = "No morphology and topology approved Wan keyframe:"

ROUTING = {"LAYOUT": "overlay", "CODE": "manim", "MORPHOLOGY": "visual_spec",
           "MOTION": "visual_spec", "EVIDENCE": "research"}


def repair_route(category, scene):
    if category in {"MORPHOLOGY", "MOTION", "LAYOUT"} and scene["modality_route"] != GENERATIVE:
        return "manim"
    return ROUTING.get(category)


def _repaired_check(category, before):
    if before["checks"].get("relative_width") is False:
        return "relative_width"
    if before["checks"].get("visible_relations") is False:
        return "visible_relations"
    if before["checks"].get("rendered_relations") is False:
        return "rendered_relations"
    return {"LAYOUT": "in_canvas_layout" if before["checks"].get("in_canvas_layout") is False else
                      "visual_clarity_pass" if before["checks"].get("visual_clarity_pass") is False else
                      "no_embedded_text_pass" if before["checks"].get("no_embedded_text_pass") is False else
                      "layout" if before["checks"].get("layout") is False else "visual_layout",
            "CODE": "decode_and_duration", "MORPHOLOGY": "morphology_pass",
            "MOTION": "motion" if before["checks"].get("motion") is False else
                      "continuity" if before["checks"].get("continuity") is False else "mechanism_pass",
            "EVIDENCE": "evidence"}.get(category)


def l1_schema_needs_recheck(candidate, scene):
    review = candidate.get("l1", {})
    checks = review.get("checks", {})
    visual_flag = "no_embedded_text_pass" if scene["modality_route"] == GENERATIVE else "visual_clarity_pass"
    return (candidate.get("l0", {}).get("passed") is True and review.get("verdict") == "UNCERTAIN"
            and any(type(checks.get(field)) is not bool
                    for field in ("morphology_pass", "mechanism_pass", visual_flag)))


class IdenticalDiagram(ValueError):
    """The audited compiler inputs resolve to the same animation."""


class LessonRun:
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
        from ..review.blind_fidelity import REPORT_NAME, bound_pass, fidelity_status, read_report
        from ..planning.visual_intent import freeze_visual_intent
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
                from ..agents.planner import check_visual_intent_capabilities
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
        for index, scene in enumerate(board["scenes"]):
            sid = scene["scene_id"]
            working = self.state.data["scenes"].get(sid, {})
            rule = scene.get("observable_contract", {}).get("relative_width")
            if (self.task.get("backend", "auto") != "auto" or scene["modality_route"] != GENERATIVE
                    or working.get("passed") or not rule or scene.get("verified_events")
                    or scene.get("continuity_from_scene_id") or scene.get("renderer_fallback")
                    or any(s.get("continuity_from_scene_id") == sid for s in board["scenes"])):
                continue
            evidence = {}
            for path in sorted((self.root / "scenes" / sid).glob("*/evaluation.json")):
                row = load(path)
                width = row.get("relative_width", {})
                if (row.get("render_mode") == "WAN_I2V" and width.get("status") == "REVISE"
                        and width.get("requirement") == rule and row.get("raw")
                        and (self.root / row["raw"]).is_file() and digest(self.root / row["raw"]) == width["raw_sha256"]):
                    evidence[width["raw_sha256"]] = {"attempt": row["attempt"], "fix": row["actionable_fix"]}
            if len(evidence) < 2:
                continue
            folder = self.root / "scenes" / sid / ("diagram_switch_" + digest([board, facts, self.task.get("request"), evidence])[:16])
            folder.mkdir(parents=True, exist_ok=True)
            try:
                path = folder / "storyboard.json"
                choice = load(folder / "decision.json")
                if choice is None:
                    choice = self.ask("renderer_suitability", """Determine whether a schematic preserves the original
teaching objective. Return JSON {decision:TRY_DIAGRAM|KEEP_FOOTAGE,reason:string,design:string,labels:[string]}.
Infer the learning objective from the request and frozen claims. A chosen camera angle or the initial renderer alone does not establish a requirement for real footage. If observation of natural appearance, specimen identity, actual movement or reference footage is essential,
choose KEEP_FOOTAGE. For a mechanism that can be illustrated, describe a recognizable single schematic
view and its visible cause and response. Use neutral English structure names only. Omit results, direction, actions and parenthetical qualifiers from every label. Preserve every requirement,
timing, claim, scale of the subject and the sampled relative-width test.""",
                        {"request": self.task.get("request"), "scene": scene, "frozen_claims": facts["claims"],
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
                    response = self.ask("scene_plan_review", """Return JSON {decision:PASS|REVISE,blocker_issues:[string],minor_notes:[string]}. Independently assess this post-render substitution using the measured failures. An organ may be shown schematically for a mechanism objective. Check whether the schematic fully preserves the original teaching objective, observable contract,
neighboring cuts and request, including appearance and observational requirements. Reject if live
observation is required or the schematic cannot demonstrate any original requirement.""",
                        {"task": self.task, "fact_sheet": facts, "original_scene": scene, "measured_failures": evidence, "current_proposal": candidate})
                    if response.get("decision") != "PASS":
                        self.state.event("diagram_switch", "PLAN_REJECTED", response, sid)
                        continue
                    proposal = candidate | {"review": _grade_plan_audit(response)}
                    save(path, proposal)
                if proposal["review"]["decision"] != "PASS":
                    continue
                prepared = proposal["scenes"][index] | {"visual_morphology_reference": blueprint}
                after = self.evaluate(prepared, facts, folder)
                if (not after.get("passed") and after.get("video") and after.get("actionable_fix")
                        and after.get("defect_category") in {"MOTION", "MORPHOLOGY", "LAYOUT"}):
                    after = self.evaluate(prepared, facts, folder / "repair", after, "manim")
                if after.get("relative_width", {}).get("status") in {"REVISE", "UNMEASURED"} and after.get("diagram_pipeline") == "ir_compiler":
                    after = self.evaluate(prepared, facts, folder / "geometry_repair", after, "width_geometry_repair")
                if (after.get("render_mode") != "MANIM" or not after.get("passed")
                        or after.get("relative_width", {}).get("status") != "PASS"
                        or after.get("l0", {}).get("passed") is not True or after.get("l1", {}).get("verdict") != "PASS"):
                    self.state.event("diagram_switch", "ROLLED_BACK", {"attempt": after.get("attempt")}, sid)
                    continue
                binding = {"file": self.relative(path), "sha256": digest(proposal), "parent_sha256": digest(board)}
                self.state.commit(sid, after | {"approved_cut_revision": binding})
                board = proposal
                self.state.event("diagram_switch", "ACCEPTED", binding, sid)
            except PermissionError:
                raise
            except (ValueError, RuntimeError, OSError, APIError, requests.RequestException) as error:
                self.state.event("diagram_switch", "FAILED", {"reason": str(error)[:600]}, sid)
        return board

    def try_generated_replacements(self, board, facts, blueprint):
        for index, scene in enumerate(board["scenes"]):
            sid = scene["scene_id"]
            working = self.state.data["scenes"].get(sid, {})
            ledger = self.models.ledger
            if not working or working.get("passed") or scene["modality_route"] == GENERATIVE:
                continue
            if not ledger.remaining("qwen") and not ledger.remaining("deepseek"):
                continue
            # Preserve the measurable contract. A generative plate has no object masks.
            precise = any(r.get("kind") in {"contact", "separation", "leader"}
                          for r in scene.get("observable_contract", {}).get("relations", []))
            root = self.root / "scenes" / sid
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
                        and row.get("actionable_fix") and self.valid_artifact(row, "video", "video_sha256")):
                    item = {key: row[key] for key in ("attempt", "video_sha256", "actionable_fix")}
                    if overlaps:
                        item["painted_overlaps"] = overlaps
                    evidence.append(item)
            # A structured capability rejection plus a verified freeform visual
            # failure also establishes that both low-cost routes were tried.
            freeform_failure = any(load(self.root / item["attempt"] / "diagram_pipeline.json", {}).get(
                "pipeline") == "fallback_freeform" for item in evidence)
            if not evidence or (len({row["video_sha256"] for row in evidence}) < 2 and not freeform_failure
                                and not any(item.get("painted_overlaps") for item in evidence)):
                continue
            refs = scoped_references(scene, self.morphology_report, self.root)
            folder = root / ("renderer_switch_" + digest([board, evidence, [digest(ref) for ref in refs]])[:16])
            paid = not precise and not scene.get("observable_contract", {}).get("visible_relations") and generation_available(scene, board, self.task, ledger)
            # Regenerate the evidence board from the hash-verified movie rather than
            # accepting an unrelated or manually replaced contact sheet.
            visual = next((item for item in reversed(evidence)
                           if (self.root / item["attempt"] / "contact_sheet.jpg").is_file() or item.get("painted_overlaps")), None)
            if visual:
                folder.mkdir(parents=True, exist_ok=True)
                original = load(self.root / visual["attempt"] / "evaluation.json")
                try:
                    image = sample_sheet(self.root / original["video"], scene, folder / "route_frames.jpg")
                except PermissionError:
                    raise
                except (ValueError, RuntimeError, OSError, TimeoutExpired) as error:
                    self.state.event("renderer_switch", "UNMEASURED", {"reason": str(error)[:400]}, sid)
                    continue
                source = self.root / visual["attempt"] / "model_lesson.py"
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
                            self.state.event("renderer_switch", "BUDGET_SKIPPED", {"reason": "visual selection quota"}, sid)
                            continue
                        instruction += (" Inspect image 1, actual frames from pictured_attempt. Compare any "
                                        "following textbook image for recognizable contours. Inspect the supplied "
                                        "script and measured overlap. Explain which visible defect this choice addresses.")
                        choice = self.models.vision("renderer_suitability", instruction + "\n" + json.dumps(context),
                                                    image, sid, references=refs)
                        choice = choice | {"frames_sha256": digest(image), "video_sha256": visual["video_sha256"],
                                           "reference_sha256": [digest(ref) for ref in refs]}
                    else:
                        choice = self.ask("renderer_suitability", instruction,
                                          {"scene": scene, "attempts": evidence, "facts": facts, "wan_available": paid})
                    save(decision_path, choice)
                if choice.get("decision") not in {"TRY_WAN", "KEEP_MANIM"} or choice.get("failed_attempt") not in {
                        item["attempt"] for item in evidence}:
                    self.state.event("renderer_switch", "UNMEASURED", choice, sid)
                    continue
                if choice["decision"] == "TRY_WAN" and not paid:
                    self.state.event("renderer_switch", "WAN_UNAVAILABLE", {
                        "reason": "required_object_measurement" if precise else "backend_duration_or_budget",
                        "recommendation": choice}, sid)
                replacement = proposed_scene(scene, choice, evidence) if paid else None
                if replacement is None:
                    self.state.event("renderer_switch", "MANIM_REPAIR", choice, sid)
                    fix = choice.get("manim_fix")
                    if (isinstance(fix, str) and fix.strip() and ledger.remaining("deepseek") and ledger.remaining("qwen", sid, "l1_review")
                            and choice.get("failed_attempt") in {item["attempt"] for item in evidence}
                            and working.get("attempt")):
                        # This is the final cheap candidate; a cached evaluation also binds retries on resume.
                        cited = load(self.root / choice["failed_attempt"] / "evaluation.json")
                        baseline = cited | {"actionable_fix": fix}
                        diagram_scene = scene | {"visual_morphology_reference": blueprint}
                        after = self.evaluate(diagram_scene, facts, folder / "manim", baseline, "manim")
                        if (after.get("passed") and after.get("l0", {}).get("passed")
                                and after.get("l1", {}).get("verdict") == "PASS"):
                            self.state.commit(sid, after)
                    continue
                path = folder / "storyboard.json"
                proposal = load(path)
                if proposal is None:
                    candidate = deepcopy(board)
                    candidate["scenes"][index] = replacement
                    validated = validate_plan(candidate, facts, self.task["duration"], self.task["backend"],
                                              self.task.get("scene_max_duration"),
                                              budget_config=self.task.get("budget_overrides"),
                                              duration_range=board.get("duration_range"),
                                              reviewed_fallbacks={s["scene_id"] for s in candidate["scenes"]
                                                                 if s.get("renderer_fallback")})
                    candidate["scenes"][index] = attach_events(validated["scenes"][index], scene.get("verified_events", [])) | {"renderer_fallback": replacement["renderer_fallback"]}
                    candidate.pop("review", None)
                    audit = _grade_plan_audit(self.ask("scene_plan_review", PLAN_AUDIT +
                        "\nVerify every frozen claim and motion can be demonstrated by this paid route. "
                        "Reject essential exact symbols or required labels that the new plate cannot deliver.",
                        {"task": self.task, "fact_sheet": facts, "current_proposal": candidate,
                         "original_scene": scene, "renderer_decision": choice}))
                    proposal = candidate | {"review": audit}
                    save(path, proposal)
                if proposal["review"]["decision"] != "PASS":
                    self.state.event("renderer_switch", "PLAN_REJECTED", proposal["review"], sid)
                    continue
                prepared = self.with_entity_anchors(proposal["scenes"][index] |
                                                    {"visual_morphology_reference": blueprint, "trial_renderer": True})
                after = self.evaluate(prepared, facts, folder)
                if (after.get("render_mode") != "WAN_I2V" or not after.get("passed")
                        or not after.get("l0", {}).get("passed") or after.get("l1", {}).get("verdict") != "PASS"):
                    self.state.event("renderer_switch", "ROLLED_BACK", {"attempt": self.relative(folder)}, sid)
                    continue
                key, approval = self.approved_keyframe(folder)
                if key:
                    spec = load(key.parent / "approved_spec.json")
                    if spec:
                        self.register_entity_anchors(proposal["scenes"][index], spec, key, approval)
                binding = {"file": self.relative(path), "sha256": digest(proposal), "parent_sha256": digest(board)}
                self.state.commit(sid, after | {"approved_cut_revision": binding})
                board = proposal
                self.state.event("renderer_switch", "ACCEPTED", binding, sid)
            except PermissionError:
                raise
            except (ValueError, RuntimeError, OSError, APIError, requests.RequestException) as error:
                self.state.event("renderer_switch", "FAILED", {"reason": str(error)[:600]}, sid)
        return board

    def geometry_reference(self, scene):
        presentation, _ = diagram_presentation(scene)
        if not presentation.get("required_geometry"):
            return None
        needed = {r["entity"]: r["geometry"] for r in scene.get("entity_style_guide", [])}
        for sid, row in reversed(list(self.state.data["scenes"].items())):
            if (sid == scene["scene_id"] or not row.get("passed") or row.get("render_mode") != "MANIM"
                    or row.get("diagram_pipeline") == "ir_compiler" or not row.get("raw")
                    or not self.valid_artifact(row, "video", "video_sha256")):
                continue
            original = load(self.root / "storyboard.json", {})
            prior = next((s for s in original.get("scenes", []) if s["scene_id"] == sid), {})
            shared = [r["entity"] for r in prior.get("entity_style_guide", [])
                      if needed.get(r["entity"]) == r["geometry"]]
            source = (self.root / row["raw"]).parent / "lesson.py"
            if shared and source.is_file():
                return {"scene_id": sid, "shared_entities": shared, "source": source.read_text()[:24000]}
        return None

    def dispatch_diagram_followups(self, scenes, facts, blueprint):
        states = self.state.data["scenes"]
        diagrams = [scene for scene in scenes if scene["modality_route"] != GENERATIVE
                    and scene["scene_id"] in states and not states[scene["scene_id"]].get("passed")]
        diagrams.sort(key=lambda scene: states[scene["scene_id"]].get("l0", {}).get("passed") is True)
        for scene in diagrams:
            sid = scene["scene_id"]
            working = states[sid]
            folder = self.root / "scenes" / sid / "diagram_followup"
            prior_ir = load(self.root / working["attempt"] / "diagram_ir.json") if working.get("attempt") else None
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
                    if layers - recorded and self.valid_artifact(candidate, "video", "video_sha256"):
                        working = candidate
                        folder = folder.parent / "complete_outline_review"
                        corrected_review = True
            if (folder / "decision.json").exists() and self.task.get("budget_overrides", {}).get("video_review_limit", 2) > 2:
                # Carry the most recent independent diagnosis into a new candidate.
                reviewed = load(folder / "evaluation.json", {})
                if reviewed.get("video_sha256") == working.get("video_sha256") and reviewed.get("actionable_fix"):
                    working = working | {"actionable_fix": reviewed["actionable_fix"]}
                index = 1
                while (folder.parent / f"additional_repair_{index}" / "decision.json").exists():
                    index += 1
                folder = folder.parent / f"additional_repair_{index}"
                corrected_review = False
            details = {"previous_attempt": working.get("attempt"), "attempt": self.relative(folder)}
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
            elif not self.models.ledger.remaining("deepseek") and not prior_leader_paths(working) and not contour_retry:
                reason = "deepseek_budget"
            elif not self.models.ledger.remaining("qwen", sid, "l1_review"):
                reason = "l1_review_limit_or_budget"
            elif route not in {"manim", "overlay", "l1_schema_recheck"} or not check:
                reason = "no_supported_diagram_repair_route"
            elif route == "overlay" and not working.get("raw"):
                reason = "missing_raw_plate"
            if reason:
                self.state.event("diagram_repair_followup", "SKIPPED", details | {"reason": reason}, sid)
                continue
            self.state.event("diagram_repair_followup", "SELECTED", details | {"route": route}, sid)
            self.state.event("repair_route", "SELECTED", details | {"route": route, "category": category}, sid)
            after = self.evaluate(scene | {"visual_morphology_reference": blueprint}, facts, folder, working, route)
            advance = advance_working(working, after, check) or self.improves_diagram_l0(working, after) or (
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
                self.state.commit(sid, after)
            save(folder / "decision.json", decision)
            self.state.event("diagram_repair_followup", decision["status"], decision, sid)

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
        if working.get("video") or scene["modality_route"] == GENERATIVE:
            return None
        folder = scene_dir / "transport_recovery"
        existing = load(folder / "evaluation.json")
        if existing:
            if advance_working(working, existing, "decode_and_duration"):
                self.state.commit(scene["scene_id"], existing)
                return existing
            return None
        sid = scene["scene_id"]
        for row in reversed(self.models.ledger.rows):
            if row.get("scene_id") != sid or row.get("purpose") not in {"diagram_code", "diagram_repair"}:
                continue
            raw = load(self.models.root / "deepseek_raw" / f"{row['call_id']}.response.json", {})
            try:
                reply = raw["choices"][0]["message"]["content"]
                code = decode_diagram_response(reply)["code"]
                validate_manim(unwrap_code_fence(code), scene.get("diagram_labels", ()), facts)
            except (KeyError, IndexError, ValueError, TypeError, SyntaxError):
                continue
            folder.mkdir(exist_ok=True)
            (folder / "lesson.py").write_text(code, encoding="utf-8")
            self.state.event("diagram_code", "RECOVERED_PROVIDER_TRANSPORT",
                             {"provider_call_id": row["call_id"], "code_sha256": digest(code)}, sid)
            candidate = self.evaluate(scene, facts, folder)
            if advance_working(working, candidate, "decode_and_duration"):
                self.state.commit(sid, candidate)
                return candidate
            return None
        return None

    def recover_valid_diagram(self, scene, facts, scene_dir, working):
        if working.get("video") or scene["modality_route"] == GENERATIVE:
            return None
        for name in ("repair_1", "initial"):
            source = scene_dir / name / "lesson.py"
            if not source.exists():
                continue
            try:
                validate_manim(source.read_text(encoding="utf-8"), scene.get("diagram_labels", ()), facts)
            except (SyntaxError, ValueError):
                continue
            folder = scene_dir / "code_revalidation"
            sid = scene["scene_id"]
            self.state.event("code_revalidation", "RESUMED", {"source_sha256": digest(source)}, sid)
            candidate = self.evaluate(scene, facts, folder, {"attempt": self.relative(source.parent)},
                                      "revalidate_code")
            if advance_working(working, candidate, "decode_and_duration"):
                self.state.commit(sid, candidate)
                return candidate
            break
        return None

    def prior_repair_errors(self, folder):
        errors = []
        for path in sorted(folder.parent.glob("*/evaluation.json"),
                           key=lambda path: (path.stat().st_mtime_ns, path.parent.name)):
            if path.parent == folder:
                continue
            candidate = load(path, {})
            decision = load(path.with_name("decision.json"), {})
            rolled_back = decision.get("status") == "ROLLED_BACK"
            if not rolled_back and candidate.get("defect_category") != "CODE":
                continue
            record = {"attempt": path.parent.name, "message": candidate.get("actionable_fix") or
                      candidate.get("review_error") or "", "defect_category": candidate.get("defect_category")}
            for level in ("l0", "l1", "final_review"):
                if candidate.get(level):
                    report = candidate[level]
                    record[level] = {key: report[key] for key in (
                        "passed", "category", "checks", "verdict", "actionable_fix", "visual_finding", "time_range"
                    ) if key in report}
            issues = (candidate.get("l0", {}).get("in_canvas") or {}).get("issues", [])
            if issues:
                record["l0"]["in_canvas"] = {"issues": issues}
            if candidate.get("checks"):
                record["checks"] = candidate["checks"]
            if rolled_back:
                record["status"] = "ROLLED_BACK"
            for name in ("render.log", "probe.log"):
                log = path.with_name(name)
                if not log.is_file():
                    continue
                clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", log.read_text(errors="replace"))
                lines = [line.strip(" │") for line in clean.splitlines()]
                hits = [line for line in lines if re.match(r"^\w*(?:Error|Exception):", line)]
                if hits:
                    record["exception"] = hits[-1][:500]
                    source = [match[1].strip(" │") for line in lines
                              if (match := re.match(r"^[>❱]\s*\d+\s+│(.*)$", line))]
                    if source:
                        record["source_line"] = source[0][:300]
                    break
            errors.append(record)
        return errors

    def improves_diagram_l0(self, before, after):
        if after.get("diagram_pipeline") != "ir_compiler" or not after.get("video"):
            return False
        if after.get("relation_comparison"):
            if any(row["status"] == "REGRESSION" for row in after["relation_comparison"]):
                return False
            if after.get("repair_validation") == "IMPROVED":
                return all(after["checks"].get(key) is True for key, value in before["checks"].items() if value is True)
        previous, current = before.get("l0") or {}, after.get("l0") or {}
        if not previous or not current or previous.get("passed"):
            return False
        if any(current["checks"].get(key) is not True for key, passed in previous["checks"].items()
               if passed is True):
            return False
        return len((current.get("in_canvas") or {}).get("issues", [])) < len(
            (previous.get("in_canvas") or {}).get("issues", []))

    def prior_cut_state(self, scene):
        board = load(self.root / "storyboard.json", {})
        order = [s["scene_id"] for s in board.get("scenes", [])]
        if scene["scene_id"] not in order or order[0] == scene["scene_id"]:
            return {}
        sid = order[order.index(scene["scene_id"])-1]
        candidate = self.state.data["scenes"].get(sid, {})
        if not candidate.get("passed") or not candidate.get("raw") or not self.valid_artifact(candidate, "video", "video_sha256"):
            return {}
        raw_dir = (self.root / candidate["raw"]).parent
        visual = load(raw_dir / "visual.json", {})
        if visual.get("raw") != candidate["raw"] or not self.valid_artifact(visual, "raw", "raw_sha256"):
            return {}
        settings = load(raw_dir / "canvas_audit_settings.json", {})
        declaration = settings.get("declaration") or {}
        end = closing_state(declaration)
        if end.get("archetype") in {"split_membrane", "nested_compartments"}:
            samples = load(raw_dir / "render_canvas_l0.json", {}).get("visual_samples", [])
            if samples:
                ellipses = [row["id"] for row in declaration["compartments"] if row.get("shape") == "ellipse"]
                end["positions"] = observed_positions(samples[-1], end["populations"], ellipses)
        return {"scene_id": sid, "video_sha256": candidate["video_sha256"],
                "raw_sha256": visual["raw_sha256"], "declaration_sha256": digest(declaration),
                "diagram_end": end}

    def generate_diagram_ir(self, scene, facts, folder, before):
        sid = scene["scene_id"]
        registry_path = self.diagram_registry_path
        metadata = folder / "diagram_pipeline.json"
        if before and before.get("attempt") and before.get("defect_category") == "MORPHOLOGY":
            prior = self.root / before["attempt"]
            graph = load(prior / "diagram_ir.json", {})
            if graph and graph.get("archetype") == "flow_chain":
                registry = load(prior/"object_registry.json", {})
                defects = {f.get("entity_id") for f in (before.get("l1") or {}).get("findings", [])
                           if isinstance(f,dict) and f.get("blocking") is True}
                replacements = {obj["id"]:obj["asset"][7:-4] for obj in registry.get("objects", [])
                                if obj.get("asset") and obj["id"] in defects}
                if replacements:
                    return compile_flow(graph,scene,folder,self,replacements)
        if load(metadata, {}).get("pipeline") == "fallback_freeform":
            return None
        presentation, problem = diagram_presentation(scene)
        if problem:
            raise ValueError(problem)
        prior_spec = load(self.root / before["attempt"] / "shared_paths.json") if before and before.get("attempt") else None
        if prior_spec and scene.get("observable_contract", {}).get("visible_relations") and self.models.ledger.remaining("deepseek"):
            response = self.ask("shared_path_revision",
                "Repair the specified defect in an existing polygonal animation. Return JSON {edits:{path_id:path}}. "
                "Return full opening and closing point lists for only the paths that must change. Preserve shared "
                "endpoints and array lengths between poses. A curved segment may add interior points in both poses. "
                "The same edge drives its attached regions. Use the original coordinate system (y increases up).",
                {"scene":scene,"paths":prior_spec,"feedback":before.get("actionable_fix")})
            edits = response.get("edits")
            if isinstance(edits, dict) and edits and edits.keys() <= prior_spec["paths"].keys():
                revised = prior_spec | {"paths": prior_spec["paths"] | edits}
                try:
                    code = compile_paths(revised, scene)
                    save(folder / "shared_paths.json", revised)
                    save(metadata, {"pipeline": "shared_paths", "attempt": self.relative(folder)})
                    return code
                except (KeyError, ValueError, TypeError, AttributeError) as error:
                    self.state.event("shared_path_revision", "INVALID", {"reason":str(error)[:600]}, sid)
        if before and before.get("checks", {}).get("visible_relations") is False and not scene.get("diagram_labels"):
            context = scene_context(scene, facts) | {"repair": before.get("actionable_fix")}
            for _ in range(2):
                if not self.models.ledger.remaining("deepseek"):
                    break
                spec = self.ask("shared_path_repair", SHARED_PATH_GUIDANCE, context)
                if spec.get("unsupported") is True:
                    break
                try:
                    code = compile_paths(spec, scene)
                    save(folder / "shared_paths.json", spec)
                    save(metadata, {"pipeline": "shared_paths", "attempt": self.relative(folder)})
                    return code
                except (KeyError, ValueError, TypeError, AttributeError) as error:
                    context = context | {"previous_spec": spec, "compiler_error": str(error)[:600]}
                    self.state.event("shared_path_repair", "INVALID", {"reason": str(error)[:600]}, sid)
        if presentation.get("renderer") == "freeform" and presentation.get("simultaneous_panels") == 1 and not scene.get("observable_contract", {}).get("visible_relations"):
            flow = self.ask("diagram_topology", FLOW_PROMPT + " Return {archetype:'unsupported'} if this is not a flow diagram.", scene_context(scene, facts))
            if flow.get("archetype") == "flow_chain":
                return compile_flow(flow,scene,folder,self)
        if presentation.get("renderer") == "freeform" or scene.get("observable_contract", {}).get("visible_relations"):
            info = {"pipeline": "fallback_freeform", "attempt": self.relative(folder),
                    "presentation": presentation, "reasons": ["Frozen presentation requires freeform"]}
            save(metadata, info)
            self.state.event("diagram_ir", "PRESENTATION_ROUTED", info, sid)
            return None
        # An explicit capability decision belongs to this scene contract.
        # Geometry and label repairs can continue directly on its rendered source.
        contract_key = digest(scene_context(scene, facts))
        if before and before.get("attempt") and before.get("raw"):
            prior_route = load(self.root / before["attempt"] / "diagram_pipeline.json", {})
            if prior_route.get("unsupported_contract") == contract_key:
                info = prior_route | {"attempt": self.relative(folder), "inherited_from": before["attempt"]}
                save(metadata, info)
                self.state.event("diagram_ir", "REUSED_CAPABILITY_DECISION", info, sid)
                return None
        registry = SharedDiagramRegistry(load(registry_path, {}))
        last = None
        if before and before.get("attempt"):
            last = load(self.root / before["attempt"] / "diagram_ir.json")
        if last is None:
            candidates = sorted(folder.parent.glob("*/diagram_ir.json"), key=lambda path: path.stat().st_mtime_ns)
            last = load(candidates[-1]) if candidates else None
        predecessor = self.prior_cut_state(scene)
        history = self.prior_repair_errors(folder) if before else []
        inputs = scene_context(scene, facts) | {
            "attempt": self.relative(folder), "expected_duration": scene["duration"],
            "relation_findings": [row for row in (before or {}).get("relation_observations", [])
                                  if row["status"] == "FAIL"],
            "last_valid_ir": last, "repair_feedback": before.get("actionable_fix") if before else None,
            "prior_repair_errors": history, "prior_repair_errors_sha256": digest(history),
            "registered_diagrams": registry.entries, "previous_render": predecessor,
        }
        if history:
            save(folder / "prior_repair_errors.json", history)
        failed_paths = prior_leader_paths(before or {})
        baseline_folder = self.root / before["attempt"] if before and before.get("attempt") else None
        baseline_layout = load(baseline_folder / "compiled_layout.json") if baseline_folder else None

        def compile_candidate(ir, *, avoid=(), proposal=None):
            trial = SharedDiagramRegistry(registry.entries)
            if ir.get("archetype") == "split_membrane":
                states = scene.get("observable_contract", {}).get("entity_states", {})
                events = list(ir["events"])
                for channel in ir.get("channels", []):
                    identifier = channel["id"].casefold()
                    keys = [key for key in states if identifier.endswith("_" + key.casefold())]
                    state_key = channel["id"] if channel["id"] in states else keys[0] if len(keys) == 1 else None
                    changes = states.get(state_key, {}).get("events", [])
                    transitions = [i for i, event in enumerate(events)
                                   if event["type"] == "gate_change" and event["channel_id"] == channel["id"]]
                    if len(changes) != len(transitions):
                        continue
                    for index, change in zip(transitions, changes):
                        event = events[index]
                        aperture = {"inactivated": "closed"}.get(change["to_state"], change["to_state"])
                        if event["to_gate"] != aperture:
                            continue
                        end = change["at_frac"]
                        width = event["end_frac"] - event["start_frac"]
                        start = max(0., end-width)
                        events[index] = event | {"start_frac": start, "end_frac": end}
                        if aperture == "closed":
                            for j, transfer in enumerate(events):
                                if (transfer.get("through_channel") == channel["id"] and
                                        transfer["start_frac"] < start < transfer["end_frac"] <= event["end_frac"]):
                                    events[j] = transfer | {"end_frac": start}
                ir = ir | {"events": events}
            outgoing = predecessor.get("diagram_end") or {}
            original_ir = ir
            contract = scene.get("observable_contract", {})
            ir = inherit_opening(ir, outgoing, contract)
            transition = contract.get("transition") or {}
            positions = {}
            if original_ir is not ir and transition.get("kind") in {None, "condition_change"}:
                positions = {k: v for k, v in outgoing.get("positions", {}).items()
                             if k not in transition.get("changed_population_ids", [])}
            check_compiled_states(scene, ir)
            relation_scene = scene
            if proposal and ir["archetype"] == "split_membrane":
                declared = proposal.get("compartments", [])
                actual = ir["compartments"]
                aliases = {a["id"]: b["id"] for a, b in zip(declared, actual)
                           if isinstance(a, dict) and a.get("id") and a.get("label") == b["label"]}
                # Repairs can use canonical side IDs after the initial declaration used
                # planning IDs. Recover only unambiguous bindings with the same side label.
                by_label = {row["label"]: row["id"] for row in actual}
                history_ids = {}
                for path in folder.parent.glob("*/diagram_ir_candidate_*.json"):
                    prior = load(path, {})
                    if not isinstance(prior, dict) or prior.get("archetype") != "split_membrane":
                        continue
                    for row in prior.get("compartments", []):
                        if isinstance(row, dict) and row.get("label") in by_label and isinstance(row.get("id"), str):
                            history_ids.setdefault(row["id"], set()).add(by_label[row["label"]])
                for original, sides in history_ids.items():
                    if len(sides) == 1 and original not in aliases:
                        aliases[original] = next(iter(sides))
                contract = scene["observable_contract"]
                rows = [row | {"entities": [aliases.get(key, key) for key in row["entities"]]}
                        for row in contract.get("relations", [])]
                relation_scene = scene | {"observable_contract": contract | {"relations": rows}}
            relations = compiled_relations(relation_scene, ir)
            # Measure the inherited opening contact until its first authored change.
            if ir is not original_ir and ir["archetype"] == "nested_compartments":
                for parent, child in zip(ir["compartments"], ir["compartments"][1:]):
                    pair = [child["id"], parent["id"]]
                    if child.get("initial_state") != "flush_to_parent" or any(
                            row["kind"] == "contact" and row["entities"] == pair for row in relations):
                        continue
                    moves = [event["start_frac"] for event in ir["events"]
                             if event["type"] == "compartment_transform" and event["target_id"] in pair]
                    stop = min(moves, default=1.)
                    if stop > 0:
                        relations.append({"id": "opening_contact_" + child["id"], "kind": "contact",
                                          "entities": pair, "start_frac": 0., "end_frac": stop,
                                          "side": "all", "mode": "edge"})
            if baseline_layout and last and before.get("checks", {}).get("motion") is False:
                # Callout timing can change the source hash without changing subject motion.
                baseline_motion = {key: value for key, value in last.items() if key != "callouts"}
                proposed_motion = {key: value for key, value in ir.items() if key != "callouts"}
                if baseline_motion == proposed_motion and not positions:
                    raise IdenticalDiagram("Only callouts changed after measured subject motion failed")
            code = compile_diagram_ir_to_manim(ir, trial, scene["duration"],
                                               style_guide=scene.get("entity_style_guide", []),
                                               relations=relations, avoid_leaders=avoid, use_symbol_legend=True,
                                               **({"opening_positions": positions} if positions else {}))
            code.resolved_relations = relations
            layout = {"source_sha256": normalized_code_sha256(code),
                      "declaration_sha256": digest(ir), "leaders": code.leader_bindings,
                      "symbol_legend": symbol_legend(code.declaration["particle_populations"])}
            equivalent = baseline_layout and baseline_layout["source_sha256"] == layout["source_sha256"]
            if before and any(load(path, {}).get("source_sha256") == layout["source_sha256"]
                              for path in folder.parent.glob("*/compiled_layout.json")
                              if path.parent != folder and (path.parent / "evaluation.json").exists()
                              and load(path.parent / "evaluation.json", {}).get("video")
                              and not load(path.parent / "evaluation.json", {}).get("review_error")):
                raise IdenticalDiagram("Previously evaluated animation and geometry")
            if equivalent:
                raise IdenticalDiagram("Same compiled animation and geometry")
            save(folder / "compiled_layout.json", layout)
            save(folder / "diagram_ir.json", ir)
            save(registry_path, trial.entries)
            info = {"pipeline": "ir_compiler", "archetype": ir["archetype"], "ir": self.relative(folder / "diagram_ir.json"),
                    "targeted_leaders": list(avoid), "compiled_layout": self.relative(folder / "compiled_layout.json")}
            save(metadata, info)
            self.state.event("diagram_ir", "COMPILED", info, sid)
            return code

        width_rule = scene.get("observable_contract", {}).get("relative_width")
        review = (before or {}).get("l1") or {}
        if (width_rule and baseline_folder and review.get("verdict") == "REVISE"
                and before.get("defect_category") in {"MORPHOLOGY", "MOTION"}):
            baseline = load(baseline_folder / "diagram_ir.json", {})
            layers = baseline.get("compartments", [])
            for parent, child in zip(layers, layers[1:]):
                if (baseline.get("archetype") != "nested_compartments" or child["shape"] != "ellipse"
                        or child["label"].casefold() != width_rule["subject"].casefold()
                        or parent["label"].casefold() not in width_rule["reference"].casefold()):
                    continue
                changes = [e for e in baseline["events"] if e["type"] == "compartment_transform"
                           and e["target_id"] == child["id"]]
                if len(changes) != 1:
                    continue
                start, end = child["initial_state"], changes[0]["to_state"]
                if start == end or not {start,end} <= {"expanded","normal","shrunk"}:
                    continue
                patch = self.ask("nested_width_patch", "Return JSON {applicable:bool,opening_ratio:number,"
                    "closing_ratio:number}. Use only if the reviewer requests a size correction for this subject "
                    "relative to its parent. Use the suggested illustrative width proportions; for other defects "
                    "return applicable:false.", {"feedback":before["actionable_fix"], "measurement":width_rule})
                a,b = patch.get("opening_ratio"),patch.get("closing_ratio")
                if (patch.get("applicable") is True and all(type(v) in (int,float) and 0<v<1 for v in (a,b))
                        and (a>b if width_rule["direction"]=="decrease" else b>a)):
                    revised = deepcopy(baseline)
                    target = next(row for row in revised["compartments"] if row["id"] == child["id"])
                    target["parent_width_ratios"] = target.get("parent_width_ratios", {}) | {start:a,end:b}
                    try:
                        return compile_candidate(revised)
                    except (ValueError, IdenticalDiagram) as error:
                        inputs["size_patch_error"] = str(error)
                break

        if before and before.get("cut_feedback") and last and predecessor.get("diagram_end"):
            try:
                return compile_candidate(last)
            except ValueError as error:
                inputs["opening_repair_diagnostic"] = str(error)
        if baseline_layout and before:
            for issue in ((before.get("l0") or {}).get("in_canvas") or {}).get("issues", []):
                for key in issue.get("object_ids", []):
                    binding = baseline_layout["leaders"].get(key, {})
                    if binding.get("path") and binding.get("target"):
                        failed_paths[binding["target"]] = binding["path"]
        if last and baseline_folder and before and before.get("video"):
            for evaluated in sorted(folder.parent.glob("*/evaluation.json"), reverse=True):
                candidate = load(evaluated, {})
                if candidate.get("review_status") not in {"SERVICE_UNAVAILABLE", "NOT_COMPLETED"}:
                    continue
                pending = load(evaluated.parent / "diagram_ir.json")
                if not pending or not candidate.get("l0", {}).get("passed"):
                    continue
                try:
                    return compile_candidate(pending)
                except ValueError:
                    continue
            # A passing picture may still have dropped an earlier verified annotation.
            for evaluated in sorted(folder.parent.glob("*/evaluation.json"), reverse=True):
                candidate = load(evaluated, {})
                if not candidate.get("passed") or candidate.get("repair_validation") != "REGRESSION":
                    continue
                prior = load(evaluated.parent / "diagram_ir.json")
                if not prior or prior.get("archetype") != last.get("archetype"):
                    continue
                combined = prior | {"callouts": deepcopy(last.get("callouts", []))}
                try:
                    ir = preflight_diagram_contract(align_contour_timing(scene, combined), scene, complete_labels=True, facts=facts)
                    return compile_candidate(ir)
                except ValueError as error:
                    self.state.event("diagram_ir", "RESTORED_LABELS_REJECTED", {"reason": str(error)}, sid)
                    break
        if before and before.get("video") and before.get("defect_category") in {"MOTION", "MORPHOLOGY"}:
            for prior_path in sorted(folder.parent.glob("*/diagram_ir.json"),
                                     key=lambda path: path.stat().st_mtime, reverse=True):
                reviewed = load(prior_path.with_name("evaluation.json"), {})
                if not reviewed.get("l1") or not reviewed.get("l0", {}).get("passed"):
                    continue
                prior = load(prior_path)
                aligned_prior = align_contour_timing(scene, prior)
                # In continuous shots use an explicit prior ending pose for the same
                # structure when the repair baseline instead restarts it shrunken.
                if scene.get("observable_contract", {}).get("time_jump") is not True:
                    previous_scene = next((item for item in load(self.root / "storyboard.json", {}).get("scenes", [])
                                           if abs(item["end"] - scene["start"]) < .001), None)
                    prior_record = self.state.data["scenes"].get((previous_scene or {}).get("scene_id"), {})
                    if prior_record.get("passed") and prior_record.get("attempt"):
                        previous_ir = load(self.root / prior_record["attempt"] / "diagram_ir.json", {})
                        poses = {row["id"]: row.get("initial_state") for row in previous_ir.get("compartments", [])}
                        poses.update({e["target_id"]: e["to_state"] for e in previous_ir.get("events", [])
                                      if e["type"] == "compartment_transform"})
                        opening = []
                        for row in aligned_prior.get("compartments", []):
                            if row.get("initial_state") == "shrunk" and poses.get(row["id"]) in {"expanded", "normal"}:
                                row = row | {"initial_state": "normal"}
                            opening.append(row)
                        aligned_prior = aligned_prior | {"compartments": opening}
                if aligned_prior != prior:
                    try:
                        return compile_candidate(aligned_prior)
                    except ValueError:
                        continue
        aligned = align_contour_timing(scene, last) if last is not None else None
        if last is not None and aligned != last:
            try:
                ir = preflight_diagram_contract(aligned, scene, complete_labels=True, facts=facts)
                if failed_paths:
                    try:
                        return compile_candidate(ir, avoid=failed_paths)
                    except ValueError as layout_error:
                        self.state.event("diagram_ir", "COMBINED_REPAIR_REJECTED", {"reason": str(layout_error)}, sid)
                return compile_candidate(ir)
            except ValueError as error:
                self.state.event("diagram_ir", "CONTOUR_TIMING_REJECTED", {"reason": str(error)}, sid)
        if failed_paths and last is not None:
            try:
                ir = preflight_diagram_contract(last, scene, complete_labels=True, facts=facts)
                return compile_candidate(ir, avoid=failed_paths)
            except ValueError as error:
                self.state.event("diagram_ir", "TARGETED_LAYOUT_REJECTED",
                                 {"attempt": self.relative(folder), "objects": list(failed_paths),
                                  "reason": str(error)}, sid)
        failures = []
        identical = 0
        valid = False
        previous_candidate, local_fields = None, []
        for attempt in (1, 2):
            proposal_path = folder / f"diagram_ir_candidate_{attempt}.json"
            proposal = load(proposal_path)
            if proposal is None:
                if before and folder.name.startswith("additional_repair_") and attempt == 1:
                    eligible = sorted(folder.parent.glob("*/evaluation.json"), key=lambda path: path.stat().st_mtime,
                                      reverse=True)
                    for evaluated in eligible:
                        candidate = load(evaluated, {})
                        candidate_ir = load(evaluated.parent / "diagram_ir.json")
                        if (candidate_ir and candidate.get("l0", {}).get("passed") and candidate.get("l1")
                                and candidate.get("actionable_fix") and candidate.get("video")):
                            inputs = inputs | {"last_valid_ir": candidate_ir,
                                               "repair_feedback": candidate["actionable_fix"],
                                               "repair_feedback_source": candidate["attempt"]}
                            break
                proposal = self.ask("bio_diagram_ir_repair" if before or attempt > 1 else "bio_diagram_ir",
                                    FLOW_PROMPT + IR_PROMPT, inputs | {"generation": attempt, "validation_errors": failures,
                                                         "previous_candidate": previous_candidate,
                                                         "allowed_repair_fields": local_fields})
                save(proposal_path, proposal)
            try:
                if local_fields and isinstance(previous_candidate, dict) and isinstance(proposal, dict):
                    kept = {k: v for k, v in previous_candidate.items() if k not in local_fields}
                    if kept != {k: v for k, v in proposal.items() if k not in local_fields}:
                        self.state.event("diagram_ir", "LOCAL_REPAIR_SCOPED",
                                         {"attempt": self.relative(folder), "fields": local_fields,
                                          "candidate_sha256": digest(proposal)}, sid)
                    proposal = deepcopy(kept) | {key: proposal[key] for key in local_fields if key in proposal}
                if isinstance(proposal, dict) and proposal.get("archetype") == "flow_chain":
                    save(metadata, {"pipeline": "flow_chain", "attempt": self.relative(folder)})
                    return compile_flow(proposal, scene, folder, self)
                ir = preflight_diagram_contract(proposal, scene, complete_labels=True, facts=facts)
            except LayoutConflict as error:
                save(folder / "layout_conflict.json", error.details)
                raise
            except ValueError as error:
                if load(metadata, {}).get("pipeline") == "flow_chain":
                    raise
                reason = str(error)
                previous_candidate = proposal
                local_fields = ["callouts"] if (reason.startswith(("callout target", "callouts:",
                    "Callout appear_frac", "Label a moving population"))
                    or reason.startswith("IR contract preflight: missing structure callouts")) else []
                failures.append(reason)
                self.state.event("diagram_ir", "REJECTED", {"attempt": self.relative(folder), "reason": str(error)}, sid)
                continue
            if ir["archetype"] == "unsupported":
                failures.append("Model declared unsupported")
                break
            valid = True
            try:
                return compile_candidate(ir, avoid=failed_paths, proposal=proposal)
            except ValueError as error:
                if isinstance(error, IdenticalDiagram):
                    identical += 1
                    self.state.event("diagram_ir", "NO_VISUAL_CHANGE", {"attempt": self.relative(folder),
                                     "stage": "before_render", "reason": str(error)}, sid)
                previous_candidate = proposal
                reason = str(error)
                local_fields = ["callouts"] if "callout" in reason.casefold() else []
                failures.append(reason)
                self.state.event("diagram_ir", "LAYOUT_REJECTED",
                                 {"attempt": self.relative(folder), "reason": reason}, sid)
        if identical and before and before.get("video"):
            required = scene.get("observable_contract", {}).get("relations", [])
            if any(row.get("kind") in {"contact", "separation"} for row in required):
                raise IdenticalDiagram("Compiled contours required; no candidate changes the animation")
            reason = "Compiled repairs repeated the rendered baseline; try a distinct Manim source edit"
            save(metadata, {"pipeline": "fallback_freeform", "attempt": self.relative(folder), "reasons": [reason]})
            self.state.event("diagram_ir", "FALLBACK", {"reason": reason}, sid)
            return None
        repair_without_video = (folder.name in {"repair_1", "diagram_followup"}
                                and (before or {}).get("video_sha256") is None
                                and len(failures) == 2)
        if valid and failures[-1] != "Model declared unsupported" and not repair_without_video:
            raise ValueError("Diagram IR could not be compiled: " + " | ".join(failures))
        info = {"pipeline": "fallback_freeform", "attempt": self.relative(folder), "reasons": failures}
        if failures and failures[-1] == "Model declared unsupported":
            info["unsupported_contract"] = contract_key
        save(metadata, info)
        self.state.event("diagram_ir", "FALLBACK", info, sid)
        return None

    def evaluate(self, scene, facts, folder, before=None, route=None):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "evaluation.json"
        previous = load(path)
        required = scene.get("observable_contract", {}).get("visible_relations")
        cached_contract = (previous or {}).get("l0", {}).get("visible_relation_contract")
        width_rule = scene.get("observable_contract", {}).get("relative_width")
        width_valid = not width_rule or (previous or {}).get("relative_width", {}).get("requirement") == width_rule
        if previous and width_valid and (not required or cached_contract == digest([required, scene.get("entity_style_guide", [])])) and (not previous.get("video")
                         or self.valid_artifact(previous, "video", "video_sha256")):
            return previous
        sid = scene["scene_id"]
        artifact = load(folder / "visual.json")
        if artifact and self.valid_artifact(artifact, "raw", "raw_sha256"):
            mode, raw = artifact["render_mode"], self.root / artifact["raw"]
        else:
            try:
                if route in {"overlay", "research", "l1_schema_recheck", "relation_recheck"} and before.get("raw"):
                    mode, raw = before["render_mode"], self.root / before["raw"]
                elif route == "degraded_static":
                    choices = [self.approved_keyframe(path) for path in (folder.parent / "repair_1",
                                                                         folder.parent / "initial")]
                    key, approval = next(((key, review) for key, review in choices if key), (None, None))
                    if not key:
                        raise ValueError("No topology-approved fallback image")
                    mode, raw = self.fallback(sid, scene, folder, key, "I2V retries exhausted", approval=approval)
                elif scene["modality_route"] == GENERATIVE:
                    mode, raw = self.generate_visual(scene, facts, folder, before, repair=route in {"visual_spec", "billing_recovery"})
                else:
                    inputs = scene_context(scene, facts)
                    prior_code = None
                    if before:
                        source_folder = self.root / before["attempt"]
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
                    code = self.generate_diagram_ir(scene, facts, folder, before) if use_ir else None
                    if code is not None:
                        pass
                    elif route == "revalidate_code":
                        code = inputs["previous_code"]
                    elif route is None and (folder / "lesson.py").exists():
                        source = folder / "model_lesson.py"
                        code = (source if source.is_file() else folder / "lesson.py").read_text(encoding="utf-8")
                        self.state.event("diagram_code", "REUSED_INTERRUPTED_CODE",
                                         {"source_sha256": digest(code)}, sid)
                    else:
                        prompt = diagram_prompt(scene.get("diagram_labels", ()))
                        reference = self.geometry_reference(scene)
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
                        errors = self.prior_repair_errors(folder) if before else []
                        inputs.update(attempt=self.relative(folder), prior_repair_errors=errors,
                                      prior_repair_errors_sha256=digest(errors))
                        if errors:
                            save(folder / "prior_repair_errors.json", errors)
                            self.state.event("diagram_repair", "PRIOR_CODE_ERRORS", {"errors": errors}, sid)
                        if route == "manim":
                            code = None
                            if (inputs.get("previous_code")
                                    and before.get("raw") and self.models.ledger.remaining("deepseek") >= 2):
                                code = self.choose_diagram_repair(scene, facts, before, prior_code, folder)
                            if code is None:
                                code = self.generate_distinct_repair(prompt, inputs, prior_code, folder, sid)
                        else:
                            code = self.ask_diagram_code(purpose, prompt, inputs, sid, {"used": False})
                    raw = render_diagram(code, folder, labels=scene.get("diagram_labels", ()), facts=facts, scene=scene)
                    mode = "MANIM"
                if raw is None:
                    raise ValueError("No audited visual plate available")
                save(folder / "visual.json", {"render_mode": mode, "raw": self.relative(raw),
                                              "raw_sha256": digest(raw)})
            except IdenticalDiagram as error:
                return self.save_candidate(scene, folder, {"passed": False, "checks": before["checks"],
                    "defect_category": before["defect_category"], "repair_validation": "NO_VISUAL_CHANGE",
                    "actionable_fix": str(error), "relation_observations": before.get("relation_observations", [])})
            except PermissionError:
                raise
            except (SyntaxError, ValueError, RuntimeError, OSError, KeyError, TimeoutExpired, APIError, requests.RequestException) as error:
                category = "MORPHOLOGY" if scene["modality_route"] == GENERATIVE else "CODE"
                return self.save_candidate(scene, folder, {
                    "passed": False, "checks": {"morphology_pass" if category == "MORPHOLOGY"
                                                else "decode_and_duration": False},
                    "defect_category": category, "actionable_fix": str(error)[:1600],
                    "retryable": not isinstance(error, BudgetExhausted),
                })
        current = scene
        if mode == "DEGRADED_STATIC":
            caption = ("静态示意：未展示运动过程" if self.task.get("language", "").startswith("zh")
                       else "Static illustration only. Movement is not shown.")
            current = scene | {"captions": [{"text": caption, "start": 0, "end": scene["duration"]}]}
        if route == "overlay" and mode != "DEGRADED_STATIC" and not scene.get("states"):
            cues = scene["captions"]
            # Reflow captions into disjoint time windows while retaining the original wording.
            duration = scene["duration"]
            current = scene | {"captions": [cue | {"start": index*duration/len(cues),
                       "end": (index+1)*duration/len(cues)} for index, cue in enumerate(cues)]}
        if route == "l1_schema_recheck":
            movie = self.root / before["video"]
            geometry = load(self.root / before["attempt"] / "layout.json")
        else:
            if mode == "MANIM":
                compiled = load(raw.parent / "compiled_layout.json", {})
                current = current | {"measured_diagram": True, "flow_layout": (raw.parent / "object_registry.json").is_file(), "symbol_legend": compiled.get("symbol_legend", [])}
            movie, geometry = self.overlay.compose(current, raw, probe(raw)["duration"], folder)
        save(folder / "layout.json", geometry)
        if movie is None:
            return self.save_candidate(scene, folder, {"passed": False, "checks": {"layout": False},
                "defect_category": "LAYOUT", "actionable_fix": "Timed text cannot fit its safe zone",
                "raw": self.relative(raw), "render_mode": mode})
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
                  "passed": False, "video": self.relative(movie), "video_sha256": digest(movie),
                  "contact_sheet": self.relative(sheet), "raw": self.relative(raw), "render_mode": mode,
                  "l0": l0, "checks": l0["checks"], "defect_category": l0["category"]}
        ir_folder = self.root / before["attempt"] if route == "l1_schema_recheck" else folder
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
            self.state.event("scene_relationships", record.get("repair_validation", "OBSERVED"),
                             {"attempt": self.relative(folder), "comparisons": differences}, sid)
        previous = (before or {}).get("visual_measurements") or {}
        if measurements or previous:
            report = {"candidate": measurements, "baseline": previous}
            save(folder / "visual_measurements.json", report)
            record["visual_measurements"] = measurements
        same_motion_plate = (
            before and before.get("defect_category") in {"MORPHOLOGY", "MOTION"}
            and (before.get("l0", {}).get("category") is not None
                 or (before.get("l1") or {}).get("mechanism_pass") is False)
            and before.get("raw") and (self.root / before["raw"]).is_file()
            and digest(self.root / before["raw"]) == digest(raw)
        )
        if (before and (before.get("video_sha256") == record["video_sha256"] or same_motion_plate)
                and before.get("defect_category") in {"MORPHOLOGY", "MOTION", "LAYOUT"}
                and route not in {"l1_schema_recheck","relation_recheck"} and not before.get("review_error")):
            return self.save_candidate(scene, folder, record | {
                "repair_validation": "NO_VISUAL_CHANGE", "defect_category": before["defect_category"],
                "checks": before["checks"], "actionable_fix": before.get("actionable_fix"),
            })
        if mode == "DEGRADED_STATIC":
            return self.save_candidate(scene, folder, record | {"passed": False,
                "actionable_fix": "Only a static illustration is available; mechanism unverified."})
        program_fixes = []
        if not l0["passed"]:
            program_fixes.append(l0_feedback(l0, scene["observable_contract"].get("visible_action")) + (" Fix the measured structural relationship: " +
                json.dumps(visible_feedback) if visible_feedback else "") + (" Verify rendered relationships: " +
                json.dumps(relation_failures[:4], ensure_ascii=False) if relation_failures else ""))
        try:
            if "relative_width" in current["observable_contract"]:
                width = audit_relative_width(self.models, current, raw, folder)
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
            refs = scoped_references(current, self.morphology_report, self.root)
            kwargs = {"references": refs} if refs else {}
            if measurements:
                kwargs["measurements"] = {"candidate": measurements, "baseline": previous}
            review_image = sheet
            if before and before.get("video") and self.valid_artifact(before, "video", "video_sha256"):
                window = (before.get("l1") or {}).get("time_range")
                if not (isinstance(window, list) and len(window) == 2
                        and all(type(value) in (float, int) for value in window)
                        and 0 <= window[0] < window[1] <= scene["duration"]):
                    window = None
                review_image = repair_sheet(self.root / before["video"], movie, sheet, scene["duration"],
                                            folder / "contact_sheet_repair.jpg", window)
                record["repair_contact_sheet"] = self.relative(review_image)
            review = critic(self.models, current, facts, review_image, movie, supplement=supplement, **kwargs)
            if review.get("evidence_conflict"):
                save(folder / "l1_disputed.json", review)
                record["disputed_review"] = review
                if self.models.ledger.remaining("qwen", sid, "l1_review"):
                    window = review.get("time_range")
                    if not (isinstance(window, list) and len(window) == 2
                            and all(type(v) in (int, float) for v in window)
                            and 0 <= window[0] < window[1] <= scene["duration"]):
                        window = None
                    detail = sample_sheet(movie, scene | {"review_tile_width": 960}, folder / "disputed_detail.jpg", window)
                    board = full_review_sheet(sheet, detail, folder / "contact_sheet_independent.jpg")
                    recheck = critic(self.models, current, facts, board, movie, supplement=supplement, **kwargs)
                    if recheck.get("video_sha256") != record["video_sha256"]:
                        raise ValueError("Independent review did not use the working video")
                    review = recheck
            save(folder / "l1.json", review)
            result = review
            if review["verdict"] == "UNCERTAIN" and self.models.ledger.remaining("qwen", sid, "l2_review"):
                requested = review.get("time_range")
                local = (requested if isinstance(requested, list) and len(requested) == 2
                         and all(type(x) in (int, float) for x in requested)
                         and 0 <= requested[0] < requested[1] <= scene["duration"]
                         else (0, scene["duration"]))
                followup = sample_sheet(movie, scene, folder / "contact_sheet_l2.jpg", local)
                result = critic(self.models, current, facts, followup, movie, "l2_review", supplement, **kwargs)
                save(folder / "l2.json", result)
            if program_fixes:
                return self.save_candidate(scene, folder, record | {
                    "passed": False, "l1": review, "final_review": result,
                    "checks": result["checks"] | l0["checks"], "defect_category": l0["category"],
                    "actionable_fix": " ".join(filter(None, [*program_fixes, result.get("actionable_fix")])),
                    "program_fixes": program_fixes})
            return self.save_candidate(scene, folder, record | {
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
            return self.save_candidate(scene, folder, record | {"review_error": str(error)[:1300],
                "review_status": "SERVICE_UNAVAILABLE" if isinstance(error, APIError) else "NOT_COMPLETED",
                "review_http_status": status})

    def choose_diagram_repair(self, scene, facts, before, source, folder):
        slots = positions(source)
        sid = scene["scene_id"]
        history = []
        for path in sorted(folder.parent.glob("*/diagram_action.json")):
            previous = load(path)
            evaluation = load(path.with_name("evaluation.json"), {})
            history.append({key: previous.get(key) for key in ("tool", "reason", "candidate", "fallback_reason")}
                           | {"passed": evaluation.get("passed"), "observed": evaluation.get("actionable_fix")})
        plan = self.ask("annotation_action",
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
        self.state.event("diagram_action", "LOCAL_EDIT" if candidate else "REVISE_DIAGRAM", action, sid)
        return candidate

    def generate_distinct_repair(self, prompt, inputs, prior_code, folder, sid):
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
            code = self.ask_diagram_code("diagram_repair", prompt, inputs | {"generation": attempt}, sid, recovery)
            candidate_sha = normalized_code_sha256(code)
            if candidate_sha not in blocked:
                return code
            (folder / f"duplicate_code_{attempt}.txt").write_text(code, encoding="utf-8")
            self.state.event("repair_route", "DUPLICATE_CODE_BLOCKED", {
                "attempt": self.relative(folder), "generation": attempt, "normalized_sha256": candidate_sha,
                "matched_attempt": blocked[candidate_sha], "reason": guidance,
            }, sid)
            inputs = inputs | {"repair_feedback": f"{inputs.get('repair_feedback') or ''} {guidance}"}
        raise ValueError("Duplicate Manim repair blocked before rendering. " + guidance)

    def continuity_keyframe(self, scene, folder):
        sid = scene["scene_id"]
        previous_id = scene.get("continuity_from_scene_id")
        previous = self.state.data["scenes"].get(previous_id, {})
        if (previous.get("passed") is not True or previous.get("render_mode") != "WAN_I2V"
            or not previous.get("raw")):
            return None, None
        raw = self.root / previous["raw"]
        asset = load(raw.parent / "video_asset.json", {})
        if raw.name != "wan_raw.mp4" or not raw.is_file() or asset.get("sha256") != digest(raw):
            return None, None
        target = folder / "continuity"
        target.mkdir(parents=True, exist_ok=True)
        key = target / "continuity_keyframe.png"
        report = target / "keyframe_review.json"
        if report.exists():
            return self.approved_keyframe(folder)
        budget = self.models.ledger
        if not (budget.remaining("qwen", sid, "keyframe_review")
                and budget.remaining("qwen", sid, "l1_review") >= 2):
            return None, None
        try:
            ffmpeg("-y", "-sseof", "-0.30", "-i", raw, "-an", "-c:v", "png",
                   "-threads", "1", "-update", "1", key)
            refs = scoped_references(scene, self.morphology_report, self.root)
            morphology = scene["observable_contract"]["initial_state"]
            approval = review_keyframe(self.models, scene, {"entity_morphology": morphology}, key,
                                       **({"references": refs} if refs else {}))
            approval |= {"keyframe_source": "continuity_end_frame", "continuity_from_scene_id": previous_id,
                         "source_video_sha256": asset["sha256"]}
            save(report, approval)
            if approval["passed"]:
                spec = {"entity_morphology": morphology}
                save(target / "approved_spec.json", spec)
                self.register_entity_anchors(scene, spec, key, approval)
            self.state.event("continuity_keyframe", "PASS" if approval["passed"] else "FALLBACK", approval, sid)
        except PermissionError:
            raise
        except (ValueError, RuntimeError, OSError, APIError, requests.RequestException, TimeoutExpired) as error:
            self.state.event("continuity_keyframe", "FALLBACK", {"reason": str(error)[:400]}, sid)
            return None, None
        return (key, approval) if approval["passed"] else (None, None)

    def wan_slots(self, provider, sid):
        ledger = self.models.ledger
        return min(ledger.remaining(provider, sid),
                   max(0, ledger.remaining(provider) - self.future_generated_scenes))

    def generate_visual(self, scene, facts, folder, before, repair=False):
        from ..agents.reviewer import media_metrics

        sid = scene["scene_id"]
        feedback = before.get("actionable_fix") if before else None
        budget = self.models.ledger
        key, approval = self.approved_keyframe(folder)
        if key:
            approved_spec = load(key.parent / "approved_spec.json")
            if approved_spec:
                self.register_entity_anchors(scene, approved_spec, key, approval)
        if key is None and repair and before:
            prior_folder = self.root / before["attempt"]
            prior_key, prior_review = self.approved_keyframe(prior_folder)
            if prior_key and not before.get("cut_feedback") and not self.needs_topology_revision(before):
                key, approval = prior_key, prior_review
        pending = any(folder.glob("i2v_*/wan_i2v_submission.json"))
        if not self.wan_slots("wan_i2v", sid) and not pending:
            if key:
                return self.fallback(sid, scene, folder, key, "I2V retries exhausted", approval=approval)
            raise BudgetExhausted("I2V quota exhausted and no approved image is available")
        if key is None and not repair:
            key, approval = self.continuity_keyframe(scene, folder)
        if key is None:
            for n in range(1, budget.scene_caps["wan_t2i"] + 1):
                image_dir = folder / f"t2i_{n}"
                old = load(image_dir / "keyframe_review.json")
                if old:
                    feedback = old.get("actionable_fix")
                    continue
                if load(image_dir / "rejected.json"):
                    continue
                if not self.wan_slots("wan_t2i", sid) and not (image_dir / "wan_t2i_submission.json").exists():
                    break
                if (not budget.remaining("qwen", sid, "keyframe_review")
                    or not budget.remaining("qwen", sid, "l1_review")):
                    raise BudgetExhausted("Keyframe and video review slots are required")
                spec = self.compiler.compile(image_dir, scene, facts, feedback, phase="initial")
                try:
                    key = self.wan.keyframe(scene, spec, image_dir)
                except PermissionError:
                    raise
                except (WanError, requests.RequestException, OSError) as error:
                    rejected = load(image_dir / "rejected.json", {}) | {
                        "reason": str(error)[:500], **wan_error_details(error)}
                    save(image_dir / "rejected.json", rejected)
                    self.state.event("wan_t2i", "FAILED", rejected, sid)
                    continue
                refs = scoped_references(scene, self.morphology_report, self.root)
                approval = review_keyframe(self.models, scene, spec, key, **({"references": refs} if refs else {}))
                approval["keyframe_source"] = "wan_t2i"
                save(image_dir / "keyframe_review.json", approval)
                self.state.event("keyframe_review", "PASS" if approval["passed"] else "REVISE", approval, sid)
                if approval["passed"]:
                    save(image_dir / "approved_spec.json", spec)
                    self.register_entity_anchors(scene, spec, key, approval)
                    break
                feedback = approval.get("actionable_fix")
            if not approval or not approval.get("passed"):
                detail = str(feedback or "").removeprefix(NO_APPROVED_KEYFRAME).strip()
                if not self.wan_slots("wan_t2i", sid):
                    self.state.event("wan_t2i", "BUDGET_SKIPPED", {"last_feedback": detail}, sid)
                raise ValueError(f"{NO_APPROVED_KEYFRAME} {detail}".rstrip())
        motion_scene = scene
        if scene.get("visual_scale") == MACRO:
            approved_spec = load(key.parent / "approved_spec.json", {})
            if approved_spec.get("entity_morphology"):
                motion_scene = scene | {"approved_initial_morphology": approved_spec["entity_morphology"]}
        spec = self.compiler.compile(folder, motion_scene, facts, before.get("actionable_fix") if before else None)
        strict = bool(before and compact_retry_needed(
            load(self.root / before["attempt"] / "i2v_1/rejected.json", {})))
        for n in range(1, (2 if repair else budget.scene_caps["wan_i2v"] + 1)):
            attempt = folder / f"i2v_{n}"
            rejected = load(attempt / "rejected.json")
            if rejected:
                strict |= compact_retry_needed(rejected)
                feedback = rejected.get("provider_message") or rejected["reason"]
                continue
            if not self.wan_slots("wan_i2v", sid) and not (attempt / "wan_i2v_submission.json").exists():
                break
            active = self.compiler.compile(attempt, motion_scene, facts, feedback) if n > 1 and feedback else spec
            try:
                self.state.event("wan_i2v", "REPAIR_SUBMISSION" if repair else "SUBMISSION",
                                 {"feedback": feedback, "i2v_remaining": self.wan_slots("wan_i2v", sid),
                                  "keyframe_sha256": digest(key), "keyframe_source": approval.get("keyframe_source", "wan_t2i")}, sid)
                candidate = self.wan.motion(scene, active, key, approval, attempt,
                                            **({"strict": True} if strict else {}))
                info, metrics = probe(candidate), media_metrics(candidate)
                if not (3.8 <= info["duration"] <= 5.2 and metrics["motion_score"] >= .00065
                        and not metrics["jump_times"]):
                    raise ValueError("Wan candidate failed duration, motion or continuity: " + str(metrics))
                self.state.event("wan_i2v", "RENDERED", {"attempt": n, "metrics": metrics}, sid)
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
                self.state.event("wan_i2v", "REJECTED", {"attempt": n, **rejected}, sid)
        if not self.wan_slots("wan_i2v", sid):
            return self.fallback(sid, scene, folder, key, feedback or "I2V retries exhausted", approval=approval)
        raise ValueError("I2V did not produce usable footage; eligible retry was not completed")

    @staticmethod
    def needs_topology_revision(before):
        feedback = (before.get("actionable_fix") or "").casefold()
        return any(term in feedback for term in ("topology", "outside", "disconnected", "floating",
                                                 "severed", "separated vessel", "not inside"))

    def fallback(self, sid, scene, folder, key, reason, *, approval=None):
        if self.wan_slots("wan_i2v", sid):
            raise ValueError("Static downgrade requires exhausted I2V budget for this scene")
        folder.mkdir(parents=True, exist_ok=True)
        self.state.event("visual_fallback", "DEGRADED_STATIC",
                         {"reason": reason, "keyframe_sha256": digest(key), "keyframe_source": (approval or {}).get("keyframe_source", "wan_t2i")}, sid)
        movie = folder / "fallback_raw.mp4"
        ffmpeg("-y", "-loop", 1, "-framerate", 30, "-i", key, "-t", scene["duration"],
               *encode_args(), movie)
        return "DEGRADED_STATIC", movie

    @staticmethod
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
        # A candidate must pass scene review, resolve its cut, and preserve every
        # previously passed cut before it can replace the working scene.
        for index, scene in enumerate(scenes[1:]):
            report = load(self.root / media["continuity"]["report"])
            if len(report["cuts"]) <= index:
                continue
            cut = report["cuts"][index]
            if cut["status"] != "REVISE":
                continue
            sid = scene["scene_id"]
            baseline = self.state.data["scenes"][sid]
            review = cut.get("review", {})
            feedback = {"frame_evidence": cut.get("evidence", []), "source_report": media["continuity"]["report"],
                        "previous_render": self.prior_cut_state(scene), "cut": cut["scenes"], "checks": review.get("checks"), "fix": review.get("fix"),
                        "instrument": cut.get("indicator_reset"), "contract": cut.get("context")}
            folder = self.root / "scenes" / sid / ("cut_repair_" + digest(feedback)[:16])
            budget = self.models.ledger
            if not budget.remaining("qwen", sid, "l1_review") or not budget.remaining("deepseek"):
                continue
            save(folder / "cut_feedback.json", feedback)
            before = baseline | {"cut_feedback": feedback, "actionable_fix": json.dumps(feedback, ensure_ascii=False),
                                 "defect_category": "MOTION"}
            prepared = self.with_entity_anchors(scene | {"visual_morphology_reference": blueprint})
            try:
                trial_scenes = list(scenes)
                plan_binding = None
                cue = (review.get("checks") or {}).get("transition_cue", {})
                if cue.get("status") == "FAIL":
                    board = self.active_storyboard(load(self.root / "storyboard.json"))
                    proposed = revise_cut_plan(board, sid, feedback, facts, self.task, self.ask)
                    path = folder / "proposed_storyboard.json"
                    save(path, proposed)
                    if proposed["review"]["decision"] != "PASS":
                        self.state.event("cut_plan_revision", "REVISE", proposed["review"], sid)
                        continue
                    trial_scenes = proposed["scenes"]
                    scene = trial_scenes[index + 1]
                    prepared = self.with_entity_anchors(scene | {"visual_morphology_reference": blueprint})
                    plan_binding = {"file": self.relative(path), "sha256": digest(proposed),
                                    "parent_sha256": digest(board)}
                after = self.evaluate(prepared, facts, folder, before,
                                      "visual_spec" if scene["modality_route"] == GENERATIVE else "manim")
                if not after.get("passed") or after.get("video_sha256") == baseline["video_sha256"]:
                    continue
                assembly = folder / "assembly"
                _, info = self.stitch(trial_scenes, replacements={sid: after}, assembly=assembly)
                new = load(self.root / info["continuity"]["report"])
                if (new.get("error") or any(row["status"] == "UNMEASURED" for row in new["cuts"])
                    or len(new["cuts"]) != len(report["cuts"]) or new["cuts"][index]["status"] != "PASS"
                    or any(a["status"] == "PASS" and b["status"] != "PASS"
                           for a, b in zip(report["cuts"], new["cuts"]))):
                    self.state.event("cut_repair", "ROLLED_BACK", {"cut": index, "report": info["continuity"]}, sid)
                    continue
                if plan_binding:
                    history = list(baseline.get("plan_revision_history", []))
                    if baseline.get("approved_cut_revision"):
                        history.append(baseline["approved_cut_revision"])
                    after = after | {"approved_cut_revision": plan_binding, "plan_revision_history": history}
                    scenes[:] = trial_scenes
                elif baseline.get("approved_cut_revision"):
                    after = after | {k: baseline[k] for k in ("approved_cut_revision", "plan_revision_history") if k in baseline}
                self.state.commit(sid, after)
                video, media = self.stitch(scenes)
                if media["continuity"]["passed"]:
                    break
            except Exception as error:
                self.state.event("cut_repair", "FAILED", {"reason": str(error)[:600]}, sid)
        return video, media

    def stitch(self, scenes, *, replacements=None, assembly=None):
        destination = assembly or self.root
        destination.mkdir(parents=True, exist_ok=True)
        storyboard = load(self.root / "storyboard.json")
        expected_duration = self.task["duration"]
        if storyboard is not None:
            expected_duration = sum(scene["duration"] for scene in storyboard["scenes"])
            if storyboard.get("total_duration", expected_duration) != expected_duration:
                raise ValueError("Frozen storyboard total_duration differs from its scene durations")
        working = self.state.data["scenes"] | (replacements or {})
        candidates = [working.get(scene["scene_id"], {}) for scene in scenes]
        clips, missing = [], []
        for scene, candidate in zip(scenes, candidates):
            if candidate.get("video") and self.valid_artifact(candidate, "video", "video_sha256"):
                clips.append(self.root / candidate["video"])
            else:
                missing.append(scene["scene_id"])
                clips.append(self.missing_scene_card(scene))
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
        self.state.event("stitch", "DECODED", info | {"sha256": digest(target),
                                                     "expected_duration": expected_duration,
                                                     "placeholder_scenes": missing})
        if approved:
            folder = destination / "continuity" / digest(target)
            markers = [(observed_indicator(item, self.root, True), observed_indicator(item, self.root, False))
                       for item in candidates]
            report = review_cuts(target, scenes, clips, folder, self.models, indicators=markers)
            info["continuity"] = {"passed": report["passed"], "report": self.relative(folder / "report.json")}
            self.state.event("cut_continuity", "PASS" if report["passed"] else "REVISE", info["continuity"])
            if report["passed"] and assembly is None:
                from .production import review_lesson_fidelity

                fidelity = review_lesson_fidelity(self, load(self.root / "fact_sheet.json", {}), target, scenes=scenes)
                info["blind_fidelity"] = fidelity
                if fidelity["verdict"] == "PASS":
                    approved_path = destination / "final_video.mp4"
                    target.replace(approved_path)
                    target = approved_path
        if missing:
            save(self.root / "draft_assembly.json", {"placeholder_scenes": missing})
        return target, info

    def missing_scene_card(self, scene):
        folder = self.root / "draft_cards" / scene["scene_id"]
        folder.mkdir(parents=True, exist_ok=True)
        duration = scene["duration"]
        base = folder / "neutral_plate.mp4"
        ffmpeg("-y", "-f", "lavfi", "-i", f"color=0x080d15:s=1280x720:r=30:d={duration}",
               *encode_args(), base)
        message = ("待审核分镜，画面缺失" if self.task.get("language", "").startswith("zh")
                   else "Unverified draft: scene footage unavailable.")
        card = {"duration": duration, "title": scene["title"],
                "captions": [{"start": 0, "end": duration, "text": message}]}
        movie, layout = self.overlay.compose(card, base, duration, folder)
        save(folder / "layout.json", layout)
        if movie is None:
            raise ValueError("Missing-scene draft card cannot fit its safe zones")
        return movie

