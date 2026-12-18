from copy import deepcopy
from types import SimpleNamespace
import re

import pytest

from biovideoagent.workflows import lesson as lesson_module
from biovideoagent.agents import planner as scene_plan
from biovideoagent.rendering.diagram_renderer import validate_manim
from biovideoagent.agents.reviewer import critic
from biovideoagent.rendering.plugins.wan_visual_engine import WanVisualEngine


FACTS = {"claims": [{"id": "C1", "statement": "The depicted boundary bends in a continuous motion."}]}


def scene(title, route, scale=None):
    return {"title": title, "design": "Trace the subject boundary throughout a continuous movement.",
            "scene_id": "scene_01", "archetype": ("unsupported" if (route) == "PROGRAMMATIC_DIAGRAM" else None), "unsupported_reason": "Fixture requires custom geometry", "modality_route": route, "visual_scale": scale, "duration": 6,
            "observable_contract": {"claim_ids": ["C1"], "initial_state": "Boundary at rest",
                                    "visible_action": "The outline bends", "end_state": "Boundary bent",
                                    "forbidden_errors": ["An unsupported gap"]},
            "states": [{"state_id": "start", "start": 0, "end": 6,
                        "condition_label": "Bending", "visual_state": "Boundary at rest"}],
            "captions": [{"text": "The outline bends."}]}


def test_routing_assigns_micro_to_programmatic_and_macro_to_generative():
    diagram, generated = scene_plan.DIAGRAM, scene_plan.GENERATIVE
    micro = scene("Synaptic vesicle bends in a subcellular section", diagram, scene_plan.MICRO)
    macro = scene("Natural flexion of the whole forelimb", generated, scene_plan.MACRO)
    draft = {"scenes": [micro, scene("Local tracer gradient", diagram), macro],
             "entity_style_guide": [{"entity": "synaptic vesicle", "geometry": "Smooth closed contour", "color": "#6BC1D2"}]}

    for shot in draft["scenes"]:
        shot["archetype"] = "natural_motion" if shot["modality_route"] == "GENERATIVE_VISUAL" else "spatial_gradient"
        shot.pop("unsupported_reason", None)
    draft["scenes"][-1]["observable_contract"]["transition"] = {
        "kind": "view_change", "allowed_change": "Switch from diagram to external view", "cue": "View the whole limb"}
    def ask(stage, prompt, _context):
        assert "all microscopic mechanisms" in prompt and "smooth flexible boundary deformation" in prompt
        assert "may depict complete microscopic cross-sections" in prompt
        return draft if stage == "scene_plan" else {"decision": "PASS", "blocker_issues": []}

    board = scene_plan.plan({"duration": 18, "backend": "auto", "require_mixed": True,
                             "request": "Explain vesicle contour change and show a whole forelimb bend."}, FACTS, ask)
    assert [row["modality_route"] for row in board["scenes"]] == [diagram, diagram, generated]
    assert board["scenes"][0]["entity_style_guide"] == draft["entity_style_guide"]
    invalid = deepcopy(draft)
    invalid["scenes"][0]["archetype"] = None
    invalid["scenes"][0]["modality_route"] = generated
    with pytest.raises(scene_plan.PlanStructureError, match="PROGRAMMATIC_DIAGRAM for microscopic"):
        scene_plan.validate_plan(invalid, FACTS, 18)
    invalid = deepcopy(draft)
    invalid["scenes"][2]["modality_route"] = diagram
    invalid["scenes"][2]["view_mode"] = "natural"
    with pytest.raises(scene_plan.PlanStructureError, match="GENERATIVE_VISUAL for natural"):
        scene_plan.validate_plan(invalid, FACTS, 18)


def test_manim_ast_allows_smooth_organic_contours_and_z_index():
    script = """from manim import *
class Lesson(Scene):
    def construct(self):
        start = VMobject().set_points_smoothly([LEFT, UP, RIGHT, DOWN, LEFT]).set_fill(BLUE, 1).set_z_index(1)
        target = Polygon(LEFT, UP, RIGHT, DOWN).round_corners(.24).set_fill(BLUE, 1).set_z_index(1)
        self.add(start)
        self.play(Transform(start, target), run_time=3)
"""
    assert validate_manim(script) == "Lesson"
    for forbidden in ("always_redraw(Dot)", "ValueTracker(0)", "open('x')", "getattr(start, 'x')"):
        with pytest.raises(ValueError):
            validate_manim(script.replace("self.add(start)", f"self.add({forbidden})"))


def test_wan_i2v_prompt_compaction_always_preserves_single_motion_action(tmp_path):
    key = tmp_path / "first.png"
    key.write_bytes(b"offline")
    action = "The salamander bends steadily without lifting its feet; its full torso stays supported."
    filler = "Very detailed contour and lighting in #825528. " * 100
    spec = {"entity_morphology": filler, "camera_and_lighting": filler, "single_motion_action": action}
    engine = WanVisualEngine(None)
    macro = scene("Whole salamander", scene_plan.GENERATIVE, scene_plan.MACRO)
    for strict, cap in ((False, 750), (True, 550)):
        prompt = engine.video_request(macro, spec, key, strict=strict)["input"]["prompt"]
        assert action.rstrip(".") in prompt
        assert prompt.index(action.rstrip(".")) < prompt.index("subject occupying roughly")
        assert "existing physical support" in prompt and "60%" in prompt
        assert len(prompt) <= cap and not re.search(r"#[0-9a-f]{6}", prompt, re.I)
    with pytest.raises(ValueError, match="complete action"):
        engine.video_request(macro, spec | {"single_motion_action": action * 50}, key)


def test_l1_visual_missing_action_normalizes_away_from_evidence_lock(tmp_path):
    shot = scene("Ligand binding diagram", scene_plan.DIAGRAM, scene_plan.MICRO)
    plate = tmp_path / "plate"
    plate.write_bytes(b"offline")
    reply = {"verdict": "REVISE", "defect_category": "EVIDENCE", "morphology_pass": True,
             "mechanism_pass": False, "visual_clarity_pass": True, "actionable_fix": "Show the missing movement across the boundary."}
    result = critic(SimpleNamespace(vision=lambda *_, **kwargs: reply), shot, FACTS, plate, plate)
    assert result["verdict"] == "REVISE" and result["defect_category"] == "MOTION"
    assert result["review_key_normalization"]["reported_category"] == "EVIDENCE"
    assert lesson_module.repair_route(result["defect_category"], shot) == "manim"
    issue = {"claim_id": "C1", "problem": "Cited passage contradicts the claim about direction."}
    genuinely_unsupported = critic(SimpleNamespace(vision=lambda *_, **kwargs: reply | {"evidence_issue": issue}),
                                   shot, FACTS, plate, plate)
    assert lesson_module.repair_route(genuinely_unsupported["defect_category"], shot) == "research"
