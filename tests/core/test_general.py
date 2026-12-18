from pathlib import Path

import pytest

from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
from biovideoagent.planning.constraints import PlanStructureError
from biovideoagent.planning.validation import validate_plan


def test_budget_aware_generative_scene_cap_rejects_overallocation_and_allows_safe_mix():
    budget = {"wan_i2v_limit": 4, "wan_t2i_limit": 6}
    facts = {"claims": [{"id": "C1"}]}
    title = "Whole forelimb posture"
    pose = "An upright cochlear hair bundle."
    scene = {"title": title, "design": "Show the bundle deflecting.", "duration": 5,
             "modality_route": GENERATIVE, "observable_contract": {
                 "claim_ids": ["C1"], "initial_state": pose, "visible_action": "The bundle deflects.",
                 "end_state": "Bent bundle", "forbidden_errors": ["Detached bundle"]},
             "states": [{"state_id": "s", "start": 0, "end": 5, "visual_state": pose,
                         "condition_label": "Initial"}], "captions": [{"text": "The bundle deflects."}]}
    diagram = scene | {"modality_route": DIAGRAM, "archetype": "unsupported", "unsupported_reason": "Hair bundle deformation"}
    proposal = {"entity_style_guide": [{"entity": title, "geometry": "Staggered parallel rods", "color": "#ABBBDD"}],
                "scenes": [scene] * 4 + [diagram]}
    with pytest.raises(PlanStructureError, match=r"got 4.*expected <= 2.*wan_i2v_limit=4"):
        validate_plan(proposal, facts, 25, budget_config=budget)
    proposal["scenes"][2:4] = [diagram, diagram]
    assert validate_plan(proposal, facts, 25, budget_config=budget)["max_generative_scenes"] == 2
    with pytest.raises(PlanStructureError, match=r"got 2.*expected <= 1"):
        validate_plan(proposal, facts, 25, budget_config=budget | {"wan_i2v_limit": 2})


def test_cross_scene_entity_visual_anchor_locks_same_entity_and_isolates_other_scales(tmp_path):
    import json
    from types import SimpleNamespace

    from biovideoagent.workflows.lesson import LessonRun
    from biovideoagent.planning.visual_spec import VisualSpecCompiler
    from biovideoagent.rendering.plugins.wan_visual_engine import review_keyframe

    subject = "Cochlear hair bundle"
    other = "Middle ear ossicle chain"
    guide = [
        {"entity": subject, "geometry": "Staggered outer contour", "color": "#ABBBDD"},
        {"entity": other, "geometry": "Jointed segments", "color": "#DDBBAA"},
    ]

    def scene(number, name):
        return {"scene_id": f"scene_{number:02}", "title": name, "entity_style_guide": guide,
                "modality_route": GENERATIVE, "observable_contract": {
                    "claim_ids": ["C1"], "initial_state": name, "forbidden_errors": []}}

    spec = {"entity_morphology": "Staggered outer contour with layered rods",
            "single_motion_action": "", "camera_and_lighting": "Fixed side view",
            "negative_constraints": [], "no_text_constraint": True}
    key = tmp_path / "key.png"
    key.write_bytes(b"fixture")
    anchor = {"outline_geometry": "Staggered outer contour",
              "layer_order": "Outer rods surround lower inner rods",
              "material": "Matte", "layer_palette": ["#ABBBDD"]}
    prompts = []

    def vision(stage, prompt, *_, context):
        prompts.append(json.dumps(context))
        return {"morphology_pass": True, "no_embedded_text_pass": True,
                "spatial_topology_pass": True, "entity_appearances": [
                    {"entity": "COCHLEAR_HAIR_BUNDLES", **anchor, "size": "Large", "motion": "Left"}]}

    model = SimpleNamespace(vision=vision, ledger=None)
    lesson = LessonRun(tmp_path, {}, models=model)
    original = scene(2, subject)
    approval = review_keyframe(model, original, spec, key)
    lesson.register_entity_anchors(original, spec, key, approval | {"passed": False})
    assert not lesson.with_entity_anchors(scene(4, subject)).get("entity_visual_anchor")
    lesson.register_entity_anchors(original, spec, key, approval)
    resumed = LessonRun(tmp_path, {}, models=model)
    matched = resumed.with_entity_anchors(scene(4, subject))
    isolated = resumed.with_entity_anchors(scene(5, other))
    assert [row["appearance"] for row in matched["entity_visual_anchor"].values()] == [anchor]
    assert not isolated.get("entity_visual_anchor")

    def ask(stage, _prompt, context):
        assert context["entity_visual_anchor"] == matched["entity_visual_anchor"]
        return spec if stage == "visual_spec" else {"decision": "PASS"}

    VisualSpecCompiler(ask).compile(tmp_path / "spec", matched, {"claims": [{"id": "C1"}]}, phase="initial")
    review_keyframe(model, matched, spec, key)
    review_keyframe(model, isolated, spec, key)
    encoded = json.dumps(anchor)
    assert encoded in prompts[-2]
    assert encoded not in prompts[-1]


def test_l0_catches_auxiliary_box_straddling_primary_container_border_without_nested_false_positive():
    from manim import Rectangle, RoundedRectangle, Scene
    from biovideoagent.canvas_geometry import inspect_frame
    from biovideoagent.rendering.canvas_probe import drawing_objects
    from biovideoagent.agents.reviewer import l0_feedback

    main = Rectangle(width=6, height=4)
    for center, expected in ((3, True), (0, False), (4.5, False)):
        aux = RoundedRectangle(width=1, height=1, corner_radius=.1).shift([center, 0, 0])
        issues = inspect_frame(drawing_objects(Scene().add(main, aux)), [-6, -3, 6, 3], 1.25)
        if expected:
            assert [row["type"] for row in issues] == ["auxiliary_box_border_overlap"]
            assert issues[0]["boxes"] == [[-3., -2., 3., 2.], [2.5, -.5, 3.5, .5]]
            feedback = l0_feedback({"checks": {"in_canvas_layout": False}, "in_canvas": {"issues": issues}})
            assert "[2.50, -0.50, 3.50, 0.50]" in feedback and "Move the auxiliary" in feedback
        else:
            assert not issues


def test_prompts_enforce_contract_bound_widgets_and_zero_topic_hardcoding():
    import re

    from biovideoagent.rendering import diagram_renderer

    prompt = diagram_renderer.diagram_prompt(["Cochlear hair bundle"])
    assert "observable_contract or design explicitly requires" in prompt
    assert "Never add undeclared auxiliary boxes" in prompt
    assert "outside the primary subject's bounding box" in prompt
    root = Path(diagram_renderer.__file__).resolve().parents[2]
    topics = re.compile(
        r"\b(?:plant cell|rectangular cell wall|central vacuole|turgor pressure|plasmolysis|"
        r"wilting|water potential meter|erythrocyte|cochlear hair bundle|middle ear ossicle chain)\b",
        re.IGNORECASE,
    )
    leaked = [str(path.relative_to(root)) for path in (root / "biovideoagent").rglob("*.py")
              if topics.search(path.read_text(encoding="utf-8"))]
    assert leaked == []
