import os
from pathlib import Path

import pytest

from biovideoagent.rendering.diagram_compiler import compile_diagram_ir_to_manim
from biovideoagent.rendering.diagram_renderer import preflight_diagram_contract
from biovideoagent.rendering.diagram_ir import validate_diagram_ir
from biovideoagent.workflows.artifacts import load


def nested():
    return {"archetype": "nested_compartments", "compartments": [
        {"id": "shell", "label": "Test shell", "layer_order": 1,
         "shape": "rounded_rect", "color": "#A2C8EF", "mechanical_mode": "rigid"},
    ], "callouts": [{"target_id": "exterior", "text": "Surrounding fluid"}]}


def test_outer_medium_is_a_real_label_anchor():
    ir = preflight_diagram_contract(nested(), {"diagram_labels": ["Test shell"]}, complete_labels=True)
    assert {row["text"] for row in ir["callouts"]} == {"Surrounding fluid", "Test shell"}
    assert "Surrounding fluid" in compile_diagram_ir_to_manim(ir, None, 4)


@pytest.mark.parametrize("topic,scene_id", [("D02", "scene_01"), ("D03", "scene_03")])
def test_recorded_candidates_keep_the_mechanism(topic, scene_id):
    base = Path(os.environ.get("BIOVIDEO_REPAIR_REPLAY_BASE",
        Path(__file__).resolve().parents[1] / "fixtures/diagram_repair"))
    run = base / topic / "run"
    source = run / "scenes" / scene_id / "initial" / "diagram_ir_candidate_2.json"
    proposal = load(source)
    assert proposal, source
    scene = next(row for row in load(run / "storyboard.json")["scenes"] if row["scene_id"] == scene_id)
    ir = preflight_diagram_contract(proposal, scene, complete_labels=True, facts=load(run / "fact_sheet.json"))
    baseline = validate_diagram_ir(proposal | {"callouts": []})
    assert {k: v for k, v in ir.items() if k != "callouts"} == {
        k: v for k, v in baseline.items() if k != "callouts"}
    assert compile_diagram_ir_to_manim(ir, None, scene["duration"], style_guide=scene["entity_style_guide"])


def test_ambiguous_anchor_label_reports_the_field():
    proposal = nested()
    proposal["compartments"].append(proposal["compartments"][0] | {
        "id": "inner", "layer_order": 2, "mechanical_mode": "deformable"})
    proposal["callouts"] = [{"target_id": "Test shell", "text": "Test shell"}]
    with pytest.raises(ValueError, match=r"callouts\[0\].target_id: ambiguous"):
        validate_diagram_ir(proposal)


def test_opening_request_prioritizes_current_pose_and_preserves_identity():
    from biovideoagent.rendering.plugins.wan_visual_engine import WanVisualEngine

    scene = {"visual_scale": "macro_realistic", "observable_contract": {
        "initial_state": "The outer appendages are slightly bent downward."},
        "entity_visual_anchor": {"subject": {"entity": "Feather star", "source_scene_id": "previous",
            "appearance": {"outline_geometry": "Five broad arms, held horizontally",
                           "layer_order": "Outer branches surround a central disk",
                           "material": "Matte", "layer_palette": ["#80A9CF"]}}}}
    spec = {"entity_morphology": "Rigid disk, outer appendages held horizontally.",
            "camera_and_lighting": "Front view", "single_motion_action": "",
            "negative_constraints": ["bent appendages", "text"]}
    payload, audit = WanVisualEngine(None).opening_request(scene, spec)
    positive = payload["input"]["messages"][0]["content"][0]["text"]
    assert "bent downward" in positive and "Five broad arms" in positive
    assert "horizontally" not in positive
    assert "bent appendages" not in payload["parameters"]["negative_prompt"]
    assert audit["anchor_sources"]["subject"] == "previous"
    assert audit["removed_conflicting_clauses"]


def test_geometry_evidence_separates_extent_contact_and_arrow_time():
    from biovideoagent.agents.reviewer import visual_measurements

    def frame(time, inset, arrow=False):
        rows = {"shell": {"kind": "outline", "id": "shell", "box": [-2, -2, 2, 2]},
                "core": {"kind": "outline", "id": "core", "box": [-inset, -inset, inset, inset]}}
        if arrow:
            rows["arrow"] = {"kind": "force_arrow", "id": "force", "box": [0, 0, .3, .3]}
        return {"time_s": time, "objects": rows}

    ir = {"archetype": "nested_compartments", "compartments": [
        {"id": "shell", "layer_order": 1}, {"id": "core", "layer_order": 2}],
        "events": [{"type": "compartment_transform", "target_id": "core", "start_frac": .25, "end_frac": .5}]}
    result = visual_measurements({"expected_duration": 4, "visual_samples": [
        frame(0, 1), frame(1, 1), frame(1.5, 1.6), frame(2, 1.98, True)]}, ir, "video")
    assert result["samples"][0]["geometry"]["core"]["width"] == 2
    assert result["samples"][-1]["geometry"]["core"]["parent_box_edge_gaps"] == [.02] * 4
    assert result["first_visible_force_s"] == {"force": 2}


def test_local_label_completion_never_cures_flux_through_closed_channel():
    from copy import deepcopy
    import runpy

    reference = Path(__file__).resolve().parents[1] / "rendering/test_geometry_alignment.py"
    proposal = deepcopy(runpy.run_path(str(reference))["split"]())
    channel = proposal["channels"][0]
    channel["initial_gate"] = "closed"
    proposal["particle_populations"] = [{"id": "tracer", "label": "Proton tracer", "shape": "circle",
                                          "color": "#DDF3BC", "host_id": "side_a", "count": 8, "permeant": True}]
    proposal["events"] = [{"id": "transfer", "type": "flux", "species_id": "tracer", "start_frac": .1,
                            "end_frac": .8, "from_host": "side_a", "to_host": "side_b",
                            "through_channel": channel["id"], "count": 4}]
    with pytest.raises(ValueError, match="channel must already be open"):
        preflight_diagram_contract(proposal, {"diagram_labels": [channel["label"]]}, complete_labels=True)
