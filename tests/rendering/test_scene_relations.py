import numpy as np
import pytest

from biology_expert.rendering.diagram_compiler import compile_diagram_ir_to_manim
from biology_expert.rendering.render_relations import contour_observation, leader_observation
from biology_expert.review.scene_relations import (apply_relation_repair, check_compiled_states, comparison,
                                             relation_targets, validate_scene_relations)


@pytest.mark.parametrize("scale", (1, 2))
def test_contact_separation_and_penetration_at_two_resolutions(scale):
    def stroke(offset):
        mask = np.zeros((50*scale, 60*scale), dtype=bool)
        left, right = (10+offset)*scale, (50-offset)*scale
        mask[left:left+scale, left:right] = mask[right-scale:right, left:right] = True
        mask[left:right, left:left+scale] = mask[left:right, right-scale:right] = True
        return mask

    shell, touch, separate = stroke(0), stroke(1), stroke(4)
    assert contour_observation(touch, shell, "all", "edge", "contact")["status"] == "PASS"
    assert contour_observation(separate, shell, "all", "edge", "contact")["status"] == "FAIL"
    assert contour_observation(separate, shell, "all", "edge", "separation")["status"] == "PASS"
    assert contour_observation(stroke(-2), shell, "all", "edge", "contact")["status"] == "FAIL"
    assert contour_observation(touch, shell, "all", "edge", "contact", touch & False, shell)["status"] == "UNMEASURED"


@pytest.mark.parametrize("target", ("marker", "part_7"))
def test_leader_diagnosis_tracks_moving_endpoint_and_obstacles(target):
    wall = {"panel": [-1, -1, 1, 1]}
    for y in (.0, .6):
        contour = [((2, y-.5), (2, y+.5))]
        blocked = leader_observation([(-3, y), (2, y)], contour, wall)
        clear = leader_observation([(-3, y), (-2, 2), (2, 2), (2, y)], contour, wall)
        assert blocked["obstacles"] == ["panel"]
        assert clear["status"] == "PASS"
        assert leader_observation([(-3, y), (2, y)], contour, {})["status"] == "PASS"
        assert comparison([blocked | {"id": target}], [clear | {"id": target}])[0]["status"] == "RESOLVED"


def test_continuity_tracks_offscreen_state_and_local_repair():
    def shot(index, row, **extra):
        return {"scene_id": f"scene_{index:02}", "observable_contract": {
            "claim_ids": ["c1"], "entity_states": {"part": row}, **extra}}
    scenes = [shot(1, {"opening": "open", "end": "open", "visible": False}),
              shot(2, {"opening": "closed", "end": "closed"})]
    faults = validate_scene_relations(scenes, {"c1"})
    assert faults[0]["prior_end"] == "open"
    proposal = {"scenes": scenes}
    targets = relation_targets(faults, proposal)
    corrected = apply_relation_repair(proposal, targets, {"repairs": [
        {"scene_id":"scene_02", "entity_id":"part", "state":{"end":"closed", "events":[
            {"at_frac": .25, "to_state":"closed", "claim_id":"c1"}]}}]})
    assert validate_scene_relations(corrected["scenes"], {"c1"}) == []
    assert corrected["scenes"][1]["observable_contract"]["entity_states"]["part"]["opening"] == "open"
    assert validate_scene_relations([scenes[0], shot(2, {"opening":"closed","end":"closed"}, time_jump=True)], {"c1"}) == []
    with pytest.raises(ValueError, match="inherited opening"):
        check_compiled_states(corrected["scenes"][1], {"channels":[{"id":"part","initial_gate":"closed"}], "events":[]})
    check_compiled_states(corrected["scenes"][1], {"channels":[{"id":"part","initial_gate":"open"}], "events":[
        {"type":"gate_change","channel_id":"part","to_gate":"closed","end_frac":.25}]})


def test_recompile_preserves_ir_and_changes_forbidden_path():
    ir = {
        "archetype":"split_membrane", "orientation":"vertical",
        "barrier":{"id":"divider","label":"Divider","style":"bilayer","color":"#A4C8EF"},
        "compartments":[{"id":"side_a","label":"Left","color":"#23496A"},
                        {"id":"side_b","label":"Right","color":"#493261"}],
        "callouts":[{"target_id":"divider","text":"Divider","appear_frac":0}],
        "channels":[], "particle_populations":[], "events":[],
    }
    a = compile_diagram_ir_to_manim(ir, None, 5)
    key = next(iter(a.leader_bindings))
    path = a.leader_bindings[key]["path"]
    b = compile_diagram_ir_to_manim(ir, None, 5, avoid_leaders={"divider": path})
    assert a.declaration == b.declaration
    assert path != b.leader_bindings[key]["path"]


def test_regression_and_missing_evidence_are_distinct():
    assert comparison([{"id":"a","status":"PASS"}], [])[0]["status"] == "REGRESSION"
    assert comparison([{"id":"a","status":"FAIL"}], [])[0]["status"] == "UNMEASURED"
