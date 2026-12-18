from copy import deepcopy

import pytest

from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
from biovideoagent.planning.constraints import PlanStructureError
from biovideoagent.agents.planner import plan
from biovideoagent.planning.validation import validate_plan

FACTS = {"claims": [{"id": "c"}]}
TASK = {"request": "Show a change in orientation.", "duration": 18, "scene_max_duration": 6, "backend": "auto", "require_mixed": True}


def proposal(durations=(3, 5, 5, 5)):
    return {
        "entity_style_guide": [{"entity": "Structure", "geometry": "Oval", "color": "#FFFFFF"}],
        "scenes": [{
            "title": "Turning", "design": "The visible structure rotates in place.",
            "archetype": "natural_motion" if index == 1 else "flow_chain", "modality_route": GENERATIVE if index == 1 else DIAGRAM, "duration": seconds,
            "observable_contract": {"claim_ids": ["c"], "initial_state": "The structure faces left",
                                    **({"transition": {"kind": "view_change", "allowed_change": "Change scale", "cue": "Switch the view"}} if index in (1, 2) else {}),
                                    "visible_action": "The structure turns right", "end_state": "Faces right",
                                    "forbidden_errors": ["Motion in the wrong direction"]},
            "states": [{"state_id": "a", "start": 0, "end": seconds, "condition_label": "Turning"}],
            "captions": [{"text": "The structure turns", "state_id": "a"}],
        } for index, seconds in enumerate(durations)],
    }


def test_normalize_plan_backfills_opening_state_clears_gen_labels_and_design():
    draft = proposal()
    opening = "An elongated structure " + "with a distinct outline " * 12
    draft["scenes"][0]["observable_contract"]["initial_state"] = opening
    draft["scenes"][0]["states"][0]["visual_state"] = "  "
    draft["scenes"][1].update(diagram_labels=["Structure"], design=GENERATIVE)
    original = deepcopy(draft)
    checked = validate_plan(draft, FACTS, 18, scene_max_duration=6)
    assert draft == original
    pose = checked["scenes"][0]["states"][0]["visual_state"]
    assert pose == opening.strip()
    assert checked["scenes"][0]["observable_contract"]["initial_state"] == opening
    assert checked["scenes"][1]["diagram_labels"] == []
    assert "turns right" in checked["scenes"][1]["design"]
    assert {"states[0].visual_state", "diagram_labels", "design"} <= {
        row["field"] for row in checked["normalizations"]}
    calls, events = [], []
    def ask(purpose, prompt, context):
        calls.append(purpose)
        return draft if purpose == "scene_plan" else {"blocker_issues": [], "minor_notes": []}
    assert plan(TASK, FACTS, ask, lambda *row: events.append(row))["normalizations"] == checked["normalizations"]
    assert calls == ["scene_plan", "scene_plan_review"]
    assert any(row[1] == "NORMALIZED" for row in events)


def test_validate_plan_collects_all_structural_errors_with_bounds():
    draft = proposal((6, 2, 5, 5))
    draft["scenes"][0]["states"][0]["start"] = 1
    draft["scenes"][2]["states"][0]["visual_state"] = 123
    with pytest.raises(PlanStructureError) as caught:
        validate_plan(draft, FACTS, 18, scene_max_duration=6)
    errors = caught.value.errors
    assert [(row["scene_id"], row["field"], row["got"]) for row in errors] == [
        ("scene_01", "states[0].start", 1), ("scene_02", "duration", 2),
        ("scene_03", "states[0].visual_state", 123),
    ]
    assert "start=0" in errors[0]["expected"]
    assert "[4, 6]" in errors[1]["expected"] and "GENERATIVE_VISUAL" in errors[1]["expected"]
    assert "a nonempty pose description" in errors[2]["expected"]


def test_validate_plan_duration_floor_by_modality():
    assert validate_plan(proposal(), FACTS, 18, scene_max_duration=6)["scenes"][0]["duration"] == 3
    for durations, scene_id, bounds in [((2, 6, 5, 5), "scene_01", "[3, 6]"),
                                        ((6, 3, 4, 5), "scene_02", "[4, 6]")]:
        with pytest.raises(PlanStructureError) as caught:
            validate_plan(proposal(durations), FACTS, 18, scene_max_duration=6)
        assert caught.value.scene_id == scene_id and bounds in caught.value.errors[0]["expected"]


def test_plan_structural_retry_flags_duplicate_proposal():
    bad = proposal((6, 3, 4, 5))
    bad["entity_style_guide"][0]["color"] = "invalid"
    repeated = dict(reversed(list(deepcopy(bad).items())))
    repeated["scenes"][1].update(design=GENERATIVE, diagram_labels=["Unneeded"])
    bad["scenes"][1].update(design="", diagram_labels=[])
    drafts = iter([bad, repeated, proposal()])
    calls, events = [], []
    def ask(purpose, prompt, context):
        if purpose == "scene_plan_review":
            return {"blocker_issues": [], "minor_notes": []}
        calls.append(context)
        return next(drafts)
    assert plan(TASK, FACTS, ask, lambda *row: events.append(row))["review"]["decision"] == "PASS"
    assert "identical proposal" in calls[2]["feedback"]["instruction"]
    assert calls[2]["feedback"]["errors"][0]["got"] == "invalid"
    assert any(row[1] == "DUPLICATE_PROPOSAL" for row in events)


def test_geometry_description_preserves_detail_without_a_length_gate():
    draft = proposal()
    shape = "Hollow sphere in sagittal section, with a fixed central axis and distinct outer, middle and inner tissue layers."
    draft["entity_style_guide"][0]["geometry"] = shape
    assert validate_plan(draft, FACTS, 18)["entity_style_guide"][0]["geometry"] == shape
    draft["entity_style_guide"][0]["geometry"] = "   "
    with pytest.raises(PlanStructureError, match="nonempty drawing description"):
        validate_plan(draft, FACTS, 18)


def test_macro_scale_and_drawing_mode_survive_validation_independently():
    draft = proposal()
    draft["scenes"][0].update(visual_scale="macro_organism", view_mode="schematic")
    scene = validate_plan(draft, FACTS, 18)["scenes"][0]
    assert (scene["visual_scale"], scene["view_mode"], scene["modality_route"]) == (
        "macro_organism", "schematic", DIAGRAM)
    draft["scenes"][0]["view_mode"] = "natural"
    with pytest.raises(PlanStructureError, match="GENERATIVE_VISUAL"):
        validate_plan(draft, FACTS, 18)


@pytest.mark.parametrize("durations", [(6,), (9, 9)])
def test_short_goal_can_use_fewer_than_three_scenes(durations):
    draft = proposal(durations)
    approved = validate_plan(draft, FACTS, sum(durations))
    assert len(approved["scenes"]) == len(durations)
    assert approved["scenes"][-1]["end"] == sum(durations)


@pytest.mark.parametrize("value", [None, {}])
def test_empty_transition_is_removed(value):
    draft = proposal((8, 7))
    draft["scenes"][0]["observable_contract"]["transition"] = value
    original = deepcopy(draft)
    checked = validate_plan(draft, FACTS, 15)
    assert draft == original
    assert "transition" not in checked["scenes"][0]["observable_contract"]
    assert any(row["action"] == "removed_empty_transition" for row in checked["normalizations"])


def test_transition_cue_shortened_at_word_boundary():
    cue = "Crossfade from a wide view to the enlarged view of the opening."
    assert len(cue) == 63
    draft = proposal((8, 7))
    draft["scenes"][1]["observable_contract"]["transition"] = dict(
        kind="view_change", allowed_change="Enlarge the opening", cue=cue)
    checked = validate_plan(draft, FACTS, 15)
    shortened = checked["scenes"][1]["observable_contract"]["transition"]["cue"]
    assert shortened == "Crossfade from a wide view to the enlarged view of the"
    assert len(shortened) <= 60
    assert any(row["action"] == "shortened_at_word_boundary" for row in checked["normalizations"])


@pytest.mark.parametrize("cue", ["", " ", "Too long. " * 10])
def test_empty_and_very_long_transition_cues_still_fail(cue):
    draft = proposal((8, 7))
    draft["scenes"][1]["observable_contract"]["transition"] = dict(
        kind="view_change", allowed_change="Magnify the structure", cue=cue)
    with pytest.raises(PlanStructureError, match=r"observable_contract.transition"):
        validate_plan(draft, FACTS, 15)
