import pytest

from biovideoagent.planning.sequence import allocate, compile_outline, options
from biovideoagent.planning.guidance import MIN_SCENE_DURATION, GENERATIVE, DIAGRAM
from biovideoagent.models.structured import OutputError
from biovideoagent.planning.output import StoryboardDraft


def context(route="flow_chain"):
    names = ["flow_chain", "natural_motion"]
    return {"selected_route": route, "capability_manifest": dict.fromkeys(names, ""),
            "timing": {"allowed_scene_counts": [2, 3], "total_duration": 15,
                       "min_scene_duration_by_modality": MIN_SCENE_DURATION,
                       "max_scene_duration": 10, "max_generative_scenes": {2: 2, 3: 2}},
            "visual_limits": {k: {"max_managed_labels": i} for k, i in zip(names, [4, 0])}}


def draft():
    def shot(opening, end):
        return dict(title="Movement", design="One directional path", archetype="flow_chain",
                    route_reason="Show order", visual_scale="macro_organism", claim_ids=["c"],
                    visible_action="Slides to the right", forbidden_errors=["Reversal"],
                    beats=[dict(condition_label="Start", visual_state=opening),
                           dict(condition_label="End", visual_state=end, caption="Moves to the right")])
    return dict(entity_style_guide=[dict(entity="Object", geometry="dot", color="#ffffff")],
                scenes=[shot("Left", "Middle"), shot("INHERIT", "Right")])


def test_continuous_boundary_and_clock():
    board = compile_outline(draft(), context())
    StoryboardDraft.model_validate(board)
    left, right = board["scenes"]
    assert right["observable_contract"]["initial_state"] == right["states"][0]["visual_state"] == "Middle"
    assert left["duration"] + right["duration"] == 15
    assert right["modality_route"] == DIAGRAM
    for shot in board["scenes"]:
        assert shot["states"][0]["start"] == 0
        assert shot["states"][-1]["end"] == shot["duration"]
        assert shot["states"][0]["end"] == shot["states"][1]["start"]


def test_view_change_resets_pose_and_enforces_observation_duration():
    example = draft()
    a,b = example["scenes"]
    a["archetype"] = "natural_motion"
    b["beats"][0]["visual_state"] = "New viewpoint"
    with pytest.raises(OutputError):
        compile_outline(example, context("observation_then_mechanism"))
    b["transition"] = dict(kind="view_change", cue="Closer", allowed_change="Magnification")
    shots = compile_outline(example, context("observation_then_mechanism"))["scenes"]
    assert [s["duration"] for s in shots] == [5,10]
    assert shots[0]["modality_route"] == GENERATIVE
    assert shots[1]["observable_contract"]["initial_state"] == "New viewpoint"


def test_continuous_video_inherits_reference():
    example = draft()
    for shot in example["scenes"]:
        shot["archetype"] = "natural_motion"
    shots = compile_outline(example, context("natural_motion"))["scenes"]
    assert shots[1]["continuity_from_scene_id"] == "scene_01"


@pytest.mark.parametrize("error", ["opening", "reversal", "labels", "plugin", "duration", "quota", "scale"])
def test_never_silently_change_meaning_or_exceed_limits(error):
    example, ctx = draft(), context()
    a,b = example["scenes"]
    if error == "opening": a["beats"][0]["visual_state"] = "INHERIT"
    if error == "reversal": b["beats"][0]["visual_state"] = "Left"
    if error == "labels": a["diagram_labels"] = ["x"] * 5
    if error == "plugin": a["archetype"] = "not_registered"
    if error == "duration": ctx["timing"]["total_duration"] = 30
    if error == "quota":
        ctx["timing"]["max_generative_scenes"][2] = 0
        a["archetype"] = "natural_motion"
    if error == "scale": a["visual_scale"] = "unregistered"
    with pytest.raises(OutputError):
        compile_outline(example, ctx)


def test_slots_require_all_shots_and_derive_opening():
    from biovideoagent.planning.sequence import expand, lesson_type, slots
    ctx = context()
    ctx["capability_manifest"].pop("natural_motion")
    schedule = slots(ctx)
    assert list(schedule) == ["scene_01", "scene_02"]
    model = lesson_type(schedule)
    raw = draft()
    example = dict(entity_style_guide=raw["entity_style_guide"], opening=raw["scenes"][0]["beats"][0])
    for k, shot in zip(schedule, raw["scenes"]):
        example[k] = shot | {"beats": shot["beats"][1:]}
    board = compile_outline(expand(example, schedule, model), ctx)
    assert board["scenes"][1]["states"][0]["visual_state"] == "Middle"
    assert len(board["scenes"][1]["captions"]) == 1
    del example["scene_02"]
    with pytest.raises(OutputError):
        expand(example, schedule, model)


def test_mixed_slots_do_not_allow_unregistered_routes():
    from biovideoagent.planning.sequence import slots
    ctx = context("observation_then_mechanism")
    assert slots(ctx) == {"scene_01": ["natural_motion"], "scene_02": ["flow_chain"]}
    del ctx["capability_manifest"]["natural_motion"]
    with pytest.raises(OutputError):
        slots(ctx)
