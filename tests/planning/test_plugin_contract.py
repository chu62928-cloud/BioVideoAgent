from copy import deepcopy
import pytest

from biovideoagent.harness.archetypes import ArchetypeRegistry
from biovideoagent.planning.feasibility import inspect_board
from biovideoagent.rendering.plugins.capability import ApertureIntent, GradientIntent


def test_only_registered_plugins_supply_primitive_intents():
    plugins = ArchetypeRegistry().plugins
    assert plugins["spatial_gradient"].planning_intent is GradientIntent
    assert plugins["hinge_valve_aperture"].planning_intent is ApertureIntent
    assert plugins["natural_motion"].planning_intent is None
    assert plugins["flow_chain"].planning_intent is None


@pytest.mark.parametrize("change,valid", [
    ({}, True), ({"species": ["a", "b", "c"]}, False),
    ({"retained": ["a"]}, False), ({"retained": ["b"], "barrier": "semi_permeable"}, True),
    ({"direction": "outward"}, False), ({"species": []}, False),
    ({"mode": "open_medium", "direction": "outward", "barrier": "permeable"}, False),
    ({"retained": ["x"], "barrier": "semi_permeable"}, False),
])
def test_gradient_contract(change, valid):
    intent = dict(mode="selective_membrane", species=["a", "b"], retained=[],
                  direction="right_to_left", barrier="none") | change
    assert (not GradientIntent.check(intent, ["a","b","left","right"], 2)) is valid


@pytest.mark.parametrize("change,valid", [
    ({}, True), ({"dot_sides": ["left", "left"]}, False),
    ({"mode": "paired_pore"}, False), ({"flow_during": "moving"}, False),
    ({"flow": "reverse_blocked", "flow_during": "closed"}, True),
    ({"flow": "none", "flow_during": "none", "mode": "radial_aperture"}, True),
])
def test_aperture_contract(change, valid):
    intent = dict(mode="hinged_valve", flow="forward", flow_during="open", dot_sides=["top"]) | change
    assert (not ApertureIntent.check(intent, ["base","leaflet","dot","extra"], 2)) is valid


def test_missing_or_wrong_contract_never_passes_declared_checks():
    shot = dict(scene_id="scene_01", archetype="spatial_gradient", observable_contract={}, states=[])
    board = {"scenes":[shot]}
    assert inspect_board(board, {"spatial_gradient":GradientIntent})[0]["issues"]
    assert not inspect_board(board, {})


def test_format_repair_keeps_contract_and_routes_intent_to_review():
    from .test_sequence import context, draft
    from biovideoagent.planning.sequence import sequence_requests
    from biovideoagent.planning.output import StoryboardDraft

    plugin = "spatial_gradient"
    ctx = context(plugin)
    ctx.update(capability_manifest={plugin: ""}, visual_limits={plugin: {"max_managed_labels": 4}})
    outline = draft()
    reply = dict(entity_style_guide=outline["entity_style_guide"], opening=outline["scenes"][0]["beats"][0])
    intent = dict(mode="selective_membrane", species=["Tracer"], retained=[],
                  direction="left_to_right", barrier="none")
    for i, shot in enumerate(outline["scenes"], 1):
        reply[f"scene_{i:02}"] = shot | dict(archetype=plugin, beats=shot["beats"][1:],
                                            diagram_labels=["Tracer", "Left", "Right"], render_intent=intent)
    attempts = []

    def ask(purpose, instruction, data):
        attempts.append(data)
        assert data["plugin_contracts"][plugin] == GradientIntent.view()
        if len(attempts) == 1:
            bad = deepcopy(reply)
            del bad["scene_01"]["title"]
            return bad
        assert data["format_repair"]["errors"][0]["path"] == "scene_01.title"
        return reply

    request = sequence_requests(ask, "", {plugin: GradientIntent})
    board = request("scene_plan", "", ctx)
    assert len(attempts) == 2
    restored = StoryboardDraft.model_validate(board).model_dump()
    assert all(s["observable_contract"]["render_intent"] == intent for s in restored["scenes"])


def test_arrow_contradiction_is_blocked_by_native_counts():
    from biovideoagent.harness.archetypes import gradient_example

    plugin = ArchetypeRegistry().plugins["spatial_gradient"]
    ir = gradient_example("selective_membrane")
    plugin.validate(deepcopy(ir))
    ir["phases"][0]["net_flux_direction"] = "right_to_left"
    with pytest.raises(ValueError, match="requires net_flux_direction"):
        plugin.validate(ir)
