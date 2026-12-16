from copy import deepcopy

import pytest
from biology_expert.rendering.diagram_ir import validate_diagram_ir
from biology_expert.rendering.diagram_compiler import DiagramCompiler
from biology_expert.workflows.cut_state import closing_state, inherit_opening


def specimen():
    return {"archetype":"split_membrane","orientation":"horizontal",
            "barrier":{"id":"divider","label":"Divider","color":"#ABCDEF","style":"bilayer"},
            "compartments":[{"id":"side_a","label":"Above","color":"#334455"},
                            {"id":"side_b","label":"Below","color":"#445566"}],
            "channels":[{"id":"gate","label":"Gate","color":"#998877","initial_gate":"open"}],
            "particle_populations":[{"id":"dots","label":"Dots","color":"#88EEFF","shape":"circle",
                                     "host_id":"side_a","count":10,"permeant":True}],
            "events":[{"id":"move","type":"flux","species_id":"dots","through_channel":"gate",
                       "from_host":"side_a","to_host":"side_b","count":4,"waves":2,"start_frac":0.1,"end_frac":.9}]}


def test_visible_regions_and_orientation_reach_actual_compiler():
    previous=validate_diagram_ir(specimen())
    incoming=deepcopy(previous)
    incoming["orientation"]="vertical"
    incoming["events"]=[]
    new=inherit_opening(incoming,closing_state(previous),{})
    assert new["orientation"]=="horizontal" and incoming["orientation"]=="vertical"
    compiler=DiagramCompiler(validate_diagram_ir(new),4)
    compiler.prepare()
    assert sorted(p.host for p in compiler.particles)==["side_a"]*6+["side_b"]*4
    assert closing_state(new)["populations"]["dots"]=={"side_a":6,"side_b":4}


def test_declared_reset_or_other_divider_has_no_implicit_binding():
    old=validate_diagram_ir(specimen())
    new=deepcopy(old)
    new["orientation"]="vertical"
    assert inherit_opening(new,closing_state(old),{"transition":{"kind":"replay"}})==new
    new["barrier"]["id"]="other"
    assert inherit_opening(new,closing_state(old),{})==new


def test_shortage_is_reported_without_creating_particles():
    previous=validate_diagram_ir(specimen())
    next_ir=deepcopy(previous)
    next_ir["events"][0]["count"]=7
    with pytest.raises(ValueError):
        validate_diagram_ir(inherit_opening(next_ir,closing_state(previous),{}))


def test_inventory_aliases_and_scoped_condition_change():
    raw = specimen()
    raw["compartments"][0]["id"] = "region above"
    raw["compartments"][1]["id"] = "region below"
    raw["events"] = []
    dots = raw["particle_populations"][0]
    dots.update(host_id="Above", opening_counts={"Above": 7, "region below": 3})
    previous = validate_diagram_ir(raw)
    assert previous["particle_populations"][0]["opening_counts"] == {"side_a": 7, "side_b": 3}
    incoming = validate_diagram_ir(specimen())
    incoming["particle_populations"].append(dict(incoming["particle_populations"][0], id="other"))
    previous["particle_populations"].append(dict(previous["particle_populations"][0], id="other"))
    changed = inherit_opening(incoming, closing_state(previous),
                              {"transition": {"kind": "condition_change", "changed_population_ids": ["other"]}})
    assert changed["particle_populations"][0]["opening_counts"] == {"side_a": 7, "side_b": 3}
    assert "opening_counts" not in changed["particle_populations"][1]


def test_visible_population_survives_one_shot_omission():
    previous = validate_diagram_ir(specimen())
    incoming = deepcopy(previous)
    incoming.update(particle_populations=[], events=[])
    assert inherit_opening(incoming, closing_state(previous), {})["particle_populations"][0]["count"] == 10
    hidden = {"entity_states": {"dots": {"visible": False}}}
    assert not inherit_opening(incoming, closing_state(previous), hidden)["particle_populations"]


def test_level_marker_is_retained_and_missing_instrument_is_reported():
    from biology_expert.rendering.diagram_renderer import preflight_diagram_contract
    sc = {"observable_contract": {"initial_state": "Marker sits at the lower level."}}
    ir = specimen()
    with pytest.raises(ValueError, match="missing state_trace"):
        preflight_diagram_contract(ir, sc)
    ir["state_trace"] = {"label":"Level","color":"#CCDDEE","baseline_level":.2,
                         "segments":[{"start_frac":0,"end_frac":1,"start_level":.2,"end_level":.7}]}
    assert preflight_diagram_contract(ir, sc)["state_trace"]["display"] == "indicator"
    assert "state_trace" not in preflight_diagram_contract(ir, {"observable_contract":{"initial_state":"Marker crosses the divider."}})


def test_actual_painted_positions_bind_only_when_the_stock_matches():
    from biology_expert.workflows.cut_state import observed_positions
    objects = {"left": {"kind":"outline","id":"side_a","box":[-3,-1,0,1]},
               "dot": {"kind":"particle","id":"dots","box":[-2.2,-.2,-1.8,.2],"paint_visible":True}}
    rows = observed_positions({"objects":objects}, {"dots":{"side_a":1}})
    assert rows == {"dots":{"side_a":[[-2,0]]}}
    assert observed_positions({"objects":objects}, {"dots":{"side_a":2}}) == {}


def test_cut_plan_revision_cannot_edit_facts_or_other_scenes():
    from biology_expert.workflows.cut_revision import revise_cut_plan
    def ask(*args):
        return {"contract_edits": {"claim_ids": ["replacement"]}}
    with pytest.raises(ValueError, match="scope"):
        revise_cut_plan({"scenes":[{"scene_id":"a"},{"scene_id":"b"}]},"b",{}, {},{},ask)


def test_only_the_regions_participating_in_flux_release_the_mobile_markers():
    ir = validate_diagram_ir(specimen())
    compiler = DiagramCompiler(ir, 4)
    compiler.states["third_region"] = "normal"
    row = dict(ir["particle_populations"][0], bound_to_host=False)
    assert compiler.follows_host(row, "third_region")
    assert not compiler.follows_host(row, "side_a")
    assert not compiler.follows_host(row, "side_b")
    assert not compiler.follows_host(row, "exterior")
