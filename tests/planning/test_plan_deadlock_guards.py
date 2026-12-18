from types import SimpleNamespace

import pytest

from biovideoagent.harness.archetypes import ArchetypeRegistry
from biovideoagent.workflows.plan_patch import structure_scope
from biovideoagent.workflows.lesson import LessonRun
from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
from biovideoagent.planning.style import MICRO
from biovideoagent.planning.constraints import PlanStructureError
from biovideoagent.planning.validation import _normalize_plan, validate_plan
from biovideoagent.planning.audit import validate_teaching_route
from tests.planning.test_plan_normalization import FACTS, proposal


def test_observation_before_mechanism():
    board=proposal((4,11))
    first,second=board["scenes"]
    first.update(archetype="natural_motion",modality_route=GENERATIVE,visual_scale="macro_organism")
    second.update(archetype="spatial_gradient",modality_route=DIAGRAM)
    second["observable_contract"]["transition"]=dict(kind="view_change",allowed_change="View the mechanism",cue="Inside")
    shots=validate_plan(board,FACTS,15)["scenes"]
    validate_teaching_route(shots,None,True)
    shots[0]["duration"]=7
    with pytest.raises(PlanStructureError) as error:
        validate_teaching_route(shots,None,True)
    assert error.value.field=="duration" and error.value.scene_id=="scene_01"
    assert ("scene_01","duration") in structure_scope(error.value.errors,board)


def test_conflicting_plugin_selection_is_repairable():
    board=proposal((5,5))
    shot=board["scenes"][0]
    shot.update(archetype="natural_motion",visual_scale=MICRO,modality_route=DIAGRAM)
    normalized,_=_normalize_plan(board)
    assert normalized["scenes"][0]["modality_route"]==DIAGRAM
    with pytest.raises(PlanStructureError,match="spatial_gradient") as error:
        validate_plan(board,FACTS,10)
    scope=structure_scope(error.value.errors,board)
    assert all(("scene_01",k) in scope for k in ("modality_route","archetype","view_mode"))


def test_registered_geometry_and_probe():
    board=proposal((5,5))
    for shot in board["scenes"]:
        shot.update(archetype="hinge_valve_aperture",modality_route=DIAGRAM)
        shot["observable_contract"].update(required_geometry=["conduit_flow"],presentation={"renderer":"freeform"})
    checked=validate_plan(board,FACTS,10)
    for shot in checked["scenes"]:
        contract=shot["observable_contract"]
        assert "required_geometry" not in contract
        assert contract["presentation"]==dict(renderer="compiled",spanning_entities=[],simultaneous_panels=1)
    context={"current_proposal":checked}
    assert LessonRun.plan_renderer_evidence(SimpleNamespace(renderers=ArchetypeRegistry()),context) is context


@pytest.mark.parametrize("mode",["selective_membrane","equilibrium_exchange"])
def test_both_region_ids_required(mode):
    plugin=ArchetypeRegistry().plugins["spatial_gradient"]
    ir=plugin.example_specs[mode]
    for region in ir["regions"]:
        key=region["id"]
        with pytest.raises(ValueError,match=f"missing required target '{key}'"):
            plugin.validate(ir | {"label_events":[e for e in ir["label_events"] if e["target_id"]!=key]})
    plugin.validate(ir)
