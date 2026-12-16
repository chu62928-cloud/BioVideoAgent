from types import SimpleNamespace

import pytest

from biology_expert.workflows.production import dispatch
from biology_expert.workflows.preflight import InfrastructureError, preflight_env_check
from biology_expert.planning.validation import validate_plan
from biology_expert.models.gateway import _require
from tests.planning.test_plan_hotfix import FACTS, proposal
from tests.plugins.test_phase2b_plugins import test_release_frame_measurements as check_release


@pytest.mark.parametrize("value",[None,"unknown","unsupported"])
def test_scene_requires_registered_route_or_explanation(value):
    board=proposal()
    shot=board["scenes"][0]
    shot.pop("unsupported_reason")
    shot["archetype"]=value
    with pytest.raises(ValueError,match="archetype|unsupported_reason"):
        validate_plan(board,FACTS,18)


@pytest.mark.parametrize("presentation",[{"simultaneous_panels":2},{"renderer":"freeform"}])
def test_compiled_route_requires_single_panel(presentation):
    board=proposal()
    shot=board["scenes"][0]
    shot["archetype"]="flow_chain"
    shot["observable_contract"]["presentation"]=presentation
    checked=validate_plan(board,FACTS,18)
    assert checked["scenes"][0]["observable_contract"]["presentation"]==dict(simultaneous_panels=1,renderer="compiled",spanning_entities=[])


def test_gap_stops_before_services(tmp_path):
    result=dispatch(SimpleNamespace(root=tmp_path),{"scenes":[{"scene_id":"a","modality_route":
        "PROGRAMMATIC_DIAGRAM","archetype":"unsupported","unsupported_reason":"volume rendering"}]}, {})
    assert result["release_status"]=="CAPABILITY_GAP" and result["gaps"][0]["reason"]=="volume rendering"


def test_missing_provider_stops_preflight(tmp_path,monkeypatch):
    monkeypatch.delenv("WAN_WORKSPACE_ID",raising=False)
    with pytest.raises(InfrastructureError,match="WAN_WORKSPACE_ID"):
        preflight_env_check(tmp_path,{})
    with pytest.raises(InfrastructureError,match="WAN_WORKSPACE_ID"):
        _require(["WAN_WORKSPACE_ID"])
    assert not (tmp_path/"calls").exists()


@pytest.mark.parametrize("mode",["curtain_cover","open_medium","selective_membrane"])
def test_compiled_pixels_after_overlay(tmp_path,mode):
    check_release(tmp_path,mode)


def test_inaccessible_parent_stops_preflight(tmp_path,monkeypatch):
    import os
    if os.geteuid()!=0:
        pytest.skip("Requires the Linux sandbox launcher's root privileges")
    for name in ("DEEPSEEK_MODEL","DEEPSEEK_BASE_URL","DEEPSEEK_API_KEY","DASHSCOPE_API_KEY","QWEN_BASE_URL","QWEN_MODEL","WAN_WORKSPACE_ID"):
        monkeypatch.setenv(name,"offline")
    launcher=tmp_path/"sandbox_exec.py"
    launcher.touch()
    monkeypatch.setenv("BIOVIDEO_SANDBOX",str(launcher))
    private=tmp_path/"private"
    private.mkdir(mode=0o700)
    with pytest.raises(InfrastructureError,match="62001"):
        preflight_env_check(private/"run",{})
    assert not (private/"run/calls").exists()


def test_producer_supplies_archetype_once(tmp_path):
    from tests.workflow.test_harness_loop import Fixture
    from tests.plugins.test_phase2b_plugins import aperture
    fixture=Fixture(tmp_path)
    ir=aperture("curtain_cover")
    name=ir.pop("archetype")
    fixture.runner.ledger.sync({"scene_id":"a","archetype":name})
    assert fixture.tool("a","update_scene_spec",archetype=name,spec=ir)["ok"]
    assert fixture.runner.inspect("a")["draft"]["spec"]["archetype"]==name
