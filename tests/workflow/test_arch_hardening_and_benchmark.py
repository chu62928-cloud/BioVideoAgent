import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from biology_expert.renderers import hinge_valve_aperture as hinge
from biology_expert.agents import planner as scene_plan
from biology_expert.harness.archetypes import ArchetypeRegistry
from biology_expert.workflows.production import LessonServices
from biology_expert.rendering.overlay_composer import OverlayComposer
from biology_expert.agents.reviewer import FIXED_LAYOUT_SCOPE
from tests.workflow.test_harness_loop import Fixture
from tests.plugins.test_phase2b_plugins import aperture


@pytest.mark.parametrize("choices,expected", [
    ([" NULL "], "compiled_plugins"),
    ([""], "compiled_plugins"),
    (["NoNe"], "compiled_plugins"),
    (["not_registered", " HINGE_VALVE_APERTURE "], hinge.NAME),
    (["observation_then_mechanism", "natural_motion", " FLOW_CHAIN "], "flow_chain"),
])
def test_archetype_decision_boundary(choices, expected):
    calls = []

    class Captured(Exception):
        pass

    def ask(purpose, prompt, context):
        if purpose == "lesson_archetype":
            i = len(calls)
            calls.append(context)
            assert "Allowed archetype values:" in prompt
            if i:
                assert "Correct the prior response" in prompt
            return {"archetype":choices[i],"explicit_external_macro_observation":False}
        assert purpose == "scene_plan" and context["selected_route"] == expected
        raise Captured

    task = dict(engine="v6",backend="auto",request="Explain the structure.",duration=15)
    with pytest.raises(Captured):
        scene_plan.plan(task,{"claims":[]},ask)
    assert len(calls) == len(choices)


def test_archetype_retry_exhaustion_is_bounded():
    replies = iter([{}, {"archetype":[]}, {"archetype":"unknown"}])
    with pytest.raises(ValueError,match=r"lesson_archetype failed after three responses.*Allowed archetype"):
        scene_plan.plan(dict(engine="v6",backend="auto",request="Explain the structure.",duration=15),
                        {"claims":[]},lambda *_:next(replies))


@pytest.mark.parametrize("case,expected", [
    ("cosmetic","PASS"), ("missing_label","REVISE"), ("wrong_target","REVISE"),
    ("morphology","REVISE"), ("l0_overlap","REVISE"), ("unknown_target","REVISE"),
])
def test_production_review_preserves_semantic_blockers(tmp_path,monkeypatch,case,expected):

    finding = dict(issue="Leader crosses the frame border",status="open",blocking=True,
                   layout_scope=FIXED_LAYOUT_SCOPE,target_ids=["part_leader"])
    report = dict(verdict="REVISE",defect_category="LAYOUT",morphology_pass=case!="morphology",
                  mechanism_pass=True,visual_clarity_pass=False,findings=[finding],actionable_fix="Move the leader.")
    if case in ("missing_label","wrong_target"):
        report["findings"].append(dict(blocking=True,status="open",issue=case,target_ids=["part_leader"]))
    if case == "unknown_target":
        finding["target_ids"] = ["unknown_leader"]
    l0 = dict(passed=True,overlap_count=int(case=="l0_overlap"),out_of_bounds_count=0,metrics={})
    (tmp_path/"object_registry.json").write_text(json.dumps({"objects":[{"id":"part_leader","role":"leader"}]}))

    def critic(*args,supplement,**kwargs):
        assert supplement["compiler_layout"]["target_ids"] == ["part_leader"]
        return report

    monkeypatch.setattr("biology_expert.agents.reviewer.critic",critic)
    monkeypatch.setattr("biology_expert.agents.reviewer.sample_sheet",lambda *args:None)
    monkeypatch.setattr("biology_expert.agents.reviewer.scoped_references",lambda *args:[])
    services = LessonServices(SimpleNamespace(root=tmp_path,models=None,morphology_report={}),{})
    result = services.review({"contract":{"archetype":hinge.NAME}},
                             {"video_path":str(tmp_path/"scene.mp4"),"l0_report_json":json.dumps(l0)})
    assert result["verdict"] == expected
    assert result["findings"][0]["blocking"] is (expected != "PASS")
    assert report["findings"][0]["blocking"] is True


@pytest.mark.parametrize("name", ["flow_chain","spatial_gradient","hinge_valve_aperture","natural_motion"])
def test_only_known_envelope_fields_are_stripped(tmp_path,name):
    fx = Fixture(tmp_path)
    plugin = ArchetypeRegistry().plugins[name]
    fx.registry.plugins[name] = plugin
    spec = next(iter(plugin.example_specs.values()))
    fields = dict(states=[],captions=[],entity_style_guide=[],view_mode="natural",continuity_from_previous=False)
    args = {"archetype": name, "spec": spec | fields}
    result = fx.tool("a","update_scene_spec",**args)
    assert result["ok"],result
    assert result["stripped_envelope_keys"] == sorted(fields.keys() - plugin.allowed_fields)
    if name == "natural_motion":
        assert fx.runner.inspect("a")["draft"]["spec"]["continuity_from_previous"] is False
    args["spec"] |= {"unknown_foo":True}
    bad = fx.tool("a","update_scene_spec",**args)
    assert not bad["ok"] and "unknown_foo" in bad["error"]


@pytest.mark.parametrize("kind", ["static","flow","active"])
def test_static_hold_renders_through_l0(tmp_path,kind):
    ir = aperture("hinged_valve")
    ir.update(initial_value=1,flow_cue=None,transitions=[])
    if kind != "static":
        ir["transitions"] = [dict(id="hold",start_frac=0,end_frac=1,to_value=1)]
    if kind == "flow":
        ir["flow_cue"] = dict(direction="forward",start_frac=0,end_frac=1)
    if kind == "active":
        ir["auxiliary_structures"] = [dict(id="cue",label="Pressure",color="#4D9AE8",role="context",side="top")]
        ir["label_events"].append(dict(target_id="cue",text="Pressure",start_frac=0))
        ir["transitions"][0]["active_auxiliary_ids"] = ["cue"]
    validated = hinge.validate(ir)
    if kind == "static":
        assert validated["static_contrast"] is True

    scene = dict(scene_id="hold",duration=2,title="Stable condition",captions=[])
    code = hinge.compile_ir(ir,scene,tmp_path,SimpleNamespace(relative=str))
    services = LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    _, report = services.render(code,{"contract":scene},tmp_path,None)
    assert report["passed"],report


def test_empty_timed_hold_returns_actionable_error():
    ir = aperture("hinged_valve")
    ir.update(initial_value=1,flow_cue=None,transitions=[dict(id="hold",start_frac=0,end_frac=1,to_value=1)])
    with pytest.raises(ValueError,match=r">=0.15.*transitions=\[\].*flow_cue or active_auxiliary_ids"):
        hinge.validate(ir)


def test_benchmark_runs_one_topic_at_a_time_and_merges_reports(tmp_path,monkeypatch):
    script = Path(__file__).resolve().parents[2]/"scripts/run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark",script)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)

    def write(directory,name,value):
        (directory/name).write_text(json.dumps(value))

    def mock_run(command, **kwargs):
        assert command[command.index("--render-strategy")+1] == "auto"
        directory = Path(command[command.index("--output")+1])
        directory.mkdir()
        if directory.parent.name.startswith("first-"):
            (directory/"calls").mkdir()
            write(directory,"calls/model_calls.json",[dict(provider="qwen",usage={"total_tokens":42})])
            write(directory,"research_agent.json",{"steps":[{},{}]})
            write(directory,"storyboard.json",{"scenes":[dict(scene_id="a",archetype="flow_chain")]})
            write(directory,"result.json",{"release_status":"RESUMABLE"})
            (directory/"trajectory.jsonl").write_text('{"tool_name":"cut_continuity"}\n')
            with sqlite3.connect(directory/"harness_state.sqlite") as db:
                db.executescript("""
                    CREATE TABLE scenes(scene_id,status,storyboard_scene_sha256);
                    INSERT INTO scenes VALUES('a','NEEDS_PRODUCE','hash');
                    CREATE TABLE candidates(scene_id,l0_passed,l1_verdict,storyboard_scene_sha256);
                    INSERT INTO candidates VALUES('a',1,'REVISE','hash');
                    CREATE TABLE cut_repairs(id);
                    INSERT INTO cut_repairs VALUES(1);
                """)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(benchmark.subprocess,"run",mock_run)
    suite = tmp_path/"suite.json"
    write(tmp_path,suite.name,{"topics":[dict(id=k,request=k) for k in ("first","second")]})
    args = ["--suite",str(suite),"--out",str(tmp_path/"runs")]
    assert benchmark.main(args+["--topics","first"]) == 0
    assert benchmark.main(args) == 0
    out = tmp_path/"runs"
    assert len(list(out.glob("first-*"))) == 1
    results = json.loads((out/"benchmark_summary.json").read_text())["topics"]
    first = results["first"]
    assert first["l0"]["rate"] == 1 and first["l1"]["rate"] == 0
    assert first["cut_reviews"] == first["cut_repairs"] == 1
    assert first["research_rounds"] == 2 and first["total_tokens"] == 42
    assert results["second"]["l1"]["rate"] is None and results["second"]["release_status"] == "NO_RESULT"
    assert "flow_chain" in (out/"benchmark_report.md").read_text(encoding="utf-8")
