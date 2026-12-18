"""Offline checkpoint acceptance. All model, rendering and critic I/O is local."""
from types import SimpleNamespace
import json
import pytest

from biovideoagent.harness.archetypes import ArchetypePlugin, ArchetypeRegistry
from biovideoagent.workflows.scenes import LessonHarnessRunner
from biovideoagent.workflows.artifacts import load,save


class Fixture:
    def __init__(self,root):
        self.root = root
        self.ledger = SimpleNamespace(remaining=lambda provider,scene=None,purpose=None: 100)
        self.trace = []
        self.actions = []
        self.verdicts = []
        self.registry = ArchetypeRegistry()
        self.registry.register(ArchetypePlugin("mock_aperture","aperture","opening",dict,
            lambda spec,scene,folder,ctx: spec,lambda video,registry: {"passed":True}))
        save(root/"storyboard.json",{"scenes":[{"scene_id":s} for s in ("a","b")]})
        self.restart()

    def restart(self):
        self.runner = LessonHarnessRunner(self.root,self,self,registry=self.registry,compiler_version="1")
        for scene in self.prepare({})["scenes"]:
            self.runner.ledger.sync(scene)

    def prepare(self,manifest):
        return load(self.root/"storyboard.json")

    def validate_board(self,board):
        assert len(board["scenes"])==2

    def ask(self,purpose,prompt,context,sid):
        self.trace.append(("ask",sid))
        name,args = self.actions.pop(0)
        return {"tool":name,"arguments":args}

    def context(self,state):
        return self

    def render(self,code,state,folder,plugin):
        self.trace.append(("render",state["scene_id"]))
        video = folder/"scene.mp4"
        video.write_text(json.dumps([state["scene_id"],code,state["sprites"]]))
        return video,plugin.audit_l0(video,{})

    def review(self,state,c):
        self.trace.append(("review",state["scene_id"]))
        v = self.verdicts.pop(0)
        if v=="interrupt":
            raise TimeoutError("offline")
        return {"verdict":v,"findings":["stray strokes","incorrect timing"] if v=="REVISE" else []}

    def sprite(self,state,entity,mode,reason):
        path = self.root/"sprite"
        path.write_text("clean")
        return {"path":str(path)}

    def revise(self,state,reason,conflicts,manifest):
        return state["contract"] | {"change":reason}

    def continuity(self,candidates):
        self.trace.append(("cuts",len(candidates)))
        return {"passed":True}

    def stitch(self,candidates):
        path = self.root/"video"
        path.write_text("".join(c["video_sha256"] for c in candidates))
        return path

    def verify_decode(self,path):
        assert path.stat().st_size>0

    def tool(self,sid,name,**args):
        return self.runner.invoke(sid,name,{"scene_id":sid,**args})

    def candidate(self,sid="a",version=1):
        self.tool(sid,"update_scene_spec",archetype="mock_aperture",spec={"version":version})
        self.tool(sid,"render_and_check_l0")
        return self.runner.ledger.candidate(sid)["video_sha256"]

    def ingest(self,sid,sha,verdict):
        return self.runner.ingest_review_result(sid,sha,"l1",verdict,{"verdict":verdict})


@pytest.fixture
def fx(tmp_path):
    return Fixture(tmp_path)


def test_ingest_duplicate_and_conflict(fx):
    sha=fx.candidate()
    assert fx.ingest("a",sha,"PASS")==fx.ingest("a",sha,"PASS")
    with pytest.raises(ValueError,match="Conflicting"):
        fx.ingest("a",sha,"REVISE")


def test_late_pass(fx):
    sha=fx.candidate()
    fx.candidate(version=2)
    assert fx.ingest("a",sha,"PASS")["error"]=="STALE_CANDIDATE_IGNORED"


def test_noop_blocks_render(fx):
    fx.ingest("a",fx.candidate(),"REVISE")
    trace=fx.trace.copy()
    assert fx.tool("a","render_and_check_l0")["error"]=="NO_OP_IDENTICAL_TO_REJECTED_CANDIDATE"
    assert fx.trace==trace


def test_compound_repair(fx):
    fx.candidate()
    fx.verdicts=["REVISE","PASS"]
    fx.tool("a","request_l1_review")
    fx.ingest("b",fx.candidate("b"),"PASS")
    fx.actions=[("manage_sprite",{"entity_id":"subject","mode":"regenerate_t2i"}),
                ("update_scene_spec",{"scene_id":"a","archetype":"mock_aperture","spec":{"version":2}}),
                ("render_and_check_l0",{"scene_id":"a"})]
    assert fx.runner.run()["release_status"]=="VIDEO_APPROVED"
    assert not fx.actions


def test_interrupted_critic(fx):
    fx.candidate()
    fx.verdicts=["interrupt","PASS"]
    fx.tool("a","request_l1_review")
    fx.ingest("b",fx.candidate("b"),"PASS")
    fx.restart()
    fx.trace.clear()
    assert fx.runner.run()["release_approved"]
    assert fx.trace==[("review","a"),("cuts",2)]


def test_restart_after_repair_render(fx):
    fx.ingest("a",fx.candidate(),"REVISE")
    fx.ingest("b",fx.candidate("b"),"PASS")
    fx.candidate(version=2)
    fx.restart()
    fx.trace.clear()
    fx.actions=[("request_l1_review",{"scene_id":"a"})]
    fx.verdicts=["PASS"]
    assert fx.runner.run()["release_approved"]
    assert fx.trace==[("review","a"),("cuts",2)]


def test_escalation_and_gap(fx):
    fx.ingest("b",fx.candidate("b"),"PASS")
    fx.candidate()
    fx.tool("a","escalate_to_director",reason="scope",conflicting_requirements=["timing"])
    assert fx.runner.ledger.scene("a")["status"]=="NEEDS_PRODUCE"
    assert fx.runner.ledger.scene("b")["status"]=="APPROVED"
    fx.tool("a","declare_gap_and_stop",missing_capability="orientation",evidence="frame 12")
    assert not fx.runner.run()["release_approved"]
    assert fx.runner.ledger.scene("a")["status"]=="CAPABILITY_GAP"


def test_registered_plugin_publishes_and_reuses(fx):
    for sid in ("a","b"):
        fx.ingest(sid,fx.candidate(sid),"PASS")
    assert fx.runner.run()["release_approved"]
    fx.trace.clear()
    assert fx.runner.run()["release_approved"]
    assert not fx.trace


def test_uncertain_external_action_not_reissued(fx):
    args = {"entity_id":"subject","mode":"regenerate_t2i"}
    def crash(*_):
        raise SystemExit("after provider submission")
    fx.sprite = crash
    with pytest.raises(SystemExit):
        fx.runner.invoke("a","manage_sprite",args)
    fx.restart()
    assert fx.runner.invoke("a","manage_sprite",args)["error"]=="IN_FLIGHT_RECONCILIATION_REQUIRED"


def test_modified_approved_bytes_block_publication(fx):
    for sid in ("a","b"):
        fx.ingest(sid,fx.candidate(sid),"PASS")
    from pathlib import Path
    Path(fx.runner.ledger.candidate("b")["video_path"]).write_bytes(b"changed")
    assert not fx.runner.run()["release_approved"]
    assert ("cuts",2) not in fx.trace


def test_approved_handoff_reaches_producer_and_cut_director(fx, monkeypatch):
    from biovideoagent.workflows.production import LessonServices

    board = {"scenes":[{"scene_id":sid,"archetype":"mock_aperture"} for sid in ("a", "b")]}
    save(fx.root/"storyboard.json", board)
    fx.restart()
    colors = {"layer":"#555555", "trace":"#E11D48"}
    spec = {"colors":colors, "opening":[0,1], "opening_window":[.25,.75],
            "growth":[.1,.9], "view":"local", "channels":1,
            "label_events":[{"id":"old","start_frac":.714286}], "phase_window":"legacy"}
    assert fx.tool("a", "update_scene_spec", archetype="mock_aperture", spec=spec)["ok"]
    fx.tool("a", "render_and_check_l0")
    assert "previous_scene_handoff" not in fx.tool("b", "inspect_scene_state")
    sha = fx.runner.ledger.candidate("a")["video_sha256"]
    fx.ingest("a", sha, "PASS")
    expected = {"scene_id":"a", "archetype":"mock_aperture", "colors":colors,
                "terminal_values":{"opening":1, "growth":.9},
                "scalar_controls":{"view":"local", "channels":1}}
    assert fx.tool("b", "inspect_scene_state")["previous_scene_handoff"] == expected
    initial_calls = []

    def producer_ask(purpose, prompt, context, sid):
        assert context["previous_scene_handoff"] == expected
        assert "[end, end]" in prompt
        assert "Never copy *_window or label_events.start_frac" in prompt
        previous = context["scene"]["previous_scene_closing_state"]
        for group in ("visible", "approved_spec"):
            assert not ({"label_events", "opening_window", "phase_window"} & previous[group].keys())
        initial_calls.append(sid)
        return {"tool":"declare_gap_and_stop", "arguments":{"scene_id":sid,
                "missing_capability":"offline only", "evidence":"fixture"}}

    monkeypatch.setattr(fx, "ask", producer_ask)
    fx.runner.producer.run(fx.runner, "b")
    assert initial_calls == ["b"]

    fx.verdicts = ["PASS"]
    fx.tool("b", "update_scene_spec", archetype="mock_aperture", spec=spec)
    fx.tool("b", "render_and_check_l0")
    fx.tool("b", "request_l1_review")
    feedback = {"target_scene_id":"b", "cut_between":["a","b"], "actionable_fix":"Carry the prior endpoint."}
    assert fx.runner.ledger.reopen_cut("b", feedback, 2)
    state = fx.runner.inspect("b", full=True)
    director_calls = []

    def director_ask(purpose, prompt, context):
        assert purpose == "harness_director_revision"
        assert context["previous_scene_handoff"] == expected
        assert context["cut_feedback"]["actionable_fix"] == feedback["actionable_fix"]
        assert "[end, end]" in prompt
        director_calls.append(purpose)
        return {"scene":context["scene"]}

    service = LessonServices(SimpleNamespace(root=fx.root, task={}, ask=director_ask), {})
    service.revise(state, "Fix cut", [], fx.registry.capability_manifest())
    assert director_calls == ["harness_director_revision"]
    fx.runner.producer.run(fx.runner, "b")
    assert initial_calls == ["b","b"]


def test_saved_and_duplicate_drafts_point_to_render_until_candidate_exists(fx):
    args = {"archetype":"mock_aperture","spec":{"version":1}}
    first = fx.tool("a","update_scene_spec",**args)
    assert first["next_tool"] == "render_and_check_l0" and not first["draft_already_saved"]
    assert "Draft validated and saved (unrendered)" in first["message"]
    duplicate = fx.tool("a","update_scene_spec",**args)
    assert duplicate["next_tool"] == "render_and_check_l0" and duplicate["draft_already_saved"]
    assert "Your next tool call MUST be render_and_check_l0" in duplicate["message"]
    fx.tool("a","render_and_check_l0")
    assert "next_tool" not in fx.tool("a","update_scene_spec",**args)


def test_producer_injects_normalized_anchors_and_renders_a_duplicate_unrendered_draft(fx, monkeypatch):
    states = [{"state_id":"s1","start":0,"end":2},{"state_id":"s2","start":2,"end":4}]
    expected = [{"state_id":"s1","start_s":0,"end_s":2,"start_frac":0.0,"end_frac":0.5},
                {"state_id":"s2","start_s":2,"end_s":4,"start_frac":0.5,"end_frac":1.0}]
    scene = {"scene_id":"a","archetype":"mock_aperture","states":states,"duration":4,
             "diagram_labels":["Trace"],"events":[{"kind":"label","text":"Trace","state_id":"s2"}]}
    save(fx.root/"storyboard.json",{"scenes":[scene,{"scene_id":"b"}]})
    fx.restart()
    asks = []

    def ask(purpose, prompt, context, sid):
        assert context["state_time_anchors"] == expected
        assert context["label_time_anchors"] == [{"text":"Trace","start_s":2,"start_frac":.5}]
        assert "*_window[0]" in prompt and "start_frac" in prompt
        if asks:
            assert context["observations"][-1]["result"]["next_tool"] == "render_and_check_l0"
        asks.append(sid)
        return {"tool":"update_scene_spec","arguments":{"scene_id":"a","archetype":"mock_aperture",
                    "spec":{"value":[0,1],"value_window":[.5,1]}}}

    monkeypatch.setattr(fx,"ask",ask)
    fx.verdicts = ["PASS"]
    fx.runner.producer.run(fx.runner,"a")
    assert asks == ["a","a"]
    assert fx.trace == [("render","a"),("review","a")]
    assert fx.runner.ledger.scene("a")["status"] == "APPROVED"
