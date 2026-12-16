from types import SimpleNamespace
import pytest
from PIL import ImageColor
from biology_expert.harness.archetypes import ArchetypeRegistry
from biology_expert.workflows.production import LessonServices
from biology_expert.rendering.overlay_composer import OverlayComposer
from tests.workflow.test_harness_loop import Fixture


def approved_pair(root):
    fx=Fixture(root)
    for sid in ("a","b"):
        fx.ingest(sid,fx.candidate(sid),"PASS")
    fx.trace.clear()
    return fx


def rejection():
    return dict(passed=False,target_scene_id="b",cut_between=["a","b"],actionable_fix="Keep incoming labels visible")


def test_targeted_cut_loop(tmp_path):
    fx=approved_pair(tmp_path)
    initial=fx.runner.ledger.candidate("b")["candidate_fingerprint"]
    outcomes=iter([rejection(),{"passed":True}])
    fx.continuity=lambda _:next(outcomes)
    def ask(purpose,prompt,context,sid):
        assert sid=="b" and context["scene"]["cut_feedback"]["cut_between"]==["a","b"]
        assert context["scene"]["previous_scene_closing_state"]["approved_spec"]=={"version":1}
        assert fx.runner.ledger.is_rejected_fingerprint(sid,initial)
        assert fx.runner.ledger.scene("a")["status"]=="APPROVED"
        return dict(tool="render_and_check_l0",arguments=dict(scene_id=sid)) if context["scene"]["draft"]["spec"]["version"]==2 else dict(
            tool="update_scene_spec",arguments=dict(scene_id=sid,archetype="mock_aperture",spec={"version":2}))
    fx.ask=ask
    fx.verdicts=["PASS"]
    assert fx.runner.run()["release_status"]=="VIDEO_APPROVED"
    assert fx.trace.count(("render","b"))==1 and ("render","a") not in fx.trace
    assert fx.runner.inspect("b")["cut_feedback"] is None


def test_cut_budget_and_noop(tmp_path):
    fx=approved_pair(tmp_path)
    fx.runner.max_cut_repairs=1
    fx.continuity=lambda _:rejection()
    fx.actions=[("render_and_check_l0",dict(scene_id="b")),
                ("update_scene_spec",dict(scene_id="b",archetype="mock_aperture",spec={"version":2})),
                ("render_and_check_l0",dict(scene_id="b"))]
    fx.verdicts=["PASS"]
    assert fx.runner.run()["release_status"]=="CUT_REVIEW_REQUIRED"
    assert any("NO_OP_IDENTICAL" in r[0] for r in fx.runner.ledger.db.execute("select result_json from tool_invocations"))
    assert fx.trace.count(("render","b"))==1


def test_resume_cut_at_l0(tmp_path):
    fx=approved_pair(tmp_path)
    assert fx.runner.ledger.reopen_cut("b",rejection(),2)
    fx.candidate("b",version=2)
    fx.restart()
    fx.verdicts=["PASS"]
    fx.trace.clear()
    assert fx.runner.run()["release_approved"]
    assert fx.trace==[("review","b"),("cuts",2)]


@pytest.mark.parametrize("mode",["selective_membrane","equilibrium_exchange"])
def test_continuous_medium_without_seam(tmp_path,mode):
    plugin=ArchetypeRegistry().plugins["spatial_gradient"]
    ir=plugin.example_specs[mode]
    ir["regions"][1]["tint_color"]="#455155"
    scene=dict(scene_id="trial",title="Transport",duration=2,captions=[])
    code=plugin.compile(ir,scene,tmp_path,SimpleNamespace(relative=str))
    frame=code.image(0)
    color=ImageColor.getrgb(ir["regions"][0]["tint_color"])
    for x in (638,640,642,800):
        for y in range(224,234):
            assert frame.getpixel((x,y))==color
    services=LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    _,report=services.render(code,{"contract":scene},tmp_path,plugin)
    assert report["passed"],report


def test_cut_repair_rejects_same_video_before_binding_or_review(tmp_path, monkeypatch):
    from pathlib import Path

    fx = approved_pair(tmp_path)
    initial = fx.runner.ledger.candidate("b")
    sha = initial["video_sha256"]
    assert fx.runner.ledger.reopen_cut("b",rejection(),2)
    fx.restart()
    ledger = fx.runner.ledger
    assert ledger.rejected_cut_video_sha256("b") == {sha}
    assert ledger.rejected_cut_video_sha256("a") == set()
    assert ledger.cut_feedback("b")["rejected_cut_video_sha256"] == [sha]

    render = fx.render
    def same_video(code, state, folder, plugin):
        video, report = render(code, state, folder, plugin)
        video.write_bytes(Path(initial["video_path"]).read_bytes())
        return video,report

    monkeypatch.setattr(fx,"render",same_video)
    args = {"archetype":"mock_aperture","spec":{"version":2}}
    assert fx.tool("b","update_scene_spec",**args)["ok"]
    response = fx.tool("b","render_and_check_l0")
    assert response["error"] == "NO_OP_IDENTICAL_TO_CUT_REJECTED_VIDEO"
    assert "visibly correct" in response["hint"]
    assert not ledger.candidate("b")
    assert not fx.tool("b","request_l1_review")["ok"]
    assert ("review","b") not in fx.trace
    assert ledger.db.execute("SELECT count(*) FROM cut_repairs").fetchone()[0] == 1
    assert ledger.db.execute("SELECT count(*) FROM candidates WHERE scene_id='b'").fetchone()[0] == 1

    monkeypatch.setattr(fx,"render",render)
    assert fx.candidate("b",version=3) != sha
    fx.verdicts=["PASS"]
    assert fx.tool("b","request_l1_review")["verdict"] == "PASS"
