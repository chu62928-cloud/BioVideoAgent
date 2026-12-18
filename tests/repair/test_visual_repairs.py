import json
from types import SimpleNamespace

import pytest
from PIL import ImageColor
from biovideoagent.rendering.plugins import spatial_gradient
from biovideoagent.workflows.production import LessonServices
from biovideoagent.rendering.overlay_composer import OverlayComposer
from biovideoagent.models.gateway import PhaseModels
from tests.plugins.test_phase2b_plugins import compile_case, field
from tests.workflow.test_harness_loop import Fixture


def test_format_retry(tmp_path, monkeypatch):
    for key in ("DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL"):
        monkeypatch.setenv(key, "offline")
    model = PhaseModels(tmp_path, 10)
    attempts = []
    valid = dict(verdict="PASS", morphology_pass=True, mechanism_pass=True,
                 visual_clarity_pass=True, findings=[], actionable_fix="")
    def call(provider, purpose, scene, metadata, send):
        assert metadata["enable_thinking"] and metadata["thinking_budget"]==512
        attempts.append(metadata["format_retry"])
        if len(attempts)==2:
            prompt=dict(zip(send.__code__.co_freevars,(cell.cell_contents for cell in send.__closure__)))["prompt"]
            assert "actionable_fix" in prompt and "findings" in prompt
            return json.dumps(valid)
        return json.dumps({"verdict":"PASS","mechanism_pass":True})
    monkeypatch.setattr(model.ledger, "call", call)
    image = tmp_path/"image.png"
    image.write_bytes(b"mock")
    assert model.vision("l1_review","visual_clarity_pass",image,"scene",context={},diagram=True)==valid
    assert attempts==[False,True]


def test_sprite_alias_and_first_regeneration(tmp_path, monkeypatch):
    fx = Fixture(tmp_path)
    nodes = [dict(id="node_a",entity_name="Subject")]
    fx.tool("a","update_scene_spec",archetype="mock_aperture",spec={"nodes":nodes})
    for name in (" Subject ", " NODE_A "):
        result = fx.runner.invoke("a","manage_sprite",dict(entity_id=name,mode="fetch"))
        assert result["ok"]
    bad = fx.runner.invoke("a","manage_sprite",dict(entity_id="missing",mode="fetch"))
    assert "node_a" in bad["error"]
    state=fx.runner.inspect("a")
    assert list(state["sprites"])==["node_a"]
    state["sprites"]={}
    requested=[]
    def generate(*args,replace_sha):
        requested.append(replace_sha)
        return tmp_path/"sprite"
    monkeypatch.setattr("biovideoagent.workflows.production.fetch_or_generate_sprite",generate)
    services=LessonServices(SimpleNamespace(root=tmp_path),{})
    services.sprite(state,"node_a","regenerate_t2i","")
    assert requested==["unapproved"]


def test_no_membrane_gradient(tmp_path):
    ir = field("selective_membrane")
    ir["barrier"]["style"]="none"
    ir["species"]=ir["species"][:1]
    ir["label_events"]=[e for e in ir["label_events"] if e["target_id"]!="fixed"]
    ir["phases"][0]["process"]="diffuse"
    scene=dict(scene_id="free", duration=2,title="Observation",captions=[])
    code=spatial_gradient.compile_ir(ir,scene,tmp_path,SimpleNamespace(relative=str))
    services=LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    movie,report=services.render(code,{"contract":scene},tmp_path,None)
    assert movie.is_file() and report["passed"],report
    ir["species"][0]["permeant"]=False
    with pytest.raises(ValueError,match="permeant"):
        spatial_gradient.validate(ir)


def test_open_cover_anchor(tmp_path):
    _,_,code=compile_case("curtain_cover",tmp_path)
    r=code.registry
    moving=r["ir"]["moving_structure"]
    obj=next(o for o in r["objects"] if o["id"]==moving["id"])
    from PIL import Image,ImageDraw
    line=obj["leader"]
    assert line==[890,240,690,250]
    for t in (0,1):
        canvas=Image.new("RGB",(1280,720))
        code.frame(ImageDraw.Draw(canvas),r,t)
        assert code.image(t).getpixel(tuple(line[-2:]))==ImageColor.getrgb(moving["color"])
        assert canvas.getpixel(tuple(line[-2:]))==ImageColor.getrgb(moving["color"])
        for x in range(line[2],line[0]+1):
            y=round(line[3]+(line[1]-line[3])*(x-line[2])/(line[0]-line[2]))
            assert canvas.getpixel((x,y))!=ImageColor.getrgb(r["ir"]["reference_structure"]["color"])


def test_producer_view_preserves_execution_contract(tmp_path):
    fx=Fixture(tmp_path)
    fx.runner.ledger.sync(dict(scene_id="a",duration=6,evidence_checklist=["text"*800],
                               states=[dict(start=1,end=5)]))
    state=fx.runner.inspect("a")
    assert "evidence_checklist" not in state["contract"]
    assert state["contract"]["states"]==[dict(start=1,end=5,start_frac=.1667,end_frac=.8333)]
    assert fx.runner.inspect("a",full=True)["contract"]["evidence_checklist"]


def test_gradient_long_barrier_label(tmp_path):
    ir=field("selective_membrane")
    ir["label_events"]+=[dict(target_id=ir["barrier"]["id"],text="Selectively permeable membrane",start_frac=0)]
    scene=dict(scene_id="barrier",duration=2,title="Transport",captions=[])
    code=spatial_gradient.compile_ir(ir,scene,tmp_path,SimpleNamespace(relative=str))
    services=LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    _,report=services.render(code,{"contract":scene},tmp_path,None)
    assert report["passed"],report


def test_conventions_reach_independent_review(tmp_path,monkeypatch):
    from biovideoagent.harness.archetypes import ArchetypeRegistry
    captured={}
    def critic(*args,supplement,**kwargs):
        assert "evidence_checklist" not in args[1]
        captured.update(supplement)
        return {"verdict":"PASS"}
    monkeypatch.setattr("biovideoagent.agents.reviewer.critic",critic)
    monkeypatch.setattr("biovideoagent.agents.reviewer.sample_sheet",lambda *_:None)
    monkeypatch.setattr("biovideoagent.agents.reviewer.scoped_references",lambda *_:[])
    services=LessonServices(SimpleNamespace(root=tmp_path,models=None,morphology_report={}),{})
    for name,plugin in ArchetypeRegistry().capability_manifest().items():
        services.review({"contract":{"archetype":name,"evidence_checklist":["long quotation"]}},{"video_path":str(tmp_path/"v.mp4"),"l0_report_json":'{"metrics":{}}'})
        assert captured["visual_conventions"]==plugin["visual_conventions"] and plugin["visual_conventions"]


def test_dense_transfer_counted_in_decoded_frames(tmp_path):
    ir=field("selective_membrane")
    solute=ir["species"][0]
    solute.update(initial_counts={"left":28,"right":4},final_counts={"left":18,"right":14})
    ir["species"]=[solute]
    ir["label_events"]=[e for e in ir["label_events"] if e["target_id"]!="fixed"]
    scene=dict(scene_id="dense",duration=2,title="Transfer",captions=[])
    code=spatial_gradient.compile_ir(ir,scene,tmp_path,SimpleNamespace(relative=str))
    report=spatial_gradient.audit(code.render(tmp_path),code.registry)
    assert report["passed"],report
    solute["color"]=ir["regions"][0]["tint_color"]
    with pytest.raises(ValueError,match="difference"):
        spatial_gradient.validate(ir)


def test_equilibrium_coverage_and_motion(tmp_path):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    import cv2
    from biovideoagent.parametric_scene import mask
    plugin,_,code=compile_case("equilibrium_exchange",tmp_path)
    r=code.registry
    assert r["paired_crossings"]==2
    frames=[]
    for t in (0,.33,.66,1):
        img=np.asarray(code.image(t))[:,:,::-1].copy()[220:496,195:1086]
        binary=mask(img,r["ir"]["species"][0]["color"]).astype("uint8")
        _,_,stats,centers=cv2.connectedComponentsWithStats(binary)
        points=centers[1:][stats[1:,cv2.CC_STAT_AREA]>=35]
        if t in (0,1):
            for chamber in (points[points[:,0]<445],points[points[:,0]>=445]):
                assert np.ptp(chamber[:,0])>=.6*445
        frames.append(points)
    for a,b in zip(frames,frames[1:]):
        dist=np.linalg.norm(a[:,None]-b,axis=2)
        assert dist[linear_sum_assignment(dist)].mean()>=10
    assert plugin.audit_l0(code.render(tmp_path),r)["passed"]
