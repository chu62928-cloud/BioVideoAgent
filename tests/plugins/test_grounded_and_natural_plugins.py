from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image,ImageDraw,ImageChops

from biovideoagent.rendering.plugins import hinge_valve_aperture as hinge, natural_motion
from biovideoagent.harness.archetypes import ArchetypeRegistry
from biovideoagent.workflows.production import LessonServices,dispatch
from biovideoagent.rendering.overlay_composer import OverlayComposer, ffmpeg
from biovideoagent.state import digest
from biovideoagent.workflows.artifacts import save,load
from tests.plugins.test_phase2b_plugins import aperture, field


def cross_section(folder,mode="curtain_cover"):
    ir=aperture(mode)
    ir["transitions"]=ir["transitions"][:1]
    scene=dict(scene_id="demo",duration=2,diagram_labels=[],captions=[],title="Closure")
    code=hinge.compile_ir(ir,scene,folder,SimpleNamespace(relative=str,bound_sprites={}))
    return scene,code


@pytest.mark.parametrize("mode",["curtain_cover","radial_aperture","paired_pore"])
@pytest.mark.parametrize("fault",[None,"reverse","freeze","drift"])
def test_cross_section_end_to_end(tmp_path,fault,mode):
    scene,code=cross_section(tmp_path,mode)
    assert code.registry["ref_box"]==[510,235,770,485]
    original=code.image
    if fault=="reverse":
        code.image=lambda t:original(1-t)
    elif fault=="freeze":
        code.image=lambda t:original(0)
    elif fault=="drift":
        code.image=lambda t:ImageChops.offset(original(t),round(60*t),round(25*t))
    _,report=LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{}).render(code,{"contract":scene},tmp_path,None)
    assert report["passed"]==(fault is None),report
    if fault=="drift":
        assert not next(r for r in report["metrics"]["registered_motion"]["events"] if r["id"]=="fixed_reference")["passed"]


def test_indicator_identity_and_connection(tmp_path):
    ir=aperture("curtain_cover")
    ir["auxiliary_structures"]=[dict(id=k,label=k,role="context",side=k,color="#D43868") for k in ("left","right")]
    with pytest.raises(ValueError,match="distinct"):
        hinge.validate(ir)
    ir["auxiliary_structures"].pop()
    ir["label_events"].append(dict(target_id="left",text="left",start_frac=0))
    code=hinge.compile_ir(ir,dict(scene_id="a",duration=2),tmp_path,SimpleNamespace(relative=str))
    img=code.image(.5)
    assert (255,255,255) not in img.crop((407,449,429,472)).getdata()
    assert (102,119,133) in img.crop((435,350,510,460)).getdata()


def test_registry_and_gradient_vocabulary():
    registry=ArchetypeRegistry()
    for plugin in registry.plugins.values():
        for example in plugin.example_specs.values():
            plugin.validate(example)
    built_ins = {name for name, plugin in registry.plugins.items() if plugin.source_sha256 is None}
    assert built_ins == {"flow_chain", "spatial_gradient", "hinge_valve_aperture", "natural_motion"}
    assert "circle, square or diamond" in registry.plugins["spatial_gradient"].visual_conventions
    with pytest.raises(ValueError,match="unlabeled"):
        natural_motion.validate(natural_motion.EXAMPLE | {"keyframe_prompt":"Add labels."})


@pytest.mark.parametrize("mixed",[False,True])
def test_managed_natural_course(tmp_path,monkeypatch,mixed):
    calls=[]
    class Wan:
        def keyframe(self,scene,spec,folder):
            calls.append("t2i")
            folder.mkdir()
            key=folder/"key.png"
            Image.new("RGB",(640,360),"#BA965B").save(key)
            return key
        def motion(self,scene,spec,key,approval,folder):
            calls.append(("i2v",key.name))
            raw=folder/"wan_raw.mp4"
            ffmpeg("-y","-f","lavfi","-i","testsrc2=size=640x360:rate=30","-t","2",raw)
            return raw
    class Models:
        ledger=SimpleNamespace(remaining=lambda *args:20)
        def ask(self,purpose,prompt,context,sid):
            scene=context["scene"]
            if scene["draft"]:
                return dict(tool="render_and_check_l0",arguments=dict(scene_id=sid))
            name=scene["contract"]["archetype"]
            ir=field("selective_membrane") if name=="spatial_gradient" else natural_motion.EXAMPLE | {"continuity_from_previous":not mixed and sid=="b"}
            return dict(tool="update_scene_spec",arguments=dict(scene_id=sid,archetype=name,spec=ir))
    scenes=[dict(scene_id=sid,title="Observation",duration=(5 if sid=="a" else 10) if mixed else 2,captions=[],archetype=name,
                 modality_route="PROGRAMMATIC_DIAGRAM" if name=="spatial_gradient" else "GENERATIVE_VISUAL")
            for sid,name in (("a",natural_motion.NAME),("b","spatial_gradient" if mixed else natural_motion.NAME))]
    if mixed:
        scenes[1]["observable_contract"]={"transition":dict(kind="view_change",allowed_change="Show the microscopic mechanism",cue="Inside the tissue")}
    board=dict(scenes=scenes)
    save(tmp_path/"storyboard.json",board)
    def stitch(scenes,replacements,assembly):
        assembly.mkdir(exist_ok=True)
        paths=[tmp_path/replacements[s["scene_id"]]["video"] for s in scenes]
        out=assembly/"combined.mp4"
        ffmpeg("-y","-i",paths[0],"-i",paths[1],"-filter_complex","[0:v][1:v]concat=n=2:v=1:a=0",out)
        if mixed:
            from biovideoagent.workflows.video_continuity import review_cuts, DIMENSIONS
            class CutReviewer:
                def vision(self,purpose,prompt,board,sid, *, references=(), context):
                    assert "Inside the tissue" in str(context) and references
                    from biovideoagent.workflows.video_continuity import cut_board
                    # Use the same printed frame identifiers as the physical evidence board.
                    evidence=sorted(board.parent.glob("frame_*.png"))
                    numbers=[int(p.stem.split("_")[-1]) for p in evidence]
                    tags=cut_board(evidence,board.parent/"mock_reader.png",numbers)
                    return dict(frame_tags=tags,checks={k:dict(status="PASS",before="external observation",
                                after="declared mechanism view") for k in DIMENSIONS})
            checked=review_cuts(out,scenes,paths,assembly/"cut",CutReviewer())
            assert checked["passed"],checked
            return out,dict(continuity=checked)
        return out,dict(continuity=dict(passed=True))
    from biovideoagent.workflows.artifacts import RunState

    models = Models()
    def vision(purpose, *_, context):
        if purpose == "blind_motion_description":
            return {"summary": "Movement", "findings": [
                {"time_s": 0.1, "frame_evidence": "A marker moves", "explanation": "Movement visible"}]}
        return {"verdict":"PASS", "failure_types":[], "findings":[], "summary":"Visible motion"}
    models.vision = vision
    lesson=SimpleNamespace(root=tmp_path,task={"request":"Show a visible movement"},ask=None,
                           relative=lambda p:str(p.relative_to(tmp_path)),state=RunState(tmp_path),
                           overlay=OverlayComposer(),wan=Wan(),models=models,stitch=stitch)
    monkeypatch.setattr("biovideoagent.workflows.preflight.preflight_env_check",lambda *_:None)
    monkeypatch.setattr(natural_motion,"review_keyframe",lambda *args:{"passed":True})
    monkeypatch.setattr(LessonServices,"review",lambda *args:{"verdict":"PASS"})
    result=dispatch(lesson,board,{})
    assert result["release_status"]=="VIDEO_APPROVED"
    assert calls.count("t2i")==1
    if not mixed:
        assert calls[-1]==("i2v","continuity_keyframe.png")


@pytest.mark.parametrize("mode",["radial_aperture","paired_pore","hinged_valve"])
def test_cross_section_modes(tmp_path,mode):
    scene,code=cross_section(tmp_path,mode)
    report=hinge.audit(code.render(tmp_path),code.registry)
    assert report["passed"],report


def test_baseplate_approval_cache(tmp_path):
    from biovideoagent.rendering.baseplate import fetch
    from biovideoagent.models.gateway import CallLedger
    ledger=CallLedger(tmp_path)
    calls=[]
    def request(*args):
        assert "#" not in args[4]
        calls.append("t2i")
        return "mock",{}
    def download(url,path):
        Image.new("RGB",(440,320),"#080D15").save(path,format="PNG")
    def vision(purpose,prompt,path,sid, *, context):
        assert ledger.remaining("qwen",sid,purpose)>0
        calls.append("vision")
        return dict(approved=True,reason="clear",anchor_box=[.2,.3,.8,.7])
    lesson=SimpleNamespace(root=tmp_path,wan=SimpleNamespace(_request=request,_download=download),
                           models=SimpleNamespace(vision=vision))
    ir=aperture("curtain_cover")
    state=dict(scene_id="a",draft=dict(spec=ir))
    one=fetch(lesson,state,ir["reference_structure"],"fetch","")
    two=fetch(lesson,state | {"scene_id":"b"},ir["reference_structure"],"fetch","")
    assert one==two and calls==["t2i","vision"]


def test_independent_movements_rejected():
    with pytest.raises(ValueError,match="one dominant"):
        natural_motion.validate(natural_motion.EXAMPLE | {"motion_prompt":"One part bends; meanwhile a second part detaches."})


def test_retired_baseplate_does_not_affect_new_section(tmp_path):
    scene,code=cross_section(tmp_path)
    legacy=SimpleNamespace(relative=str,bound_sprites={"ref":{"kind":"baseplate","path":"missing"}})
    current=hinge.compile_ir(code.registry["ir"],scene,tmp_path,legacy)
    assert current.image(.5).tobytes()==code.image(.5).tobytes()


def test_natural_plugin_controls_route_before_validation():
    from biovideoagent.planning.guidance import GENERATIVE, NATURAL_PLAN_PROMPT
    from biovideoagent.planning.validation import _normalize_scene
    shot,changes=_normalize_scene(dict(archetype="natural_motion",view_mode="schematic",
                                       modality_route=GENERATIVE),"scene_01")
    assert shot["modality_route"]==GENERATIVE and shot["view_mode"]=="natural"
    assert changes and "GENERATIVE_VISUAL" in NATURAL_PLAN_PROMPT


def test_cut_evidence_samples_within_each_state(tmp_path):
    from biovideoagent.agents.reviewer import sample_sheet
    raw=tmp_path/"moving.mp4"
    ffmpeg("-y","-f","lavfi","-i","testsrc2=size=320x180:rate=30","-t","3",raw)
    target=tmp_path/"cut.jpg"
    scene=dict(scene_id="a",duration=3,states=[dict(start=i,end=i+1) for i in range(3)])
    sample_sheet(raw,scene | {"review_state_midpoints":True},target)
    times=[tile["time_s"] for tile in load(target.with_suffix(".tiles.json"))]
    assert times==sorted(times) and all(t in times for t in (.5,1.5,2.5))
