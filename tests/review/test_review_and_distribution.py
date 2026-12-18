from collections import Counter
from types import SimpleNamespace

import pytest
from biovideoagent.rendering.plugins import hinge_valve_aperture as hinge
from biovideoagent.harness.archetypes import ArchetypeRegistry
from biovideoagent.workflows.production import LessonServices
from biovideoagent.rendering.overlay_composer import OverlayComposer
from biovideoagent.agents.reviewer import review_seconds
from tests.plugins.test_phase2b_plugins import aperture
from tests.workflow.test_harness_loop import Fixture


def test_distribution_without_arrow(tmp_path):
    plugin=ArchetypeRegistry().plugins["spatial_gradient"]
    ir=plugin.example_specs["selective_membrane"]
    ir["species"][0].update(initial_counts=dict(left=28,right=8),final_counts=dict(left=18,right=18))
    ir["phases"][0]["show_arrow"]=False
    scene=dict(scene_id="distribution",title="Transport",duration=2,captions=[])
    code=plugin.compile(ir,scene,tmp_path,SimpleNamespace(relative=str))
    for key in ("start","end"):
        for left in (True,False):
            xs=[r[key][0] for r in code.registry["tracks"] if (r[key][0]<640)==left]
            assert max(xs)-min(xs)>.6*445 and max(Counter(xs).values())<=4
    image=code.image(.5)
    assert image.crop((575,198,706,211)).getcolors()==[(131*13,image.getpixel((570,204)))]
    services=LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    _,report=services.render(code,{"contract":scene},tmp_path,plugin)
    assert report["passed"],report
    ir["label_events"]=[]
    with pytest.raises(ValueError,match="missing required target 'mobile'"):
        plugin.validate(ir)


@pytest.mark.parametrize("index",[0,1])
def test_core_labels(index):
    ir=aperture("curtain_cover")
    missing=ir["label_events"].pop(index)["target_id"]
    with pytest.raises(ValueError,match=f"missing required target '{missing}'"):
        hinge.validate(ir)


def test_auxiliary_onset(tmp_path):
    ir=aperture("curtain_cover")
    ir["auxiliary_structures"]=[dict(id="aux",label="Indicator",side="right",role="context",color="#EE2277")]
    ir["label_events"].append(dict(target_id="aux",text="Indicator",start_frac=.6))
    code=hinge.compile_ir(ir,dict(scene_id="test",duration=2),tmp_path,SimpleNamespace(relative=str))
    assert code.image(.5).getpixel((865,380))!=(238,34,119)
    assert code.image(.7).getpixel((865,380))==(238,34,119)


def test_review_units_preserve_geometry():
    assert review_seconds(dict(events=[dict(start=.2222,stop=.8,end=[30,40])]),9)==dict(
        events=[dict(start_s=2.0,end_s=7.2,end=[30,40])])


def test_byte_identical_candidates_share_only_same_contract(tmp_path):
    fx=Fixture(tmp_path)
    def render(code,state,folder,plugin):
        path=folder/"scene.mp4"
        path.write_bytes(bytes(sorted(code["version"])))
        return path,{"passed":True}
    fx.render=render
    fx.verdicts=["REVISE","PASS"]
    first=fx.candidate(version=[1,2])
    assert fx.tool("a","request_l1_review")["verdict"]=="REVISE"
    assert fx.candidate(version=[2,1])==first
    assert fx.tool("a","request_l1_review")["verdict"]=="REVISE"
    fx.runner.replace_scene(dict(scene_id="a",duration=2))
    assert fx.candidate(version=[2,1])==first
    assert fx.tool("a","request_l1_review")["verdict"]=="PASS"
    assert fx.trace.count(("review","a"))==2


def test_empty_labels_with_storyboard_requirement(tmp_path):
    ir=aperture("curtain_cover")
    ir["label_events"]=[]
    with pytest.raises(ValueError,match="missing required target"):
        hinge.compile_ir(ir,dict(scene_id="test",duration=2,diagram_labels=["Reference"]),
                         tmp_path,SimpleNamespace(relative=str))


def test_migrate_old_review(tmp_path):
    fx=Fixture(tmp_path)
    sha=fx.candidate()
    fx.ingest("a",sha,"REVISE")
    db=fx.runner.ledger.db
    with db:
        db.execute("ALTER TABLE reviews RENAME TO current_reviews")
        db.execute("""CREATE TABLE reviews AS SELECT scene_id,video_sha256,review_stage,
                      verdict,payload_json,ingested_at FROM current_reviews""")
        db.execute("DROP TABLE current_reviews")
    fx.restart()
    record=fx.runner.ledger.db.execute("SELECT * FROM reviews").fetchone()
    assert record["storyboard_scene_sha256"]==fx.runner.ledger.scene("a")["storyboard_scene_sha256"]
    assert record["video_sha256"]==sha and record["verdict"]=="REVISE"


@pytest.mark.parametrize("purpose",["l1_review","sprite_review"])
def test_qwen_request_thinking_budget(tmp_path,monkeypatch,purpose):
    import json
    import openai
    from biovideoagent.models.gateway import PhaseModels
    for key in ("DASHSCOPE_API_KEY","QWEN_BASE_URL","QWEN_MODEL"):
        monkeypatch.setenv(key,"offline")
    models=PhaseModels(tmp_path,10)
    def complete(**request):
        expected={"enable_thinking":False}
        if purpose=="l1_review":
            expected={"enable_thinking":True,"thinking_budget":512}
        assert request["extra_body"]==expected
        system, user = request["messages"]
        assert system["role"] == "system" and system["content"].endswith("Check the image.")
        assert user["role"] == "user" and json.loads(user["content"][0]["text"].split("\n", 1)[1]) == {"label": "example"}
        assert user["content"][1]["type"] == "image_url"
        assert request["response_format"]=={"type":"json_object"}
        body=dict(approved=True,reason="clear",verdict="PASS",morphology_pass=True,
                  mechanism_pass=True,visual_clarity_pass=True,findings=[],actionable_fix="")
        choice=SimpleNamespace(finish_reason="stop",message=SimpleNamespace(content=json.dumps(body)))
        return SimpleNamespace(model="offline",choices=[choice],usage=None,model_dump_json=lambda **kw:"{}")
    completions=SimpleNamespace(create=complete)
    monkeypatch.setattr(openai,"OpenAI",lambda **kw:SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    image=tmp_path/"test.png"
    image.write_bytes(b"mock")
    assert models.vision(purpose, "Check the image.", image, "test",
                         context={"label": "example"}, diagram=purpose == "l1_review")
