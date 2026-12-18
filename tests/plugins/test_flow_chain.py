import cv2
import numpy as np
import pytest

from biovideoagent.rendering.plugins.flow_chain import LayoutConflict, SmartLabel, validate_flow
from biovideoagent.review.flow_audit import audit_flow


def test_topology_rejects_coordinates():
    graph = dict(archetype="flow_chain",nodes=[dict(id=n,entity_name=n,role_label="",visual_kind="symbol") for n in ("a","b")],
                 edges=[{"from":"a","to":"b","edge_type":"signal","start_frac":0,"end_frac":1}],node_events=[])
    assert validate_flow(graph) == graph
    graph["nodes"][0]["x"] = 40
    with pytest.raises(ValueError):
        validate_flow(graph)


def test_label_conflict_keeps_time_and_ids():
    occupied = []
    slot = [(0,0,125,90)]
    SmartLabel.fit("first role","a",slot,(0,.5),occupied)
    SmartLabel.fit("next role","b",slot,(.5,1),occupied)
    with pytest.raises(LayoutConflict) as info:
        SmartLabel.fit("next role","c",slot,(.7,.9),occupied)
    assert info.value.details["object_ids"] == ["b","c"]
    assert info.value.details["overflow_px"] > 0


@pytest.mark.parametrize("mode,passed",[("inherited",True),("forward",True),("backwards",False),("off_path",False),("background_flash",False)])
def test_decoded_flow_events(tmp_path,mode,passed):
    path = tmp_path/"sample.mp4"
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),30,(1280,720))
    assert writer.isOpened()
    for i in range(30):
        frame=np.zeros((720,1280,3),np.uint8)
        if mode=="background_flash":
            frame[:]=255 if i%2 else 0
        cv2.arrowedLine(frame,(400,300),(650,300),(77,211,255),4)
        if mode!="background_flash":
            position=1-i/30 if mode=="backwards" else ((i/30-.2)/.8 if mode=="inherited" else i/30)
            cv2.circle(frame,(400+round(position*250),340 if mode=="off_path" else 300),8,(239,88,239),-1)
        writer.write(frame)
    writer.release()
    event=dict(kind="energy",id="edge",start=0,stop=1,begin=[400,300],end=[650,300])
    if mode=="inherited":
        event.update(start=.2,initial_state="visible")
    assert audit_flow(path,dict(duration=1,events=[event]))["passed"] is passed


def test_fragmented_silhouettes_are_rejected_before_review():
    from PIL import Image
    from biovideoagent.rendering.rigid_sprite import clean_alpha
    alpha = np.zeros((90,140),np.uint8)
    alpha[10:40,10:40] = 255
    alpha[1,1] = 255
    clean, metrics = clean_alpha(Image.fromarray(alpha))
    assert np.asarray(clean)[1,1] == 0 and metrics["frag_count"] == 0
    for x in range(10,120,20):
        alpha[65:71,x:x+6] = 255
    with pytest.raises(ValueError,match="Fragmented"):
        clean_alpha(Image.fromarray(alpha))


def test_derive_scene_claims_and_entity_end():
    from biovideoagent.planning.validation import _normalize_plan
    states = {"subject":{"opening":"absent","end":"present","events":[
        {"at_frac":.3,"to_state":"appearing","claim_id":"c2"}]}}
    shot = {"beats":[{"claim_id":"c1"}],"observable_contract":{"entity_states":states}}
    normalized,_ = _normalize_plan({"scenes":[shot]})
    result = normalized["scenes"][0]["observable_contract"]
    assert result["claim_ids"] == ["c1","c2"]
    assert result["entity_states"]["subject"]["end"] == "appearing"


def test_inherited_pulse_render(tmp_path,monkeypatch):
    import json
    from manim import tempconfig
    from biovideoagent.rendering.flow_scene import Lesson
    monkeypatch.chdir(tmp_path)
    event=dict(id="inherited",kind="energy",start=.15,stop=.9,initial_state="visible",
               begin=[400,300],end=[800,300])
    registry=dict(duration=2,objects=[],events=[event])
    (tmp_path/"object_registry.json").write_text(json.dumps(registry))
    with tempconfig(dict(media_dir=str(tmp_path),pixel_height=720,pixel_width=1280,frame_rate=24,
                         disable_caching=True,write_to_movie=True)):
        scene=Lesson()
        scene.render()
        movie=scene.renderer.file_writer.movie_file_path
    assert audit_flow(movie,registry)["passed"]
    cap=cv2.VideoCapture(str(movie))
    positions=[]
    for t in (.35,.65):
        cap.set(cv2.CAP_PROP_POS_MSEC,t*2000)
        ok,frame=cap.read()
        assert ok
        xs=np.where(np.min(frame[290:311,400:801],axis=2)>220)[1]
        assert len(xs)>4
        positions.append(np.median(xs))
    cap.release()
    assert positions[1]-positions[0]>80


def test_context_node_in_rendered_graph(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from manim import tempconfig
    from biovideoagent.rendering.plugins.flow_chain import compile_flow
    from biovideoagent.rendering.flow_scene import Lesson
    from PIL import Image
    monkeypatch.chdir(tmp_path)
    asset=tmp_path/"fixture.png"
    Image.new("RGBA",(40,40),"green").save(asset)
    monkeypatch.setattr("biovideoagent.rendering.rigid_sprite.fetch_or_generate_sprite",lambda *a,**kw:asset)
    spec=dict(archetype="flow_chain",nodes=[dict(id=k,entity_name=k,role_label="",visual_kind="organism")
              for k in ("grass","rabbit","fox")],edges=[{"from":"grass","to":"rabbit","edge_type":"energy",
              "start_frac":0,"end_frac":1}],node_events=[])
    code=compile_flow(spec,dict(scene_id="test",duration=2),tmp_path,SimpleNamespace(root=tmp_path,relative=str))
    registry=json.loads((tmp_path/"object_registry.json").read_text())
    assert {o["id"] for o in registry["objects"] if o["role"]=="subject"}=={"grass","rabbit","fox"}
    with tempconfig(dict(media_dir=str(tmp_path),pixel_height=720,pixel_width=1280,frame_rate=24,
                         disable_caching=True,write_to_movie=True)):
        scene=Lesson()
        scene.render()
        assert audit_flow(scene.renderer.file_writer.movie_file_path,registry)["passed"]
