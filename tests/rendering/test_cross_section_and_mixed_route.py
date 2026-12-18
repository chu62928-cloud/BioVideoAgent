import cv2
import numpy as np
import pytest

from biovideoagent.rendering.plugins.natural_motion import audit
from biovideoagent.planning.visual_spec import visual_prompt_parts


@pytest.mark.parametrize("zoom",[False,True])
def test_decoded_camera_scale(tmp_path,zoom):
    rng=np.random.default_rng(34)
    texture=rng.integers(25,195,(180,320,3),dtype=np.uint8)
    background=cv2.resize(texture,(1280,720))
    path=tmp_path/"moving.mp4"
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),30,(1280,720))
    for frame in range(31):
        t=frame/30
        matrix=cv2.getRotationMatrix2D((640,360),0,1+.35*t if zoom else 1)
        image=cv2.warpAffine(background,matrix,(1280,720))
        cv2.circle(image,(540+round(160*t),350),30,(0,150,0),-1)
        writer.write(image)
    writer.release()
    measured=audit(path,dict(motion_expectation="bend"))
    assert measured["camera_scale_pass"]==measured["passed"]==(not zoom),measured
    assert all(v is not None for v in measured["global_scale_ratios"])


def test_natural_prompt_keeps_environment_and_locked_camera():
    spec=dict(entity_morphology="A flexible stalk attached to its base",
              single_motion_action="The upper stalk bends",camera_and_lighting="Daylight")
    prompt=" ".join(visual_prompt_parts(spec,True,dict(archetype="natural_motion")))
    assert "Static locked camera" in prompt and "environmental context" in prompt
    assert "dark margins" not in prompt and "60%" not in prompt


def test_keyframe_format_retry_uses_same_image(tmp_path,monkeypatch):
    import json
    from biovideoagent.models.gateway import PhaseModels
    for key in ("DASHSCOPE_API_KEY","QWEN_BASE_URL","QWEN_MODEL"):
        monkeypatch.setenv(key,"offline")
    models=PhaseModels(tmp_path,10)
    flags=dict(morphology_pass=True,initial_state_pass=True,no_embedded_text_pass=True,spatial_topology_pass=True)
    attempts=[]
    def call(provider,purpose,scene,metadata,send):
        attempts.append(metadata["format_retry"])
        return json.dumps(flags) if attempts[-1] else "[]"
    monkeypatch.setattr(models.ledger,"call",call)
    image=tmp_path/"key.png"
    image.write_bytes(b"test")
    assert models.vision("keyframe_review","Review initial pose",image,"a",context={})==flags
    assert attempts==[False,True]


@pytest.mark.parametrize("order,durations,primary,mixed,valid",[
    ("ND",(5,10),None,True,True),
    ("NDDDD",(5,8,9,9,9),None,True,True),
    ("DN",(8,7),None,True,False),
    ("ND",(7,8),None,True,False),
    ("DD",(7,8),"hinge_valve_aperture",False,True),
    ("ND",(5,10),"hinge_valve_aperture",False,False),
])
def test_teaching_route_contract(order,durations,primary,mixed,valid):
    from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
    from biovideoagent.planning.constraints import PlanStructureError
    from biovideoagent.planning.audit import validate_teaching_route
    shots=[dict(scene_id=str(i),duration=duration,modality_route=GENERATIVE if m=="N" else DIAGRAM,
                archetype="natural_motion" if m=="N" else "spatial_gradient")
           for i,(m,duration) in enumerate(zip(order,durations))]
    if valid:
        validate_teaching_route(shots,primary,mixed)
    else:
        with pytest.raises(PlanStructureError):
            validate_teaching_route(shots,primary,mixed)
