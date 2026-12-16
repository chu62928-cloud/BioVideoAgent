"""A single natural movement generated from a reviewed or inherited opening frame."""
from dataclasses import dataclass
import re
from pathlib import Path

import cv2
import numpy as np

from ..legacy.code2video_adapter import probe
from ..ir_fields import ValidationCollector
from ..rendering.overlay_composer import ffmpeg
from ..state import digest
from ..workflows.artifacts import load, save
from ..planning.visual_spec import NATURAL_CONTEXT, LOCKED_CAMERA
from .wan_visual_engine import review_keyframe

NAME = "natural_motion"
EXPECTATIONS = ("cover_and_uncover","cover","uncover","constrict","dilate","bend","general_motion")
PROMPT = """One continuous, locked-view natural observation, no overlays in source frames.
Return archetype, subject, view_mode:natural, keyframe_prompt, motion_prompt, opening_state, ending_state,
continuity_from_previous:boolean, motion_expectation:cover_and_uncover|cover|uncover|constrict|dilate|bend|general_motion.
Describe one dominant movement in one short sentence. Set continuity_from_previous true to continue an approved natural shot.""" + " " + NATURAL_CONTEXT + " " + LOCKED_CAMERA
EXAMPLE = dict(archetype=NAME,subject="Flexible stem",view_mode="natural",keyframe_prompt="An upright stem.",
               motion_prompt="The stem slowly bends to one side.",opening_state="Upright",ending_state="Bent",
               continuity_from_previous=False,motion_expectation="bend")


ALLOWED_FIELDS = frozenset(EXAMPLE)


def validate(ir):
    c=ValidationCollector()
    ir=ir if isinstance(ir,dict) else {}
    c.check_fields(ir,NAME," ".join(EXAMPLE))
    for k in ("subject","keyframe_prompt","motion_prompt","opening_state","ending_state"):
        v=ir.get(k)
        c.add(isinstance(v,str) and 0<len(v.strip())<=600,f"{k}: expected 1-600 characters")
    c.check_choice(ir,NAME,"archetype",(NAME,))
    c.check_choice(ir,NAME,"view_mode",("natural",))
    c.check_choice(ir,NAME,"motion_expectation",EXPECTATIONS)
    c.add(type(ir.get("continuity_from_previous")) is bool,"continuity_from_previous: expected boolean")
    for k in ("keyframe_prompt","motion_prompt"):
        for clause in re.split(r"[.;]",str(ir.get(k,"")).lower()):
            affirmative=re.sub(r"\b(?:no|without|avoid|exclude)\s+[^.;]*","",clause)
            c.add(not re.search(r"\b(text|labels?|arrows?|split[- ]screen|captions?|lettering)\b",affirmative),
                  f"{k}: use a single unlabeled view")
    action=ir.get("motion_prompt")
    if isinstance(action,str):
        c.add(not re.search(r"\b(?:meanwhile|independently|in a separate action|cut to|switch to another)\b",action,re.I),
              "motion_prompt: specify one dominant continuous action")
    c.raise_if_any(NAME)
    return ir


@dataclass
class NaturalMotionScene:
    ir: dict


def compile_ir(ir,scene,folder,ctx):
    save(folder/"diagram_ir.json",validate(ir))
    return NaturalMotionScene(ir)


def render(code,state,folder,lesson):
    scene=state["contract"] | {"archetype":NAME}
    ir=code.ir
    spec=dict(entity_morphology=ir["keyframe_prompt"],single_motion_action=ir["motion_prompt"]+" End in this state: "+ir["ending_state"],
              camera_and_lighting="Fixed viewpoint and even natural light",negative_constraints=["embedded lettering"])
    if not scene.get("observable_contract",{}).get("initial_state"):
        scene=scene | {"observable_contract":scene.get("observable_contract",{}) | {"initial_state":ir["opening_state"]}}
    inherited=ir["continuity_from_previous"]
    if scene.get("continuity_from_scene_id") and not inherited:
        raise ValueError("The storyboard requires the adjacent approved final frame; enable continuity_from_previous.")
    previous=state.get("previous_scene_closing_state") or {}
    if inherited:
        if scene.get("continuity_from_scene_id") not in (None,previous.get("scene_id")):
            raise ValueError("The continuity source must be the approved adjacent shot")
        previous_path=Path(previous.get("approved_video",""))
        if not previous_path.is_file() or digest(previous_path)!=previous.get("video_sha256"):
            raise ValueError("Continuity requires an intact approved preceding shot")
        source=previous_path.parent/"natural_raw.mp4"
        metadata=load(previous_path.parent/"object_registry.json",{})
        if not source.is_file() or digest(source)!=metadata.get("raw_sha256"):
            raise ValueError("No intact natural source for preceding shot; use a new viewpoint")
        key=folder/"continuity_keyframe.png"
        ffmpeg("-y","-sseof","-0.2","-i",source,"-an","-threads","1","-update","1",key)
    else:
        key=lesson.wan.keyframe(scene,spec,folder/"opening")
    approval=review_keyframe(lesson.models,scene,spec,key)
    approval["keyframe_source"]="continuity_end_frame" if inherited else "wan_t2i"
    save(folder/"keyframe_review.json",approval)
    if not approval["passed"]:
        raise ValueError("Opening frame rejected: "+str(approval.get("actionable_fix")))
    raw=lesson.wan.motion(scene,spec,key,approval,folder)
    duration=scene["duration"]
    raw_duration=probe(raw)["duration"]
    normalized=folder/"natural_raw.mp4"
    ffmpeg("-y","-i",raw,"-an","-vf",f"setpts={duration/raw_duration}*PTS,scale=1280:720,fps=30,tpad=stop_mode=clone:stop_duration=0.2",
           "-t",str(duration),"-pix_fmt","yuv420p",normalized)
    save(folder/"object_registry.json",dict(archetype=NAME,duration=duration,raw_sha256=digest(normalized),
         keyframe_sha256=digest(key),opening_state=ir["opening_state"],ending_state=ir["ending_state"],
         motion_expectation=ir["motion_expectation"],continuity_from_previous=inherited))
    return normalized


def global_scale(before,after):
    """Estimate camera scale from features distributed across the field of view."""
    sift=cv2.SIFT_create(nfeatures=600)
    a,da=sift.detectAndCompute(before,None)
    b,db=sift.detectAndCompute(after,None)
    if da is None or db is None or min(len(da),len(db))<8:
        return None
    pairs=cv2.BFMatcher().knnMatch(da,db,k=2)
    matches=[m for m,n in pairs if m.distance<.72*n.distance]
    if len(matches)<8:
        return None
    src=np.float32([a[m.queryIdx].pt for m in matches])
    dst=np.float32([b[m.trainIdx].pt for m in matches])
    matrix,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3)
    if matrix is None:
        return None
    support=src[inliers.ravel().astype(bool)]
    h,w=before.shape
    if len(support)<8 or len(support)<len(src)*.5 or np.any(np.ptp(support,axis=0)<[w*.45,h*.4]):
        return None
    return float(np.hypot(matrix[0,0],matrix[1,0]))


def audit(video,registry):
    cap=cv2.VideoCapture(str(video))
    frames=[]
    camera_samples=[]
    try:
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for idx in np.linspace(0,max(0,n-1),13).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx))
            ok,image=cap.read()
            if not ok:
                return {"passed":False,"reason":"undecodable sample"}
            if len(frames) in (0,6,12):
                # The composed natural image occupies the stage between the title and captions.
                h,w=image.shape[:2]
                roi=image[int(h*.20):int(h*.83),int(w*.15):int(w*.85)]
                camera_samples.append(cv2.resize(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),(480,240)))
            # Only measure the central subject. Exclude title, state and caption tracks.
            frames.append(cv2.resize(image[190:530,320:960],(160,85)).astype(float)/255)
    finally:
        cap.release()
    changes=np.abs(np.diff(frames,axis=0)).mean(axis=(1,2,3))
    endpoint=float(np.abs(frames[-1]-frames[0]).mean())
    returns=registry["motion_expectation"]=="cover_and_uncover"
    estimates=[global_scale(camera_samples[i],camera_samples[j]) for i,j in ((0,1),(1,2),(0,2))]
    stable=all(scale is None or .78<=scale<=1.22 for scale in estimates)
    movement=bool(np.sum(changes>.001)>=2 and (returns or endpoint>.001))
    return dict(passed=stable and movement,
                events=[dict(id="observable_subject_movement",passed=movement),
                        dict(id="fixed_camera_scale",passed=stable)],
                global_scale_ratios=estimates,camera_scale_pass=stable,
                camera_diagnostic="Global scale drift exceeds 22%; lock camera distance and background." if not stable else None,
                endpoint_difference=endpoint,adjacent_changes=changes.tolist())
