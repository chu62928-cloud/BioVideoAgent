"""Generate and register a text-free reference image and its moving region."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from ..state import digest
from ..workflows.artifacts import load,save
from ..renderers.wan_visual_engine import IMAGE_MODEL, sanitize_wan_hex_codes


def fetch(lesson,state,ref,mode,reason):
    spec=state["draft"]["spec"]
    moving=spec["moving_structure"]["label"]
    identity=digest([ref["label"].casefold(),moving.casefold(),spec["mechanism_mode"]])
    root=lesson.root/"baseplates"/identity
    current=load(root/"approved.json",{}) or {}
    if mode=="fetch" and Path(current.get("path","")).is_file() and digest(Path(current["path"]))==current["sha256"]:
        return current
    folder=root/digest([current.get("sha256"),state["scene_id"],reason])
    folder.mkdir(parents=True,exist_ok=True)
    prompt=(f"Anatomically recognizable flat textbook illustration of {ref['label']} within its surrounding organ. "
            f"Show the unobstructed, fully open baseline of the area acted on by {moving}. Face-on, centered, "
            "landscape, generous dark #080D15 margins, no writing, leaders, symbols, arrows or borders. "+reason)
    prompt=sanitize_wan_hex_codes(prompt)
    path=folder/"baseplate.png"
    if not path.is_file():
        payload={"model":IMAGE_MODEL,"input":{"messages":[{"role":"user","content":[{"text":prompt}]}]},
                 "parameters":{"size":"1600*900","n":1,"watermark":False,"prompt_extend":False}}
        link,_=lesson.wan._request("wan_t2i",state["scene_id"],folder,payload,prompt,digest(payload))
        download=folder/"download"
        lesson.wan._download(link,download)
        with Image.open(download) as im:
            im.convert("RGB").save(path)
    review=lesson.models.vision("baseplate_review",
        f"Is this clearly recognizable as {ref['label']} in anatomical context, open, text-free, uncluttered? "
        f"Bound only the visible core aperture acted on by {moving}, excluding the outer organ. "
        "Return JSON {approved:bool,anchor_box:[left,top,right,bottom] normalized to [0,1],reason:string}.",path,state["scene_id"])
    save(folder/"review.json",review)
    box=review.get("anchor_box")
    if (review.get("approved") is not True or not isinstance(box,list) or len(box)!=4 or
        not all(type(v) in (int,float) and 0<=v<=1 for v in box) or box[2]-box[0]<.08 or box[3]-box[1]<.08):
        raise ValueError("Baseplate rejected or invalid aperture box: "+str(review.get("reason")))
    asset=dict(kind="baseplate",path=str(path),anchor_box=box,entity_name=ref["label"],sha256=digest(path))
    save(root/"approved.json",asset)
    return asset


def place(asset):
    path=Path(asset["path"])
    if asset.get("sha256") and digest(path)!=asset["sha256"]:
        raise ValueError("Bound baseplate bytes changed")
    with Image.open(path) as source:
        image=source.convert("RGB")
    image.thumbnail((440,320),Image.Resampling.LANCZOS)
    w,h=image.size
    x,y=640-w//2,355-h//2
    yy,xx=np.indices((h,w))
    fade=np.minimum.reduce([xx,yy,w-1-xx,h-1-yy]).clip(0,12)/12
    image=Image.composite(image,Image.new("RGB",(w,h),"#080D15"),Image.fromarray((255*fade).astype("uint8")))
    a,b,c,d=asset["anchor_box"]
    box=[x+round(a*w),y+round(b*h),x+round(c*w),y+round(d*h)]
    if box[2]-box[0]<24 or box[3]-box[1]<16:
        raise ValueError("Baseplate anchor too small for measured motion")
    return image,(x,y),box
