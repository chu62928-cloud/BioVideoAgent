"""Compare two motion specifications on the same reviewed opening frame and teaching brief."""
import argparse
from PIL import Image
import subprocess
from pathlib import Path

from biovideoagent.agents.reviewer import sample_sheet
from biovideoagent.state import digest
from biovideoagent.models.gateway import PhaseModels
from biovideoagent.workflows.artifacts import load, save
from biovideoagent.rendering.plugins.wan_visual_engine import WanVisualEngine

def run(topic, audit, output, *, source_opening=False, cases=None):
    case = load(cases or Path(__file__).with_name("cases.json"))[topic]
    caption, opening = case["caption"], case["opening"]
    result = load(audit / "result.json")
    if result["status"] != "located":
        raise ValueError("Expected a located source event")
    frames = [audit / "fine" / f"frame-{r['frame']}.jpg" for r in result["evidence"]]
    if [digest(p) for p in frames] != [r["sha256"] for r in result["evidence"]]:
        raise ValueError("Source frame hash mismatch")
    models = PhaseModels(output, 2, {"qwen_limit": 12, "wan_i2v_limit": 2})
    engine = WanVisualEngine(models.ledger)
    scene = {"scene_id": topic, "visual_scale": "macro_organism", "duration": 5,
             "observable_contract": {"initial_state": opening}}
    spec = {"entity_morphology": opening, "camera_and_lighting": "Soft side lighting, steady view",
            "negative_constraints": ["text", "additional specimens"], "single_motion_action": ""}
    if source_opening:
        key = output / "opening/keyframe.png"
        key.parent.mkdir(exist_ok=True, parents=True)
        with Image.open(frames[0]) as image:
            image.convert("RGB").resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS).save(key)
        assessment = models.vision("opening", "This is the first selected source frame. Is the subject identifiable "
            "and visible at the starting stage of this event? The emerging feature may still be absent at the start. Judge whether the named subject and its starting outline can be tracked. Return JSON {passed:boolean,spatial_topology_pass:boolean,"
            "reason:string}.", key, None, context={"event": result["event"]})
        assessment["keyframe_source"] = "verified_source"
    else:
        key = engine.keyframe(scene, spec, output / "opening")
        assessment = models.vision("opening", "Does the illustration clearly show the prescribed OPENING anatomy and pose? "
            "Ignore backdrop. Return JSON {passed:boolean,spatial_topology_pass:boolean,reason:string}.", key, None, context={"opening": opening})
    approval = assessment | {"keyframe_sha256": digest(key)}
    save(output / "opening/review.json", approval)
    if not all(approval.get(k) is True for k in ("passed", "spatial_topology_pass")):
        return "opening rejected"
    for condition in ("text", "evidence"):
        folder = output / condition
        folder.mkdir(exist_ok=True)
        prompt = ("Write one concise affirmative English sentence, under 205 characters, for an educational animator. "
                  "Describe the observable subject motion, preserving anatomy and identity. Image 1 is the opening illustration. "
                  "Return JSON {action:string}.")
        references = frames if condition == "evidence" else []
        if references:
            prompt += " Images 2–4 show the source event in temporal order. Use the observed intermediate posture and direction."
        action = models.vision("motion_design", prompt, key, None, references=references, context={"event": result["event"]})["action"]
        save(folder / "design.json", {"action": action, "source_frames": [digest(p) for p in references]})
        raw = engine.motion(scene, spec | {"single_motion_action": action}, key, approval, folder)
        # Keep exactly the same teaching text and screen geometry in both conditions.
        (folder / "caption.txt").write_text(caption, encoding="utf-8")
        video = folder / "teaching.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(raw.resolve()),
            "-vf", "pad=iw:ih+64:0:0:color=0x14232c,drawtext=fontfile=/usr/local/share/fonts/noto/NotoSansCJKsc-Regular.otf:"
            "textfile=caption.txt:fontsize=22:fontcolor=white:x=(w-tw)/2:y=h-47",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video.resolve())], cwd=folder, check=True)
        sheet = folder / "samples.jpg"
        sample_sheet(video, scene | {"review_tile_width": 720}, sheet)
        review = models.vision("teaching_review",
            "Blind review. Image 1 contains timestamped generated teaching frames with a lesson caption; images 2-4 "
            "are ordered biological source frames. Read the caption and inspect the pixels separately. Return JSON with "
            "science,continuity,caption_alignment,expressiveness, each {verdict:PASS|FAIL|UNCERTAIN,observation:string}. "
            "Evaluate visible structure and direction, same individual and causal order, caption-supported motion, and "
            "legible natural progressive movement respectively. Camera drift alone earns no motion credit. Identify "
            "a concrete time or frame for each observation. Sampling cannot establish smoothness between frames.",
            sheet, None, references=frames, context={"event": result["event"]})
        save(folder / "review.json", review)
    return "reviewed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", help="Case identifier from the input JSON")
    parser.add_argument("--cases", type=Path, help="JSON mapping case IDs to caption and opening")
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-opening", action="store_true")
    args = parser.parse_args()
    print(run(args.topic, args.audit, args.output, source_opening=args.source_opening, cases=args.cases))
