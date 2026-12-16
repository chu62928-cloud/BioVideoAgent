"""Locate one visible event in a local source video, preserving evidence for replay."""
import argparse
import json
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw
if __package__:
    from .specimen_tracking import ANCHOR_PROMPT, track
else:
    from specimen_tracking import ANCHOR_PROMPT, track
from biology_expert.state import digest
from biology_expert.models.gateway import PhaseModels
from biology_expert.workflows.artifacts import save


REVIEW_PROMPT = ("Inspect the numbered images in supplied order. Track one identifiable individual using "
              "a fixed landmark. Require a visible initial state, intermediate change and resulting state. "
              "Reject a single endpoint, reversed movement, cuts, or switches between specimens. "
              "Infer nothing from captions, pointers or clocks. Return JSON with ordered_event and "
              "same_individual booleans, before,during,after (1-based image numbers, null if absent), "
              "landmark and reason. Event: " + "{event}")


def samples(start, end, count):
    return sorted({round(start + (end - start) * i / (count - 1), 6) for i in range(count)})


def sheet(video, times, directory):
    frames = []
    for index, seconds in enumerate(times, 1):
        file = directory / f"frame-{index}.jpg"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                        "-ss", str(seconds), "-i", str(video), "-map", "0:v:0", "-frames:v", "1",
                        "-vf", "scale=430:320:force_original_aspect_ratio=decrease",
                        "-threads", "1", "-y", str(file)], timeout=20, check=True)
        frames.append({"frame": index, "seek_seconds": seconds, "sha256": digest(file)})
    canvas = Image.new("RGB", (430 * 3, 346 * math.ceil(len(times) / 3)))
    draw = ImageDraw.Draw(canvas)
    for index, frame in enumerate(frames):
        x, y = index % 3 * 430, index // 3 * 346
        with Image.open(directory / f"frame-{index+1}.jpg") as im:
            canvas.paste(im, (x, y))
        draw.text((x + 6, y + 322), str(index+1), fill="white")
    out = directory / "sheet.jpg"
    canvas.save(out)
    return out, frames


def window(reply, frames):
    indices = [reply.get(k) for k in ("before", "during", "after")]
    if (reply.get("same_individual") is not True or reply.get("ordered_event") is not True
            or any(type(i) is not int for i in indices)
            or not 1 <= indices[0] < indices[1] < indices[2] <= len(frames)
            or not isinstance(reply.get("landmark"), str) or not reply["landmark"].strip()):
        return []
    return [frames[i-1] for i in indices]


def review_frames(reply, frames, paths, event, vision, *, video=None):
    match = window(reply, frames)
    if not match:
        return {"match": [], "identity": {"confirmed": False, "reason": "event_unconfirmed"}}
    if len({digest(p) for p in paths}) < 3:
        return {"match": [], "identity": {"confirmed": False, "reason": "repeated_frames"}}
    anchor_index = reply["before"] - 1
    prompt = ANCHOR_PROMPT + "\nEvent: " + event + "\nLandmark: " + reply["landmark"]
    anchor = vision("specimen_landmark", prompt, paths[anchor_index], None)
    # A model can select an interval entirely after a splice. Anchor both passes
    # to the same annotated frame and verify every boundary in the supplied clip.
    identity = track(paths[anchor_index:], anchor.get("box"))
    for step in identity.get("steps", []):
        step["pair"] = [i + anchor_index for i in step["pair"]]
    if anchor_index:
        earlier = track(paths[:anchor_index+1][::-1], anchor.get("box"))
        if "steps" not in earlier:
            return {"match": [], "identity": earlier}
        for step in earlier["steps"]:
            step["pair"] = [anchor_index + 2 - i for i in step["pair"]]
        identity.setdefault("steps", []).extend(earlier["steps"])
    for step in identity.get("steps", []):
        if step["supported"]:
            continue
        left, right = step["pair"]
        if video is not None:
            folder = paths[0].parent / f"bridge-{left}-{right}"
            folder.mkdir()
            start, end = sorted(frames[i-1]["seek_seconds"] for i in (left, right))
            # Try a denser window only when the first bridge loses the landmark.
            for count in (7, 19):
                times = samples(start, end, count)
                if left > right:
                    times.reverse()
                attempt = folder / str(count)
                attempt.mkdir()
                _, extra = sheet(video, times, attempt)
                bridge = track([attempt / f"frame-{i+1}.jpg" for i in range(len(extra))], step["region"])
                step.setdefault("bridges", []).append({"frames": extra, "identity": bridge})
                if bridge["confirmed"]:
                    break
            if bridge["confirmed"]:
                continue
        identity.update(confirmed=False, failed_pair=sorted([left, right]), reason="landmark_lost")
        break
    else:
        identity["confirmed"] = bool(identity.get("steps"))
    return {"identity": identity, "match": match if identity["confirmed"] else []}


def locate(video, event, source, output, vision):
    output.mkdir(parents=True, exist_ok=False)
    video = video.resolve(strict=True)
    meta = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-protocol_whitelist", "file",
        "-select_streams", "v:0", "-show_entries", "stream=duration,avg_frame_rate", "-of", "json",
        str(video)], timeout=15))["streams"][0]
    num, den = map(int, meta["avg_frame_rate"].split("/"))
    start, end = 0., float(meta["duration"]) - den / num
    result = {"event": event, "source": source, "video_sha256": digest(video), "status": "unconfirmed", "passes": []}
    for stage in ("coarse", "fine"):
        directory = output / stage
        directory.mkdir()
        image, frames = sheet(video, samples(start, end, 9 if stage == "coarse" else 13), directory)
        reply = vision("event_localization", REVIEW_PROMPT.format(event=event), image, None)
        paths = [directory / f"frame-{f['frame']}.jpg" for f in frames]
        review = review_frames(reply, frames, paths, event, vision, video=video)
        match = review["match"]
        result["passes"].append({"stage": stage, "frames": frames, "reply": reply, **review})
        save(output / "result.json", result)
        if not match:
            break
        start, end = match[0]["seek_seconds"], match[-1]["seek_seconds"]
        if stage == "fine":
            result.update(status="located", evidence=match)
            save(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("source")
    parser.add_argument("event")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    models = PhaseModels(args.output.parent / (args.output.name + "-calls"), 2)
    print(locate(args.video, args.event, args.source, args.output, models.vision)["status"])
