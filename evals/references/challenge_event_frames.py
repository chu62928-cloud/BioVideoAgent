"""Blind the image reviewer to order and specimen substitutions in a fixed frame pool."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from biovideoagent.models.gateway import PhaseModels
from biovideoagent.workflows.artifacts import save
if __package__:
    from .localize_event import REVIEW_PROMPT, review_frames
else:
    from localize_event import REVIEW_PROMPT, review_frames


def compare(run, output, vision):
    files = sorted((run / "coarse").glob("frame-*.jpg"), key=lambda p: int(p.stem.split("-")[-1]))
    output.mkdir(parents=True, exist_ok=False)
    middle = len(files) // 2
    # Crop the middle seed in the opening frames and the right seed in the closing
    # frames. Both crops have the same dimensions and come from the original trio.
    for variant in ("original", "reversed", "endpoint", "specimen_switch"):
        ordered = list(reversed(files)) if variant == "reversed" else files
        if variant == "endpoint":
            ordered = [files[-1]] * len(files)
        canvas = Image.new("RGB", (1290, 1038))
        draw = ImageDraw.Draw(canvas)
        views = output / variant
        views.mkdir()
        paths = []
        for i, file in enumerate(ordered):
            with Image.open(file) as im:
                if variant == "specimen_switch":
                    x = im.width // 3 if i < middle else 2 * im.width // 3
                    im = im.crop((x, 0, x + im.width // 3, im.height))
                path = views / f"{i+1}.png"
                im.save(path)
                paths.append(path)
                canvas.paste(im, (i % 3 * 430, i // 3 * 346))
            draw.text((i % 3 * 430 + 6, i // 3 * 346 + 322), str(i+1), fill="white")
        path = output / (variant + ".jpg")
        canvas.save(path)
        event = "The same rice seed develops a protrusion that grows beyond its initial outline."
        reply = vision("event_localization", REVIEW_PROMPT, path, None, context={"event": event})
        review = review_frames(reply, list(range(1, len(files)+1)), paths, event, vision)
        save(output / (variant + ".json"), {"variant": variant, "expected": variant == "original",
             "accepted": bool(review["match"]), "reply": reply, **review})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.run, args.output, PhaseModels(args.output.parent / "challenge_calls", 2).vision)
