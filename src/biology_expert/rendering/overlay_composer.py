"""Pixel-measured safety zones and timed deterministic overlay composition."""
import os
import re
import subprocess
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT, FPS = 1280, 720, 30
TITLE_HEIGHT, STAGE_HEIGHT = 96, 528
BG = (8, 13, 21)
ZONES = {"stage": (0, TITLE_HEIGHT, WIDTH, TITLE_HEIGHT + STAGE_HEIGHT), "title": (32, 8, 1248, 88), "compact_title": (32, 5, 1248, 53),
         "condition": (36, 56, 1244, 91), "subtitle": (36, 630, 1244, 714)}


def ffmpeg(*args, timeout=160):
    command = ["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", *map(str, args)]
    result = subprocess.run(command, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1300:])
    return result.stdout


def encode_args():
    return ["-an", "-r", str(FPS), "-c:v", "libx264", "-threads", "2",
            "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def font(size, bold=False, text=""):
    override = os.environ.get("BIOVIDEO_FONT")
    chinese = any("\u3400" <= character <= "\u9fff" for character in text)
    if chinese:
        names = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "C:/Windows/Fonts/msyh.ttc", "NotoSansCJK-Regular.ttc"]
    elif bold:
        names = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"]
    else:
        names = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"]
    for family in ([override] if override else []) + names:
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    raise RuntimeError("No font found for scene text. Set BIOVIDEO_FONT.")


def condition_label_fits(text):
    """Test the condition track with the same typography as the final overlay."""
    report = measure_layout({"title": "", "duration": 1, "captions": [], "states": [
        {"state_id": "check", "start": 0, "end": 1, "condition_label": text}]})
    return not any(cue["zone"] == "condition" for cue in report["unplaced"])


def _condition_text(text, cue=""):
    parts = [" ".join(part.split()) for part in text.split("·") if part.strip()]
    prefix = [" ".join(part.split()) for part in cue.split("·") if part.strip()]
    if prefix and not re.match(re.escape(" · ".join(prefix).casefold()) + r"(?!\w)",
                               " · ".join(parts).casefold()):
        parts = prefix + parts
    result = []
    for part in parts:
        if not result or result[-1].casefold() != part.casefold():
            result.append(part)
    return " · ".join(result)


def measure_layout(scene):
    states = scene.get("states", [])
    cues = [{"zone": "compact_title" if states else "title", "start": 0,
             "end": scene["duration"], "text": scene["title"]}]
    cues.extend({"zone": "condition", "start": state["start"], "end": state["end"],
                 "state_id": state["state_id"], "text": _condition_text(state["condition_label"])}
                for state in states)
    transition = scene.get("observable_contract", {}).get("transition")
    if transition:
        if states:
            first_shot = scene.get("scene_index", 0 if scene.get("scene_id") == "scene_01" else None) == 0
            cue_index = 2 if first_shot and len(states) >= 2 else 1
            condition = cues[cue_index]
            text = _condition_text(condition["text"], transition["cue"])
            if text != condition["text"]:
                end = min(condition["start"] + 2, condition["end"], scene["duration"])
                cues[cue_index] = condition | {"text": text, "end": end}
                if end < condition["end"]:
                    cues.insert(cue_index + 1, condition | {"start": end})
        else:
            cues[0]["zone"] = "compact_title"
            cues.append({"zone": "condition", "text": _condition_text(transition["cue"]), "start": 0,
                         "end": min(2, scene["duration"])})
    cues.extend(cue | {"zone": "subtitle"} for cue in scene["captions"])
    canvas = Image.new("L", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)
    placed, unplaced = [], []
    for cue in cues:
        x0, y0, x1, y1 = ZONES[cue["zone"]]
        text = " ".join(cue["text"].split())
        choice = None
        limit = {"title": 40, "compact_title": 38, "condition": 27, "subtitle": 31}[cue["zone"]]
        for size in ([limit] if cue["zone"] == "subtitle" else range(limit, 17, -2)):
            fnt = font(size, cue["zone"] in {"title", "compact_title"}, text)
            if cue["zone"] == "subtitle" and fnt.getlength(text) > x1 - x0 - 2:
                words = text.split()
                splits = [(" ".join(words[:i]), " ".join(words[i:])) for i in range(1, len(words))]
                if splits:
                    lines = min(splits, key=lambda pair: max(map(fnt.getlength, pair)))
                    text = "\n".join(lines)
            box = draw.multiline_textbbox((0, 0), text, font=fnt, align="center", stroke_width=1)
            width, height = box[2] - box[0], box[3] - box[1]
            if width > x1 - x0 or height > y1 - y0:
                continue
            for cy in ((y0 + y1)//2, y0 + height//2, y1 - (height+1)//2):
                x, y = (x0 + x1 - width)//2, cy - height//2
                candidate = cue | {"text": text, "font_size": size, "box": [x, y, x + width, y + height],
                                   "origin": [x - box[0], y - box[1]]}
                if not any(collides(candidate, other) for other in placed):
                    choice = candidate
                    break
            if choice:
                break
        if choice:
            placed.append(choice)
        else:
            unplaced.append(cue)
    return layout_report(placed) | {"elements": placed, "unplaced": unplaced}


def collides(a, b):
    if max(a["start"], b["start"]) >= min(a["end"], b["end"]):
        return False
    x, y, r, d = a["box"]
    x2, y2, r2, d2 = b["box"]
    return min(r, r2) > max(x, x2) and min(d, d2) > max(y, y2)


def layout_report(elements):
    outside = 0
    stale = sum(a["zone"] == b["zone"] == "condition" and
                max(a["start"], b["start"]) < min(a["end"], b["end"])
                for a, b in combinations(elements, 2))
    for item in elements:
        x, y, r, d = item["box"]
        x0, y0, x1, y1 = ZONES[item["zone"]]
        outside += not (x0 <= x < r <= x1 and y0 <= y < d <= y1)
    return {"overlap_count": max(stale, sum(collides(a, b) for a, b in combinations(elements, 2))),
            "out_of_bounds_count": outside}


def content_crop(raw):
    # Union the bounds over every decoded frame, including brief edge excursions.
    scan = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-filter_threads", "1", "-threads", "1",
                           "-i", str(raw), "-an",
                           "-vf", "format=gray,bbox=min_val=2", "-f", "null", "-"],
                          capture_output=True, check=True, timeout=160)
    log = scan.stderr.decode(errors="replace")
    sizes = re.search(r"Video: [^\n]*?\b(\d{2,5})x(\d{2,5})\b", log)
    boxes = [tuple(map(int, row)) for row in re.findall(
        r"x1:(\d+) x2:(\d+) y1:(\d+) y2:(\d+)", log)]
    if not sizes or not boxes:
        return None
    w, h = map(int, sizes.groups())
    pad = max(8, round(min(w, h) * .025))
    left = max(0, min(row[0] for row in boxes)-pad)//2*2
    top = max(0, min(row[2] for row in boxes)-pad)//2*2
    right = min(w, (max(row[1] for row in boxes)+pad+2)//2*2)
    bottom = min(h, (max(row[3] for row in boxes)+pad+2)//2*2)
    return [left, top, right-left, bottom-top]


def symbol_legend(populations):
    return sorted(({key: row[key] for key in ("id", "label", "color", "shape")}
                   for row in populations), key=lambda row: row["id"])


def legend_strip(entries):
    image = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(image)
    for size in (23, 21, 19):
        fonts = [font(size, text=row["label"]) for row in entries]
        widths = [32 + round(draw.textlength(row["label"], font=f)) for row, f in zip(entries, fonts)]
        total = sum(widths) + 32*(len(widths)-1)
        if total <= WIDTH-64:
            break
    else:
        raise ValueError("Symbol legend does not fit the reserved strip")
    x, y = (WIDTH-total)//2, TITLE_HEIGHT+STAGE_HEIGHT-17
    for row, f, width in zip(entries, fonts, widths):
        color, shape = row["color"], row["shape"]
        box = (x, y-8, x+16, y+8)
        if shape == "circle":
            draw.ellipse(box, fill=color, outline="white")
        elif shape == "hexagon":
            draw.regular_polygon((x+8, y, 10), n_sides=6, fill=color, outline="white")
        elif shape == "square":
            draw.rectangle(box, fill=color, outline="white")
        else:
            vertices = ([(x+8,y-9),(x+17,y+8),(x-1,y+8)] if shape == "triangle"
                        else [(x+8,y-10),(x+18,y),(x+8,y+10),(x-2,y)])
            draw.polygon(vertices, fill=color, outline="white")
        draw.text((x+25,y), row["label"], font=f, anchor="lm", fill="#f5f7fa")
        x += width+32
    return image


class OverlayComposer:
    def compose(self, scene, raw, raw_duration, folder):
        report = measure_layout(scene)
        if report["unplaced"] or report["overlap_count"] or report["out_of_bounds_count"]:
            return None, report
        target = folder / "scene.mp4"
        entries = scene.get("symbol_legend", [])
        stage_height = STAGE_HEIGHT - (36 if entries else 0)
        if scene.get("flow_layout"):
            # The compiler owns the horizontal margins. Crop only unused vertical space.
            crop = [0, TITLE_HEIGHT, WIDTH, STAGE_HEIGHT]
        else:
            crop = content_crop(raw) if scene.get("measured_diagram") else None
        crop_filter = f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}," if crop else ""
        report.update(content_crop=crop, symbol_legend=entries, stage_height=stage_height)
        logo_free_stage = (
            f"setpts={scene['duration']/raw_duration:.8f}*PTS,fps={FPS},"
            f"{crop_filter}scale={WIDTH}:{stage_height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            f"setsar=1,pad={WIDTH}:{HEIGHT}:(ow-iw)/2:{TITLE_HEIGHT}+({stage_height}-ih)/2:color=0x080d15,"
            f"tpad=stop_mode=clone:stop_duration=0.2"
        )
        cmd = ["-y", "-filter_complex_threads", "1", "-threads", "1", "-i", raw]
        filters = ["[0:v]" + logo_free_stage + "[stage0]"]
        for index, item in enumerate(report["elements"], 1):
            image = Image.new("RGBA", (WIDTH, HEIGHT))
            bold = item["zone"] in {"title", "compact_title"}
            ImageDraw.Draw(image).text(tuple(item["origin"]), item["text"],
                align="center", fill="#f5f7fa" if bold else "#ced9e7", stroke_width=1, stroke_fill="#080d15",
                font=font(item["font_size"], bold, item["text"]))
            path = folder / f"overlay_{index:02}.png"
            image.save(path)
            cmd.extend(("-threads", "1", "-i", path))
            filters.append(f"[stage{index-1}][{index}:v]overlay="
                           f"enable='gte(t,{item['start']})*lt(t,{item['end']})'[stage{index}]")
        last = len(report["elements"])
        if entries:
            path = folder / "symbol_legend.png"
            try:
                legend_strip(entries).save(path)
            except ValueError as error:
                report["unplaced"].append({"zone": "legend", "reason": str(error)})
                return None, report
            cmd.extend(("-threads", "1", "-i", path))
            filters.append(f"[stage{last}][{last+1}:v]overlay[stage{last+1}]")
            last += 1
        ffmpeg(*cmd, "-filter_complex", ";".join(filters), "-map",
               f"[stage{last}]", "-t", scene["duration"], *encode_args(), target)
        return target, report


def animated_keyframe(keyframe, target, seconds):
    frames = seconds * FPS
    ffmpeg("-y", "-i", keyframe, "-vf",
           f"scale=3200:-2,zoompan=z='1+0.11*on/{frames}':x='iw/2-iw/zoom/2':"
           f"y='ih/2-ih/zoom/2':d={frames}:s=1280x720:fps={FPS},"
           f"drawgrid=w=iw:h=ih:t=4:c=0xa5c4e8@0.25:enable='between(t,{seconds*.25},{seconds*.65})'",
           "-frames:v", frames, *encode_args(), target)
    return target

