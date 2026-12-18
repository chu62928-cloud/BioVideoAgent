"""Sample the constant-rate composition using only temporal and layout metadata."""
import math

from PIL import Image, ImageDraw

from ..rendering.overlay_composer import HEIGHT, ZONES

TILE_WIDTH = 640
TILE_HEIGHT = TILE_WIDTH * 9 // 16
LABEL_HEIGHT = 32  # scene_critic.contact_sheet timestamp gutter


def _scene_times(scene, length):
    contract = scene.get("observable_contract", {})
    entities = contract.get("entity_states", {})
    if isinstance(entities, dict):
        entities = entities.values()
    timed = [*scene.get("states", []), *scene.get("captions", []),
             *scene.get("events", []), *contract.get("relations", [])]
    for entity in entities:
        if entity.get("visible", True):
            timed.extend(entity.get("events", []))
    ranges, points = set(), set()
    for row in timed:
        if "at_frac" in row:
            points.add(length * float(row["at_frac"]))
        elif "start_frac" in row:
            ranges.add((length * float(row["start_frac"]), length * float(row["end_frac"])))
        elif "start_s" in row and "end_s" not in row:
            points.add(float(row["start_s"]))
        elif "start_s" in row or "end_s" in row:
            ranges.add((float(row["start_s"]), float(row["end_s"])))
        elif "start" in row or "end" in row:
            ranges.add((float(row["start"]), float(row["end"])))
        elif "state_id" not in row:
            raise ValueError("Missing event timing")
    if any(not 0 <= a < b <= length for a, b in ranges) or any(not 0 <= t <= length for t in points):
        raise ValueError("Invalid blind review time window")
    return sorted(ranges or {(0., length)}), sorted(points)


def sampling_plan(scenes, duration, fps):
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid movie timing")
    last = max(0, round(duration * fps) - 1)

    def index(t):
        return max(0, min(last, math.ceil(t * fps - 1e-7)))

    start = min(.04, duration / 16)
    end = max(start, duration - max(1 / fps, .04))
    global_frames = [index(start + (end - start) * i / 7) for i in range(8)]
    frames = set(global_frames)
    windows, cuts, legends, onsets = [], [], [], []
    offset = 0.
    for order, scene in enumerate(scenes):
        length = float(scene["duration"])
        if not math.isfinite(length) or length <= 0:
            raise ValueError("Invalid scene duration")
        if order:
            cut = index(offset)
            cuts.append([cut - 1, cut])
            frames.update(cuts[-1])
        if scene.get("symbol_legend"):
            legends.append((offset, offset + length))
        ranges, points = _scene_times(scene, length)
        for t in points:
            at = index(offset + t)
            samples = dict(before=max(0, at - 1), at=at, after=min(last, at + 1))
            onsets.append({"time": offset + t, "frames": samples})
            frames.update(samples.values())
        for a, b in ranges:
            a, b = offset + a, offset + b
            samples = dict(before=max(0, index(a) - 1), first=index(a),
                           early=index(a + (b - a) / 4), middle=index((a + b) / 2),
                           last=min(last, math.ceil(b * fps - 1e-7) - 1), after=index(b))
            frames.update(samples.values())
            windows.append({"start": a, "end": b, "frames": samples})
        offset += length
    if scenes and abs(offset - duration) > 1 / fps + .001:
        raise ValueError("Scene durations do not match assembled movie")
    ordered = sorted(frames)
    if len(ordered) > 100 or ordered[0] < 0:
        raise ValueError("Frame plan exceeds single-sheet review capacity")
    return {"fps": fps, "indices": ordered, "global": global_frames, "windows": windows,
            "cuts": cuts, "onsets": onsets, "legend_frames": [i for i in ordered if any(a <= i / fps < b for a, b in legends)],
            "columns": max(2, math.ceil(math.sqrt(len(ordered) * 9 / 16)))}


def mask_explanations(sheet, output, plan):
    with Image.open(sheet) as image:
        board = image.convert("RGB")
    draw = ImageDraw.Draw(board)
    _, top, _, bottom = ZONES["stage"]
    for tile, frame in enumerate(plan["indices"]):
        x = tile % plan["columns"] * TILE_WIDTH
        y = tile // plan["columns"] * (TILE_HEIGHT + LABEL_HEIGHT) + LABEL_HEIGHT
        end = bottom - (36 if frame in plan["legend_frames"] else 0)
        for a, b in ((0, top), (end, HEIGHT)):
            draw.rectangle((x, y + a * TILE_HEIGHT // HEIGHT, x + TILE_WIDTH - 1,
                            y + b * TILE_HEIGHT // HEIGHT - 1), fill="#080d15")
    board.save(output, format="PNG")
