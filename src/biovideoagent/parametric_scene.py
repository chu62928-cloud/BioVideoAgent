"""Trusted parameterized raster renderer. The model supplies data only."""
import re
import subprocess
from time import sleep

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .rendering.plugins.flow_chain import LayoutConflict, SmartLabel
from .rendering.overlay_composer import BG, FPS, HEIGHT, STAGE_HEIGHT, TITLE_HEIGHT, WIDTH, encode_args, font
from .workflows.artifacts import save


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fraction(value):
    return type(value) in (int, float) and 0 <= value <= 1


def windows(rows):
    check(isinstance(rows,list) and len(rows)<=64, "Expected a bounded list of time windows")
    end = 0
    for row in rows:
        check(isinstance(row,dict), "Expected a time window object")
        a, b = row["start_frac"], row["end_frac"]
        check(fraction(a) and fraction(b) and end <= a < b, "Invalid or overlapping time windows")
        end = b


# Slots stay in the four margins of the stage. The mechanism fits inside
# x=324..956, y=184..536 of the 1280x720 canvas.
_LABEL_SLOTS = tuple(
    (side, (left, top, right, top + 80))
    for side, left, right in (("left", 24, 300), ("right", 980, 1256))
    for top in (184, 272, 360, 448)
) + tuple(
    (side, (left, top, left + 300, top + 72))
    for side, top in (("top", TITLE_HEIGHT + 8), ("bottom", TITLE_HEIGHT + STAGE_HEIGHT - 80))
    for left in (328, 652)
)


def allocate_label_slots(anchors):
    """Return object layout keyed by anchor ID. Sides are preferences, not requirements."""
    check(isinstance(anchors, (list, tuple)) and len(anchors) <= len(_LABEL_SLOTS),
          f"Expected at most {len(_LABEL_SLOTS)} label anchors")
    by_id = {}
    for anchor in anchors:
        check(isinstance(anchor, dict) and {"id", "text", "target", "side"} <= anchor.keys(),
              "Label anchor requires id, text, target and side")
        key, text, target, side = (anchor[field] for field in ("id", "text", "target", "side"))
        check(isinstance(key, str) and key and key not in by_id, "Label anchor IDs must be unique")
        check(isinstance(text, str) and text.strip() and len(text) <= 120, f"Invalid label text for {key}")
        check(side in ("left", "right", "top", "bottom"), f"Invalid label side for {key}")
        check(isinstance(target, (list, tuple)) and len(target) == 2
              and all(type(value) in (float, int) for value in target)
              and 0 <= target[0] < WIDTH and TITLE_HEIGHT <= target[1] < TITLE_HEIGHT + STAGE_HEIGHT,
              f"Label anchor {key} must point inside the stage")
        color = anchor.get("color", "#AABBCB")
        check(isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color), f"Invalid label color for {key}")
        by_id[key] = text, target, side, color

    free = list(enumerate(_LABEL_SLOTS))
    layout = {}
    pending = sorted(by_id.items(), key=lambda item: (item[1][1][1], item[1][1][0], item[0]))
    for preferred_only in (True, False):
        overflow = []
        for key, (_, (tx, ty), preferred, color) in pending:
            def rank(entry):
                index, (side, (x1, y1, x2, y2)) = entry
                distance = ((x1 + x2) / 2 - tx)**2 + ((y1 + y2) / 2 - ty)**2
                return side != preferred, distance, index

            chosen = min(free, key=rank)
            _, (side, slot) = chosen
            if preferred_only and side != preferred:
                overflow.append((key, by_id[key]))
                continue
            free.remove(chosen)
            x1, y1, x2, y2 = slot
            if side in ("left", "right"):
                edge = (x2 + 2 if side == "left" else x1 - 2, (y1+y2)/2)
            else:
                edge = ((x1+x2)/2, y2 + 2 if side == "top" else y1 - 2)
            layout[key] = dict(slot=list(slot), leader=[*edge, tx, ty], managed_label=True,
                               leader_color=color, leader_side=side)
        pending = overflow
    return layout


def _fit_managed_label(text, object_id, slot):
    left, top, right, bottom = slot
    width = right - left - 8
    center = ((left + right) / 2, (top + bottom) / 2)
    for size in range(25, 9, -1):
        face = font(size, text=text)
        lines = []
        line = ""
        for word in text.split():
            proposed = f"{line} {word}" if line else word
            if face.getlength(proposed) <= width:
                line = proposed
                continue
            if line:
                lines.append(line)
            line = word
            while face.getlength(line) > width:
                split = next(i for i in range(1, len(line)+1) if face.getlength(line[:i]) > width) - 1
                lines.append(line[:split])
                line = line[split:]
        if line:
            lines.append(line)
        height = len(lines) * (size+5)
        if height <= bottom - top:
            width_used = max(face.getlength(line) for line in lines) + 8
            x, y = center
            return SmartLabel(tuple(lines), size, center, (x-width_used/2, y-height/2, x+width_used/2, y+height/2))
    raise LayoutConflict([object_id], (0, 1), 1)


def compile_scene(ir, scene, folder, ctx, geometry, frame):
    if "archetype" not in ir:
        ir = ir | {"archetype": scene["archetype"]}
    duration = scene["duration"]
    objects = geometry.pop("objects")
    objects_by_id = {row["id"]: row for row in objects}
    entity_colors = {}
    for row in scene.get("entity_style_guide", []):
        name, color = row.get("entity"), row.get("color")
        if isinstance(name, str) and isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            entity_colors.setdefault(" ".join(name.casefold().split()), set()).add(color.upper())
    occupied = []
    events = []
    for event in ir.get("label_events", []):
        obj = objects_by_id[event["target_id"]]
        slot = obj["slot"]
        managed = obj.get("managed_label") is True
        if managed:
            label = _fit_managed_label(event["text"], obj["id"], slot)
            occupied.append((obj["id"], label.box, (event["start_frac"], 1)))
        else:
            label = SmartLabel.fit(event["text"], obj["id"], [slot], (event["start_frac"], 1),
                                   occupied, nominal=25, minimum=17)
        check(label.box[1] >= TITLE_HEIGHT and label.box[3] <= TITLE_HEIGHT+STAGE_HEIGHT,
              "Label outside stage")
        if obj.get("role") == "species":
            check(label.box[0]-24 >= slot[0], "Legend symbol does not fit label slot")
        events.append(dict(id=obj["id"] + "_label", kind="label", target=obj["id"], start=event["start_frac"],
                           lines=label.lines, box=label.box, center=label.center, size=label.size))
        if managed:
            events[-1]["managed_label"] = True
            colors = entity_colors.get(" ".join(event["text"].casefold().split()), set())
            if len(colors) == 1:
                events[-1]["target_color"] = next(iter(colors))
    objects.extend(dict(id=obj["id"]+"_leader", role="leader", target=obj["id"], endpoints=obj["leader"])
                   for obj in list(objects) if "leader" in obj)
    registry = dict(archetype=ir["archetype"], duration=duration, objects=objects, events=events, **geometry)
    save(folder/"object_registry.json", registry)
    save(folder/"diagram_ir.json", ir)
    save(folder/"diagram_pipeline.json", dict(pipeline=ir["archetype"], attempt=ctx.relative(folder)))
    return RasterScene(frame, registry)


def particle(draw, x, y, species):
    box = (x-6, y-6, x+6, y+6)
    if species["shape"] == "diamond":
        draw.polygon([(x,y-7),(x+7,y),(x,y+7),(x-7,y)], fill=species["color"])
    elif species["shape"] == "square":
        draw.rectangle(box, fill=species["color"])
    else:
        draw.ellipse(box, fill=species["color"])


def _managed_leader_line(image, event, obj):
    line = obj["leader"]
    side = obj.get("leader_side")
    if side not in {"left", "right"}:
        return line

    x, y = map(round, line[-2:])
    gap = 4
    color = event.get("target_color")
    rgb = tuple(bytes.fromhex(color[1:])) if color else None

    def foreground(box):
        pixels = np.asarray(image.crop(box))
        return np.all(pixels == rgb, axis=2) if rgb else np.any(pixels != BG, axis=2)

    left, top = max(0, x - gap), max(TITLE_HEIGHT, y - 1)
    right, bottom = min(WIDTH, x + gap + 1), min(TITLE_HEIGHT + STAGE_HEIGHT, y + 2)
    if foreground((left, top, right, bottom)).any():
        return line

    # Search into the stage on the anchor's side of the midline, before any
    # labels are painted. Bound the search so a missing target stays missing.
    radius = 96
    middle = TITLE_HEIGHT + STAGE_HEIGHT // 2
    top = max(TITLE_HEIGHT if y < middle else middle, y - radius)
    bottom = min(middle if y < middle else TITLE_HEIGHT + STAGE_HEIGHT, y + radius + 1)
    direction = 1 if side == "left" else -1
    left = x if side == "left" else max(0, x - radius)
    right = min(WIDTH, x + radius + 1) if side == "left" else x + 1
    occupied = foreground((left, top, right, bottom))
    columns = np.flatnonzero(occupied.any(axis=0))
    if not columns.size:
        return None if rgb else line

    column = columns[0] if side == "left" else columns[-1]
    rows = np.flatnonzero(occupied[:, column])
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    # Prefer the continuous stroke over a small mark at the same edge.
    center = lambda run: top + (int(run[0]) + int(run[-1])) / 2
    target_y = round(center(min(runs, key=lambda run: (-len(run), abs(center(run) - y)))))
    target_x = int(left + column - direction * gap)
    start_x = event["box"][2 if side == "left" else 0] + direction * 2
    if (target_x - start_x) * direction <= 0:
        return None if rgb else line
    return [start_x, event["center"][1], target_x, target_y]


class RasterScene:
    def __init__(self, frame, registry):
        self.frame = frame
        self.registry = registry

    def image(self, t):
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        self.frame(draw, self.registry, t)
        visible_labels = [event for event in self.registry["events"]
                          if event["kind"] == "label" and event["start"] <= t]
        managed = [event for event in visible_labels if event.get("managed_label")]
        objects = {row["id"]: row for row in self.registry["objects"]}
        if managed:
            aligned_leaders = {}
            self._draw_managed_leaders(image, managed, visible_labels, objects, aligned_leaders)
            if aligned_leaders:
                image.info["aligned_managed_leaders"] = aligned_leaders
        for event in visible_labels:
            obj = objects[event["target"]]
            if "leader" in obj and not event.get("managed_label"):
                line=list(obj["leader"])
                if obj.get("preserve_anchor"):
                    # Preserve the painted target pixel at the leader tip.
                    dx,dy=line[0]-line[2],line[1]-line[3]
                    length=(dx*dx+dy*dy)**.5
                    line[2]+=round(2*dx/length)
                    line[3]+=round(2*dy/length)
                draw.line(line, fill="#AABBCB", width=2)
            if obj["role"] == "species":
                x = event["box"][0]-12
                y = event["center"][1]
                particle(draw,x,y,obj)
            x, y = event["center"]
            text = "\n".join(event["lines"])
            face = font(event["size"], text=text) if event.get("managed_label") else font(event["size"])
            draw.multiline_text((x,y), text, font=face, anchor="mm",
                                align="center", fill="#F5F5F5")
        return image

    @staticmethod
    def _draw_managed_leaders(image, labels, visible_labels, objects, aligned_leaders):
        layer = Image.new("RGBA", image.size)
        draw = ImageDraw.Draw(layer)
        for event in labels:
            obj = objects[event["target"]]
            line = _managed_leader_line(image, event, obj)
            if line != obj["leader"]:
                aligned_leaders[event["target"]] = line
            if line is not None:
                draw.line(line, fill=obj["leader_color"], width=2)
        # Clear every visible label box, including legacy boxes in mixed scenes.
        for event in visible_labels:
            draw.rectangle(event["box"], fill=(0, 0, 0, 0))
        image.paste(layer, mask=layer.getchannel("A"))

    def render(self, folder):
        target = folder/"diagram_raw.mp4"
        frames = round(FPS * self.registry["duration"])
        check(frames >= 2, "Insufficient duration")
        command = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",
                   f"{WIDTH}x{HEIGHT}","-r",str(FPS),"-i","-",*encode_args(),str(target)]
        aligned_frames = {}
        with subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
            try:
                for i in range(frames):
                    image = self.image(i/(frames-1))
                    pipe.stdin.write(image.tobytes())
                    if aligned := image.info.get("aligned_managed_leaders"):
                        aligned_frames[str(i)] = aligned
            finally:
                pipe.stdin.close()
            if pipe.wait():
                raise RuntimeError("Parameterized video encoding failed")
        if aligned_frames:
            self.registry["aligned_managed_leaders"] = aligned_frames
            save(folder/"object_registry.json", self.registry)
        return target


class Samples:
    def __init__(self, video):
        path = str(video)
        for delay in (0, .25, .6, 1.2):
            if delay:
                sleep(delay)
            cap = cv2.VideoCapture(path)
            usable = False
            try:
                if cap.isOpened():
                    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    ok, first = cap.read()
                    usable = count > 0 and ok and first is not None and first.shape[:2] == (HEIGHT, WIDTH)
                    if usable:
                        self.cap, self.count, self._first = cap, count, first
                        return
            finally:
                if not usable:
                    cap.release()
        raise ValueError("Invalid decoded frame: unable to open the video and read its first frame")

    def frame(self, t):
        index = round(np.clip(t, 0, 1)*(self.count-1))
        if index == 0:
            return self._first.copy()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self.cap.read()
        check(ok and image is not None and image.shape[:2] == (HEIGHT, WIDTH), "Invalid decoded frame")
        return image

    def labels(self, registry):
        rows = []
        for event in registry["events"]:
            if event["kind"] != "label":
                continue
            left, top, right, bottom = map(round, event["box"])
            def visible(t):
                patch = self.frame(t)[top:bottom,left:right]
                return np.mean(np.min(patch,axis=2)>206) > .01
            start = event["start"]
            passed = visible(min(1,start+.04)) and (start<.04 or not visible(start-.04))
            rows.append(dict(id=event["id"], passed=bool(passed)))
        return rows


def mask(image, color, tolerance=44):
    bgr = bytes.fromhex(color[1:])[::-1]
    values = np.frombuffer(bgr, dtype=np.uint8).astype(int)
    return cv2.inRange(image, tuple(map(int, np.maximum(values-tolerance,0))),
                       tuple(map(int, np.minimum(values+tolerance,255)))) > 0


def identities(objects, labels):
    import re
    ids = [row["id"] for row in objects]
    check(all(isinstance(key,str) and 0 < len(key) <= 80 for key in ids) and
          len(ids) == len(set(ids)), "Structure identifiers must be unique")
    for row in objects:
        check(isinstance(row["label"],str) and 0 < len(row["label"]) <= 120, "Invalid structure label")
        for key in ("color", "tint_color"):
            if key in row:
                check(re.fullmatch("#[0-9a-fA-F]{6}", row[key]), "Invalid color")
    check(len(labels) <= len(ids), "Too many labels")
    for label in labels:
        check(set(label) == {"target_id","text","start_frac"} and label["target_id"] in ids and
              isinstance(label["text"],str) and 0 < len(label["text"]) <= 120 and
              fraction(label["start_frac"]) and label["start_frac"] < 1, "Invalid label event")
    return set(ids)
