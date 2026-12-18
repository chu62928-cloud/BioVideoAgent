"""Deterministic content checks shared by the sandbox probe and unit tests."""
from itertools import combinations
from math import hypot


def luminance(rgb):
    return sum(weight * (value / 12.92 if value <= 0.04045 else ((value + .055) / 1.055)**2.4)
               for value, weight in zip(rgb, (.2126, .7152, .0722)))


def _segment_intersects(start, end, box, inset=.02):
    left, bottom, right, top = box
    left, bottom, right, top = left+inset, bottom+inset, right-inset, top-inset
    if left >= right or bottom >= top:
        return False
    low, high = 0.0, 1.0
    for a, b, lo, hi in ((start[0], end[0], left, right), (start[1], end[1], bottom, top)):
        delta = b-a
        if delta == 0:
            if not lo < a < hi:
                return False
            continue
        enter, leave = sorted(((lo-a)/delta, (hi-a)/delta))
        low, high = max(low, enter), min(high, leave)
        if low >= high:
            return False
    return high > max(0., low)


TEXT_PADDING = (.06, .04)


def intersection(a, b):
    return max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))


def padded(box):
    x, y = TEXT_PADDING
    return [box[0]-x, box[1]-y, box[2]+x, box[3]+y]


def _contains(outer, inner):
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


def _particle_overlaps(objects, canvas_area):
    closed = [(item, intersection(item["box"], item["box"]))
              for item in objects if item.get("closed_outline")]
    containers = [item["box"] for item, area in closed if area >= .05 * canvas_area]
    structures = [(item, area) for item, area in closed if area >= .008 * canvas_area and any(
        _contains(outer, item["box"]) and intersection(outer, outer) >= 1.25 * area
        for outer in containers)]
    for marker, area in closed:
        if not marker.get("marker_shape") or marker.get("active_transit"):
            continue
        for structure, structure_area in structures:
            if .0 < area <= .10 * structure_area and any(
                _segment_intersects(start, end, marker["box"], inset=-.02)
                for start, end in structure["closed_outline"]
            ):
                yield marker, structure


def _outer_particle_overlaps(objects, canvas_area):
    containers = [item for item in objects if not item.get("small_particle")
                  and item.get("outline_segments")
                  and intersection(item["box"], item["box"]) >= .05 * canvas_area]
    outer = [item for item in containers if not any(other is not item
             and other["box"] != item["box"] and _contains(other["box"], item["box"])
             for other in containers)]
    for marker in objects:
        if not marker.get("small_particle") or marker.get("active_transit"):
            continue
        area = intersection(marker["box"], marker["box"])
        if not 0 < area <= .003 * canvas_area:
            continue
        for container in outer:
            if any(_segment_intersects(start, end, marker["box"], inset=-.02)
                   for start, end in container["outline_segments"]):
                yield marker, container


def inspect_frame(objects, safe_box, time_s):
    """Boxes use displayed Manim axes; time refers to the scene video timeline."""
    flagged = []
    labels = [item for item in objects if item["kind"] == "text"]
    def issue(kind, items, **data):
        if len(items) == 2:
            data["boxes"] = [[round(value, 2) for value in item["box"]] for item in items]
        flagged.append({"type": kind, "time_s": round(time_s, 4),
                        "objects": [item["name"] for item in items], **data})
    for item in objects:
        x0, y0, x1, y1 = item["box"]
        sx0, sy0, sx1, sy1 = safe_box
        if not (sx0 <= x0 <= x1 <= sx1 and sy0 <= y0 <= y1 <= sy1):
            issue("out_of_bounds", [item], box=item["box"], safe_box=safe_box)
    for item in labels:
        light = min(luminance(rgb) for rgb in item["colors"])
        if light < .35:
            issue("low_luminance", [item], luminance=round(light, 5), threshold=.35,
                  suggested_text_colors=["#FFFFFF", "#E2E8F0", "#F5C542", "#7DD3FC"])
    for a, b in combinations(labels, 2):
        overlap = intersection(padded(a["box"]), padded(b["box"]))
        if overlap > 0:
            issue("text_overlap", [a,b], padded_intersection=round(overlap,5), padding=TEXT_PADDING)
    canvas_area = intersection(safe_box, safe_box)
    def auxiliary_box(item):
        x0, y0, x1, y1 = item["box"]
        return item.get("closed_box") and not (
            item.get("small_particle") and max(x1-x0, y1-y0) <= .35)

    boxes = sorted((item for item in objects if auxiliary_box(item)),
                   key=lambda item: intersection(item["box"], item["box"]), reverse=True)
    for primary, auxiliary in combinations(boxes, 2):
        primary_area = intersection(primary["box"], primary["box"])
        auxiliary_area = intersection(auxiliary["box"], auxiliary["box"])
        if primary_area < .05 * canvas_area or auxiliary_area > .5 * primary_area:
            continue
        if any(_segment_intersects(start, end, auxiliary["box"], inset=-.015)
               for start, end in primary.get("outline_segments", [])):
            issue("auxiliary_box_border_overlap", [primary, auxiliary],
                  actionable_fix="Move the auxiliary box outside the main container bounds into clear space.")
    for marker, container in _outer_particle_overlaps(objects, canvas_area):
        issue("particle_border_overlap", [marker, container], particle_box=marker["box"],
              actionable_fix="Place the resting particle clearly off the outer container stroke.")
    for marker, structure in _particle_overlaps(objects, canvas_area):
        x0, y0, x1, y1 = marker["box"]
        issue("particle_substructure_overlap", [marker, structure],
              particle_center=[round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3)],
              actionable_fix="Place the resting marker clear of the internal outline with a geometric exclusion margin.")
    for shape in (item for item in objects if item["kind"] in {"shape", "arrow"}):
        box = shape["box"]
        area = intersection(box, box)
        for label in labels:
            label_area = intersection(label["box"], label["box"])
            cover = intersection(box, label["box"])
            if area >= .05*canvas_area and shape.get("border_segments") and any(_segment_intersects(start, end, label["box"])
                                                    for start, end in shape["border_segments"]):
                issue("text_border_overlap", [label, shape])
            if (label_area and cover/label_area > .08 and
                (shape.get("filled") or shape["kind"] == "arrow") and
                (area < .30*canvas_area or shape.get("moving")) and
                shape.get("draw_order", 0) > label.get("draw_order", 0)):
                issue("text_shape_overlap", [label, shape], intersection_fraction=round(cover/label_area,5))
    for arrow in (item for item in objects if item["kind"] == "arrow"):
        for item in labels:
            if _segment_intersects(arrow["start"], arrow["end"], item["box"]):
                issue("arrow_through_text", [arrow,item])
    return flagged


def frame_sample_times(positions, actual):
    last_safe_time = max(0.0, actual - .05)
    return sorted({min(max(0.0, t), last_safe_time) for t in positions})


def needs_timeline_padding(actual, expected):
    return actual < expected - .05


def implausible_duration(actual, expected):
    return actual < .5 * expected or actual > 1.6 * expected


MIN_OBJECT_SHIFT = .65
MIN_OBJECT_RESIZE = .4
MIN_OBJECT_SCALE_FRACTION = .18
MIN_MOTION_SPAN = .45
MIN_MOVING_STEPS = 2


def geometry_motion(tracks):
    """Measure persistent visible geometry, excluding text and object replacement."""
    strongest = []
    for name, samples in tracks:
        if len(samples) < 3:
            continue
        previous_time, previous = samples[0]
        left, bottom, right, top = previous
        x, y = (left + right) / 2, (bottom + top) / 2
        width, height = right - left, top - bottom
        shift, resize, relative = 0., 0., 0.
        moving_steps, span = 0, 0.
        for time, box in samples[1:]:
            left, bottom, right, top = box
            dx, dy = (left + right) / 2 - x, (bottom + top) / 2 - y
            width_change, height_change = abs(right-left-width), abs(top-bottom-height)
            shift = max(shift, hypot(dx, dy))
            resize = max(resize, width_change, height_change)
            relative = max(relative, width_change / max(width, .01), height_change / max(height, .01))
            if max(abs(a-b) for a, b in zip(box, previous)) >= .04:
                moving_steps += 1
                span += time - previous_time
            previous_time, previous = time, box
        if span >= MIN_MOTION_SPAN and moving_steps >= MIN_MOVING_STEPS and (
            shift >= MIN_OBJECT_SHIFT or (resize >= MIN_OBJECT_RESIZE and relative >= MIN_OBJECT_SCALE_FRACTION)
        ):
            strongest.append({"object": name, "shift": round(shift, 4), "resize": round(resize, 4),
                              "relative_resize": round(relative, 4), "span": round(span, 4),
                              "moving_steps": moving_steps})
    strongest.sort(key=lambda item: max(item["shift"], item["resize"]), reverse=True)
    return {"passed": bool(strongest), "qualifying_objects": len(strongest), "examples": strongest[:8],
            "thresholds": {"shift": MIN_OBJECT_SHIFT, "resize": MIN_OBJECT_RESIZE,
                           "relative_resize": MIN_OBJECT_SCALE_FRACTION, "span": MIN_MOTION_SPAN,
                           "moving_steps": MIN_MOVING_STEPS}}
