"""Sample partial occlusion of distinct filled, palette-bound shapes in a diagram."""
import numpy as np


def overlap_reading(back, front, alpha, allowed=False):
    """Masks share a canvas. Contact and complete enclosure are separate relations."""
    if allowed:
        return None
    intersection = back & front
    area = int(intersection.sum())
    back_area, front_area = int(back.sum()), int(front.sum())
    if not area or not back_area or not front_area:
        return None
    fraction = area / back_area
    if area < 24 or (area / front_area >= .98 and fraction < .98) or fraction * alpha < .08:
        return None
    return {"covered_fraction": round(fraction, 4), "foreground_opacity": round(alpha, 3),
            "covered_mask_pixels": area}


def shape_mask(obj, camera, size):
    import cairo

    width, height = size
    surface = cairo.ImageSurface(cairo.FORMAT_A8, width, height)
    ctx = cairo.Context(surface)
    sx, sy = width / camera.frame_width, height / camera.frame_height
    cx, cy = camera.frame_center[:2]
    ctx.set_matrix(cairo.Matrix(sx, 0, 0, -sy, width/2 - cx*sx, height/2 + cy*sy))
    camera.set_cairo_context_path(ctx, obj)
    ctx.set_source_rgba(1, 1, 1, 1)
    ctx.fill()
    surface.flush()
    pixels = np.frombuffer(surface.get_data(), dtype=np.uint8).reshape(height, surface.get_stride())
    return pixels[:, :width] >= 96


def painted_overlaps(objects, camera, palette, allowed, timestamp):
    by_color = {}
    for entry in palette:
        by_color.setdefault(entry["color"].lower(), set()).add(entry["entity"])
    layers = []
    for item in sorted(objects, key=lambda item: item["draw_order"]):
        if item["kind"] != "shape" or not item.get("filled"):
            continue
        obj = item["object"]
        matches = by_color.get(obj.get_fill_color().to_hex().lower(), set())
        l, b, r, t = item["box"]
        if len(matches) != 1 or min(r-l, t-b) < .25:
            continue
        mask = shape_mask(obj, camera, (384, 216))
        name = next(iter(matches))
        alpha = float(np.max(obj.get_fill_opacity()))
        for other, other_mask, other_box in layers:
            if name == other:
                continue
            permitted = any(row["front"] == name and row["back"] == other and
                            row["start"] <= timestamp <= row["end"] for row in allowed)
            reading = overlap_reading(other_mask, mask, alpha, permitted)
            if reading:
                yield {"type": "structure_occlusion", "time_s": round(timestamp, 4),
                       "objects": [other, name], "boxes": [other_box, item["box"]], **reading,
                       "actionable_fix": f"{name} overlaps the painted area of {other}. Preserve both visible contours or declare the supported projection in the plan."}
        layers.append((name, mask, item["box"]))
