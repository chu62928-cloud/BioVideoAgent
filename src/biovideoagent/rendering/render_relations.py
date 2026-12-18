"""Measure relationships over live rendered Manim objects and their stroke masks."""
import math

import numpy as np

# A one-pixel raster tolerance covers quantization and antialiasing at 720p.
# Used with synthetic contacts, separated outlines and penetrations in regression tests.
RASTER_TOLERANCE_PX = 1


def polyline(obj):
    return [point[:2].tolist() for point in obj.get_start_anchors()] + [obj.get_end()[:2].tolist()]


def _segment_distance(point, start, end):
    x, y = np.asarray(end) - start
    dx, dy = np.asarray(point) - start
    scale = x*x + y*y
    t = min(1, max(0, (dx*x + dy*y)/scale)) if scale else 0
    return math.hypot(dx-t*x, dy-t*y)


def _box_hit(path, box):
    # Imported from the same sandbox-safe geometry module used by the original audit.
    if __package__:
        from ..canvas_geometry import _segment_intersects
    else:
        from canvas_geometry import _segment_intersects
    return any(_segment_intersects(a, b, box, inset=0) for a, b in zip(path, path[1:]))


def leader_observation(path, target, obstacles):
    tip = path[-1]
    anchored = any(_segment_distance(tip, a, b) <= .09 for a, b in target)
    hits = [key for key, box in obstacles.items() if _box_hit(path, box)]
    return {"path": path, "target_distance": round(min((_segment_distance(tip, a, b)
                            for a, b in target), default=100.), 4),
            "anchored": anchored, "obstacles": hits,
            "violation": int(not anchored) + len(hits), "status": "PASS" if anchored and not hits else "FAIL"}


def stroke_mask(camera, obj, bounds=None):
    """Rasterize the live stroke with Manim's actual Cairo camera transform."""
    import cairo

    if bounds is None:
        bounds = (0, 0, camera.pixel_width, camera.pixel_height)
    x0, y0, x1, y1 = bounds
    surface = cairo.ImageSurface(cairo.FORMAT_A8, x1-x0, y1-y0)
    ctx = cairo.Context(surface)
    sx, sy = camera.pixel_width / camera.frame_width, camera.pixel_height / camera.frame_height
    cx, cy = camera.frame_center[:2]
    ctx.set_matrix(cairo.Matrix(sx, 0, 0, -sy, camera.pixel_width/2 - cx*sx-x0,
                                camera.pixel_height/2 + cy*sy-y0))
    camera.set_cairo_context_path(ctx, obj)
    ctx.set_line_width(float(obj.get_stroke_width()) * camera.cairo_line_width_multiple)
    ctx.set_source_rgba(1, 1, 1, 1)
    ctx.stroke()
    surface.flush()
    pixels = np.frombuffer(surface.get_data(), dtype=np.uint8).reshape(y1-y0, surface.get_stride())
    return pixels[:, :x1-x0] >= 96


def _cross_sections(mask, scan, side):
    if side in ("left", "right"):
        return [np.flatnonzero(mask[i, :]) for i in scan]
    return [np.flatnonzero(mask[:, i]) for i in scan]


def contour_observation(inner, outer, side, mode, kind, visible_inner=None, visible_outer=None):
    """Measure signed clearance of the actual stroked contours along the requested side."""
    pixels = np.argwhere(inner)
    if not pixels.size or not outer.any():
        return {"status": "UNMEASURED", "reason": "missing stroked contours"}
    directions = ("left", "right", "top", "bottom") if side == "all" else (side,)
    measures = {}
    for direction in directions:
        axis = 0 if direction in ("left", "right") else 1
        low, high = int(pixels[:, axis].min()), int(pixels[:, axis].max())
        start, stop = low + (high-low)//4, high - (high-low)//4
        scan = range(start, stop+1)
        first = _cross_sections(inner, scan, direction)
        second = _cross_sections(outer, scan, direction)
        left = direction in ("left", "top")
        if sum(bool(a.size and b.size) for a, b in zip(first, second)) < max(1, len(scan)//2):
            return {"status": "UNMEASURED", "reason": "requested contour has no common scanlines"}
        gaps = []
        penetration = []
        rendered = 0
        for i, a, b in zip(scan, first, second):
            if not a.size or not b.size:
                continue
            if not left:
                a, b = -a[::-1], -b[::-1]
            a_split = np.flatnonzero(np.diff(a) > 1)
            b_split = np.flatnonzero(np.diff(b) > 1)
            a0, a1 = int(a[0]), int(a[a_split[0]] if a_split.size else a[-1])
            b0, b1 = int(b[0]), int(b[b_split[0]] if b_split.size else b[-1])
            gaps.append(a0 - b1 - 1)
            penetration.append(max(0, b0 - a0))
            if visible_inner is not None:
                positions = [a0 if left else -a0, b0 if left else -b0]
                full = _cross_sections(visible_inner, [i], direction)[0]
                shell = _cross_sections(visible_outer, [i], direction)[0]
                # At a touch, one stroke may cover its peer's outer edge.
                rendered += int(any(abs(int(n)-positions[0]) <= a1-a0+2 for n in full)
                                and any(abs(int(n)-positions[1]) <= b1-b0+2 for n in shell))
        if visible_inner is not None and rendered < max(1, len(gaps)//3):
            return {"status": "UNMEASURED", "reason": "contours not independently visible in rendered frame"}
        closest, furthest, crossed = min(gaps), max(gaps), max(penetration)
        measures[direction] = {"min_gap_px": closest, "max_gap_px": furthest, "penetration_px": crossed,
                               "visible_scanlines": rendered if visible_inner is not None else None}
    if kind == "contact":
        gaps = [r["min_gap_px"] if mode == "point" else r["max_gap_px"] for r in measures.values()]
        distance = min(gaps) if mode == "point" else max(gaps)
        violation = max(0, distance - RASTER_TOLERANCE_PX)
    else:
        violation = max(0, RASTER_TOLERANCE_PX + 1 - min(r["min_gap_px"] for r in measures.values()))
    violation = max(violation, max(r["penetration_px"] for r in measures.values()) - RASTER_TOLERANCE_PX)
    return {"status": "FAIL" if violation else "PASS", "violation": violation,
            "tolerance_px": RASTER_TOLERANCE_PX, "sides": measures}


def sample_relations(camera, frame, timestamp, duration, declarations, leaders, bound):
    """Evaluate relationships on the in-memory frame before video encoding."""
    moment = timestamp / duration
    active = {key: obj for kind, key, obj in bound if kind == "contour"}
    gates = {key: obj for kind, key, obj in bound if kind == "gate"}
    shapes = {key: obj for kind, key, obj in bound if kind in ("outline", "gate")}
    observations = []
    for row in declarations:
        if not row["start_frac"] <= moment < row["end_frac"]:
            continue
        if row["kind"] == "state":
            key = row["entities"][0]
            gate = gates.get(key)
            if gate is None or len(gate.submobjects) != 2 or row.get("expected_state") not in ("open", "closed"):
                continue
            first, second = gate.submobjects
            gap = max(first.get_left()[0]-second.get_right()[0], second.get_left()[0]-first.get_right()[0],
                      first.get_bottom()[1]-second.get_top()[1], second.get_bottom()[1]-first.get_top()[1])
            observed = "open" if gap > .17 else "closed" if gap <= .035 else "transition"
            status = "PASS" if observed == row["expected_state"] else "FAIL"
            observations.append(row | {"status": status, "observed_state": observed,
                                       "opening": round(gap, 4), "violation": int(status == "FAIL")})
            continue
        if row["kind"] not in ("contact", "separation"):
            continue
        if (row["kind"] == "separation" and set(row["entities"]) == {"side_a", "side_b"}
                and not any(key in active for key in row["entities"])):
            pair = [shapes.get(key) for key in row["entities"]]
            if any(obj is None for obj in pair):
                observations.append(row | {"status": "UNMEASURED", "reason": "missing region"})
                continue
            # Inspect the actual painted region interiors on parallel image scanlines.
            boxes = [camera.points_to_pixel_coords(obj, np.array([obj.get_corner([-1,-1,0]),
                     obj.get_corner([1,1,0])])) for obj in pair]
            centers = np.array([box.mean(axis=0) for box in boxes])
            axis = int(np.argmax(np.abs(centers[0]-centers[1])))
            ordered = sorted(zip(boxes, pair), key=lambda item: item[0][:,axis].mean())
            across = 1-axis
            low = max(box[:,across].min() for box in boxes)
            high = min(box[:,across].max() for box in boxes)
            gaps = []
            for scan in np.linspace(low+.25*(high-low), high-.25*(high-low), 9).astype(int):
                line = frame[scan,:,:3] if axis == 0 else frame[:,scan,:3]
                visible = []
                for box, obj in ordered:
                    left, right = sorted(box[:,axis])
                    center = int((left+right)/2)
                    rgb = line[center].astype(int)
                    if max(rgb) < 8:
                        break
                    mask = np.max(np.abs(line[left:right+1].astype(int)-rgb),axis=1) < 9
                    positions = np.flatnonzero(mask) + left
                    if len(positions) < (right-left)*.4:
                        break
                    visible.append(positions)
                if len(visible) == 2:
                    gaps.append(int(visible[1][0]-visible[0][-1]-1))
            if len(gaps) < 5:
                value = {"status":"UNMEASURED","reason":"insufficient visible region scanlines"}
            else:
                violation = max(0, RASTER_TOLERANCE_PX+1-min(gaps))
                value = {"status":"FAIL" if violation else "PASS","violation":violation,
                         "min_gap_px":min(gaps),"visible_scanlines":len(gaps)}
            observations.append(row | value)
            continue
        pair = [active.get(key) for key in row["entities"]]
        if any(obj is None for obj in pair):
            value = {"status": "UNMEASURED", "reason": "bound contours unavailable"}
        else:
            first, second = pair
            corners = camera.points_to_pixel_coords(second, np.array([second.get_corner([-1, -1, 0]),
                                                                      second.get_corner([1, 1, 0])]))
            x0, y0 = np.min(corners, axis=0) - 12
            x1, y1 = np.max(corners, axis=0) + 13
            bounds = (max(0, x0), max(0, y0), min(camera.pixel_width, x1), min(camera.pixel_height, y1))
            x0, y0, x1, y1 = bounds
            if x0 >= x1 or y0 >= y1:
                value = {"status": "UNMEASURED", "reason": "contours outside the frame"}
            else:
                inner, outer = (stroke_mask(camera, obj, bounds) for obj in pair)
                pixels = frame[y0:y1, x0:x1, :3].astype(np.int16)
                visible = []
                for obj, mask in zip(pair, (inner, outer)):
                    color = np.rint(255 * obj.get_stroke_color().to_rgb()).astype(np.int16)
                    visible.append(mask & (np.max(np.abs(pixels - color), axis=2) <= 48))
                value = contour_observation(inner, outer, row["side"], row["mode"], row["kind"], *visible)
        observations.append(row | value)
    boundary = {}
    for kind, key, obj in bound:
        if kind == "boundary":
            boundary.setdefault(key, []).append(obj)
    for kind, key, obj in bound:
        if kind != "leader" or key not in leaders:
            continue
        binding = leaders[key]
        target_id = binding["target"]
        active_rules = [row for row in declarations if row["kind"] == "leader" and row["entities"] == [target_id]
                        and row["start_frac"] <= moment < row["end_frac"]]
        adopted = set().union(*(set(row.get("allow_crossing", [])) for row in active_rules))
        peers = boundary.get(target_id, []) or ([shapes[target_id]] if target_id in shapes else [])
        if not peers:
            continue
        outlines = []
        for target in peers:
            points = [target.point_from_proportion(i/64)[:2] for i in range(65) if target.has_points()]
            outlines.extend(zip(points, points[1:]))
            if not points:
                for part in target.submobjects:
                    points = polyline(part)
                    outlines.extend(zip(points, points[1:]))
        path = polyline(obj)
        obstacles = {}
        if binding.get("check_obstacles"):
            for name, shape in shapes.items():
                if name == target_id or name in adopted or not shape.has_points():
                    continue
                left, bottom = shape.get_left()[0], shape.get_bottom()[1]
                right, top = shape.get_right()[0], shape.get_top()[1]
                # Interior crossing, allowing exactly aligned endpoints and boundaries.
                obstacles[name] = (left+.012, bottom+.012, right-.012, top-.012)
        result = leader_observation(path, outlines, obstacles)
        rows = active_rules or [{"id": key, "kind": "leader", "entities": [target_id],
                                 "start_frac": binding["active_from_frac"], "end_frac": binding["active_to_frac"]}]
        observations.extend(row | result for row in rows)
    return observations
