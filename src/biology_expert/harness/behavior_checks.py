"""Host measurements of declared behavior on decoded scene frames."""
from math import ceil, floor
from time import monotonic

import cv2
import numpy as np

from ..rendering.overlay_composer import ZONES
from ..parametric_scene import Samples

LEGACY_BEHAVIOR_CHECKS = ("substate_absence", "counterfactual_control", "multi_frame_disjoint_groups", "midstate_hold")
LOCAL_OUTPUT_CHECK = "local_output_confinement"
BEHAVIOR_CHECKS = (*LEGACY_BEHAVIOR_CHECKS, "single_side_exclusivity", "connector_integrity",
                   "delayed_onset_gating", LOCAL_OUTPUT_CHECK)
TIMES = (.05, .25, .50, .75, .95)
DELAYED_PROBE = "delayed_onset_spec"
DELAYED_TIMES = (.05, .35, .95)
PROBE_NAMES = ("separate_only_spec", "single_channel_local_spec", "dual_channel_full_spec", "hold_completed_spec")


def build_stage_roi_mask(frame_shape, object_registry, frame_index=None):
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = ZONES["stage"]
    roi = np.zeros((height, width), dtype=np.uint8)
    roi[y1:y2, x1:x2] = 1

    def exclude_box(box):
        left, top, right, bottom = map(round, box)
        roi[max(0, top-4):max(0, bottom+5), max(0, left-4):max(0, right+5)] = 0

    objects = {row["id"]: row for row in object_registry.get("objects", [])}
    aligned = object_registry.get("aligned_managed_leaders", {}).get(str(frame_index), {})
    for event in object_registry.get("events", []):
        if event.get("kind") in {"label", "legend"} and event.get("box"):
            left, top, right, bottom = event["box"]
            if objects.get(event.get("target"), {}).get("role") == "species":
                left -= 24
            exclude_box((left, top, right, bottom))
    for obj in objects.values():
        if obj.get("role") in {"label", "legend"} and obj.get("box"):
            exclude_box(obj["box"])
        is_leader = obj.get("role") == "leader"
        target = obj.get("target") if is_leader else obj["id"]
        if target in aligned:
            if is_leader and (aligned_line := aligned[target]) is not None:
                a, b, c, d = map(round, aligned_line)
                # Mask the visual stroke and codec halo, stopping inside the
                # four-pixel gap so the nearby mechanism stays measurable.
                left, right = max(0, min(a, c) - 2), min(width, max(a, c) + 3)
                clipped = np.ascontiguousarray(roi[:, left:right])
                cv2.line(clipped, (a-left, b), (c-left, d), 0, thickness=8)
                roi[:, left:right] = clipped
            continue
        line = obj.get("endpoints") if is_leader else obj.get("leader")
        if line:
            a, b, c, d = map(round, line)
            cv2.line(roi, (a, b), (c, d), 0, thickness=10)
    return roi.astype(bool)


def read_probe(video, registry, palette, *, times=TIMES):
    """Use nearest distinct declared colors to make assignments mutually exclusive."""
    samples = Samples(video)
    try:
        frames = {}
        for t in times:
            image = cv2.cvtColor(samples.frame(t), cv2.COLOR_BGR2RGB)
            index = round(np.clip(t, 0, 1) * (samples.count - 1))
            roi = build_stage_roi_mask(image.shape, registry, index)
            scores = []
            for color in palette:
                target = np.array(list(bytes.fromhex(color[1:])), dtype=np.int16)
                scores.append(np.max(np.abs(image.astype(np.int16) - target), axis=2))
            distances = np.stack(scores)
            nearest = np.argmin(distances, axis=0)
            frames[t] = (image, roi, {
                color: roi & (nearest == i) & (distances[i] <= 38)
                for i, color in enumerate(palette)
            })
        return frames
    finally:
        samples.cap.release()


def _count(frame, color):
    return int(np.count_nonzero(frame[2][color]))


def _groups(frame, color):
    mask = frame[2][color]
    clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    clean &= frame[1]
    n, labels, stats, centers = cv2.connectedComponentsWithStats(clean, connectivity=8)
    kept = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 25]
    gaps = []
    for offset, first in enumerate(kept[:-1] if len(kept) <= 8 else []):
        distance = cv2.distanceTransform((labels != first).astype(np.uint8), cv2.DIST_L2, 5)
        for second in kept[offset+1:]:
            gaps.append(float(distance[labels == second].min()))
    return dict(count=len(kept), pixels=int(np.count_nonzero(mask)), min_gap=round(min(gaps), 2) if gaps else None,
                centers=[[round(float(x), 1), round(float(y), 1)] for x, y in centers[kept]])


def substate_absence(frames, absent_colors, reference_colors, *, times=TIMES):
    rows = []
    for t in times:
        absent = {c: _count(frames[t], c) for c in absent_colors}
        references = {c: _count(frames[t], c) for c in reference_colors}
        rows.append(dict(t=t, absent=absent, references=references,
                         passed=all(n <= 15 for n in absent.values()) and all(n >= 60 for n in references.values())))
    return rows


def _compare_references(first, second, colors, *, same_mode):
    roi = first[1] & second[1]
    pixels, ious = {}, {}
    for color in colors:
        before, after = first[2][color] & roi, second[2][color] & roi
        pixels[color] = [int(np.count_nonzero(before)), int(np.count_nonzero(after))]
        ious[color] = int(np.count_nonzero(before & after)) / max(1, int(np.count_nonzero(before | after)))
    preserved = all(min(v) >= 60 and min(v) / max(v) >= .8 for v in pixels.values())
    geometry = all(v >= .93 for v in ious.values()) if same_mode else any(v < .95 for v in ious.values())
    return dict(reference_pixels=pixels, reference_iou=ious, same_opening_mode=same_mode,
                references_preserved=preserved, passed=preserved and geometry)


def counterfactual_control(frames, product_color, reference_colors):
    only, single, dual = (frames[name][.95] for name in PROBE_NAMES[:3])
    variants = [_groups(frame, product_color) for frame in (only, single, dual)]
    areas = [row["pixels"] for row in variants]
    passed = ([row["count"] for row in variants] == [0, 1, 2]
              and areas[0] <= 15 and areas[0] < areas[1] < areas[2])
    comparisons = [
        (PROBE_NAMES[0], PROBE_NAMES[2], only, dual, True),
        (PROBE_NAMES[0], PROBE_NAMES[1], only, single, False),
    ]
    return [dict(variants=variants, passed=passed)] + [
        dict(probes=[left, right], **_compare_references(before, after, reference_colors, same_mode=same))
        for left, right, before, after, same in comparisons
    ]


def compare_single_changes(frames, product, references):
    full = frames[PROBE_NAMES[2]][.95]
    reduced = frames["reduced_full"][.95]
    local = frames["dual_local"][.95]
    groups = _groups(reduced, product)
    channels = _compare_references(full, reduced, references, same_mode=True)
    channels["passed"] &= groups["count"] == 1 and 25 <= groups["pixels"] < _count(full, product)
    opening = _compare_references(full, local, references, same_mode=False)
    local_groups = _groups(local, product)
    opening["passed"] &= local_groups["count"] == 2
    return [dict(change="channels", groups=groups, **channels),
            dict(change="opening_mode", groups=local_groups, **opening)]


def _fragmentation_diagnostic(color, centers, expected):
    # Find a band of centers along either axis without changing the geometric verdict.
    axis_band = 6
    minimum = min(3, len(centers) - expected + 1)
    for axis in (0, 1):
        coordinates = sorted(center[axis] for center in centers)
        left = 0
        for right, position in enumerate(coordinates):
            while position - coordinates[left] > axis_band:
                left += 1
            if right - left + 1 >= minimum:
                return (f"Color {color} is fragmented into {len(centers)} segments along one axis; "
                        "draw secondary connectors/rungs BEFORE primary tracks so primary strokes stay contiguous.")
    return None


def multi_frame_disjoint_groups(frames, counts, *, times=TIMES[1:], min_gap=6):
    rows = []
    for t in times:
        for color, expected in counts.items():
            result = _groups(frames[t], color)
            n, gap = result["count"], result["min_gap"]
            error = ("DISJOINT_GROUP_COLLISION" if n < expected or (gap is not None and gap < min_gap)
                     else "EXTRA_COMPONENT_LEAKAGE" if n > expected else None)
            row = dict(t=t, color=color, expected=expected, **result, error=error, passed=error is None)
            if n > expected and (hint := _fragmentation_diagnostic(color, result["centers"], expected)):
                row["diagnostic"] = hint
            rows.append(row)
    return rows


def midstate_hold(frames, counts):
    groups = multi_frame_disjoint_groups(frames, counts, times=TIMES)
    start, roi, _ = frames[.05]
    similarity = [float(np.mean(np.max(np.abs(start.astype(np.int16)-frame.astype(np.int16)), axis=2)[roi & other] <= 22))
                  for t, (frame, other, _) in frames.items() if t != .05]
    # Foreground metrics prevent a mostly blank stage from hiding motion.
    ious = {}
    for color in counts:
        earlier = frames[.05][2][color]
        ious[color] = [
            int(np.count_nonzero(earlier & frame[2][color])) /
            max(1, int(np.count_nonzero(earlier | frame[2][color])))
            for t, frame in frames.items() if t != .05
        ]
    return groups + [dict(stage_similarity=min(similarity), foreground_iou=ious,
                          passed=min(similarity) >= .995 and all(min(v) >= .9 for v in ious.values()))]


def single_side_exclusivity(frames, product, references, *, expected_side=None):
    rows = []
    for t in TIMES[1:]:
        masks = frames[t][2]
        reference = np.logical_or.reduce([masks[color] for color in references])
        reference_y = np.where(reference)[0]
        product_y = np.where(masks[product])[0]
        if reference_y.size < 60:
            rows.append(dict(t=t, passed=False, diagnostic="The primary reference tracks must be visible."))
            continue
        # The midpoint of the outer reference edges remains defined when a local opening joins the flanks.
        mid = (int(reference_y.min()) + int(reference_y.max())) / 2
        upper = int(np.count_nonzero(product_y < mid))
        lower = int(np.count_nonzero(product_y > mid))
        passed = min(upper, lower) <= 15 and max(upper, lower) >= 100
        row = dict(t=t, y_mid=mid, upper_px=upper, lower_px=lower, passed=passed)
        if not passed:
            row["diagnostic"] = "Draw at least 100 product pixels on one template side and at most 15 on the opposite side. Remove bridging strokes and loops."
        else:
            side = "upper" if upper > lower else "lower"
            row["single_channel_side"] = side
            if expected_side is not None and side != expected_side:
                row.update(passed=False, diagnostic=f"Expected product on the {expected_side} track, measured {side}.")
        rows.append(row)
    return rows


def connector_integrity(only, local, color, references, *, local_window=None):
    start = _count(only[.05], color)
    end = _count(only[.95], color)
    rows = [dict(probe="separate_only_spec", initial_px=start, final_px=end, passed=start >= 40 and end <= start*.5)]
    for t in TIMES[1:]:
        frame = local[t]
        count = _count(frame, color)
        row = dict(probe="single_channel_local_spec", t=t, pixels=count, passed=count >= 40)
        if valid_local_window(local_window):
            ref = np.logical_or.reduce([frame[2][key] for key in references])
            xs = np.where(ref)[1]
            if xs.size:
                lo, hi = int(xs.min()), int(xs.max())
                left, right = (round(lo + (hi-lo)*v) for v in local_window)
                connector = frame[2][color]
                left_px = int(np.count_nonzero(connector[:,:left]))
                right_px = int(np.count_nonzero(connector[:,right:]))
                row.update(left_flank_px=left_px, right_flank_px=right_px,
                           passed=row["passed"] and min(left_px,right_px) >= 10)
        rows.append(row)
    for row in rows:
        if not row["passed"]:
            row["diagnostic"] = ("Keep visible connectors on both flanks of the local opening, including the last sample. "
                                 "Draw the initially paired full tracks with connectors and remove most connectors after separation.")
    return rows


def valid_local_window(window):
    return (isinstance(window, (list, tuple)) and len(window) == 2
            and all(type(value) in (float, int) for value in window)
            and 0 < window[0] < window[1] < 1)


def local_output_confinement(frames, product, references, window, connector=None, *, full_control=None):
    if not valid_local_window(window):
        return [dict(passed=False, diagnostic="Supply local_window as two increasing fractions strictly inside [0, 1].")]

    rows = []
    for t in TIMES[1:]:
        _, roi, masks = frames[t]
        reference = roi & np.logical_or.reduce([masks[color] for color in references])
        columns = np.flatnonzero(np.any(reference, axis=0))
        if columns.size < 2:
            rows.append(dict(t=t, passed=False, diagnostic="The reference tracks need a visible horizontal extent."))
            continue
        lo, hi = int(columns[0]), int(columns[-1])
        width = hi - lo
        nominal_left, nominal_right = (lo + width * fraction for fraction in window)
        padding = floor(width * .03)
        left = ceil(nominal_left) - padding
        right = floor(nominal_right) + padding
        if connector is not None:
            paired = np.flatnonzero(np.any(roi & masks[connector], axis=0))
            left_rungs = paired[paired < nominal_left]
            right_rungs = paired[paired > nominal_right]
            if left_rungs.size:
                left = max(left, int(left_rungs[-1]) + 1)
            if right_rungs.size:
                right = min(right, int(right_rungs[0]) - 1)

        output = roi & masks[product]
        left_px = int(np.count_nonzero(output[:, :left]))
        open_px = int(np.count_nonzero(output[:, left:right+1]))
        right_px = int(np.count_nonzero(output[:, right+1:]))
        row = dict(t=t, reference_x_bounds=[lo, hi], open_span_x=[left, right],
                   left_flank_output_px=left_px, right_flank_output_px=right_px, open_span_output_px=open_px,
                   passed=max(left_px, right_px) <= 15 and open_px >= 100)
        if not row["passed"]:
            row["diagnostic"] = ("Draw output only along the exposed template within local_window. "
                                 "Keep output off both closed flanks and visibly present within the opening.")
        rows.append(row)

    if full_control is not None:
        final = TIMES[-1]
        local_px = _count(frames[final], product)
        full_px = _count(full_control[final], product)
        row = dict(t=final, local_output_px=local_px, reduced_full_output_px=full_px, passed=local_px < full_px)
        if not row["passed"]:
            row["diagnostic"] = "Completed local output must occupy strictly fewer pixels than its full-mode control."
        rows.append(row)
    return rows


def delayed_onset_gating(frames, product, references, expected, connector=None):
    initial, before, complete = (frames[t] for t in DELAYED_TIMES)
    early_ref = _compare_references(initial, before, references, same_mode=True)
    late_ref = _compare_references(initial, complete, references, same_mode=False)
    early_product = [_count(frame, product) for frame in (initial, before)]
    early_connectors = [_count(frame, connector) for frame in (initial, before)] if connector else []
    early = dict(times=list(DELAYED_TIMES[:2]), product_pixels=early_product,
                 reference_iou=early_ref["reference_iou"], connector_pixels=early_connectors,
                 passed=early_ref["references_preserved"] and all(iou >= .95 for iou in early_ref["reference_iou"].values())
                 and max(early_product) <= 15 and all(n >= 40 for n in early_connectors))
    final = _groups(complete, product)
    late = dict(t=DELAYED_TIMES[-1], expected_product_groups=expected, product=final,
                reference_iou=late_ref["reference_iou"],
                passed=late_ref["references_preserved"] and min(late_ref["reference_iou"].values()) < .90
                and final["count"] == expected and final["pixels"] > 15)
    if not early["passed"]:
        early["diagnostic"] = "Hold the initial pose and keep products absent before both declared onset windows."
    if not late["passed"]:
        late["diagnostic"] = "Complete both actions by their declared end times, keep the final opening, and draw the exact number of products."
    return [early, late]


def measure(operation):
    started = monotonic()
    rows = operation()
    return dict(passed=bool(rows) and all(row["passed"] for row in rows),
                measurements=rows, elapsed_s=round(monotonic()-started, 3))
