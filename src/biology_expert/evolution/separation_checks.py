"""Pixel invariants for detached paired tracks and independently docked short marks."""
import cv2
import numpy as np

from .behavior_checks import TIMES, _compare_references, _count


def _components(frame, color):
    mask = frame[2][color]
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    rows = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if area >= 25:
            rows.append({"box": [x,y,x+w,y+h], "pixels": area, "center": [float(v) for v in centers[i]]})
    return sorted(rows, key=lambda row: row["center"][1])


def _vertical_gap(groups):
    return groups[1]["box"][1] - groups[0]["box"][3] if len(groups) == 2 else None


def _paired(track, layer, *, short=False):
    if len(track) != 2 or len(layer) != 2:
        return False
    for index, (ref, trace) in enumerate(zip(track, layer)):
        x0, y0, x1, y1 = ref["box"]
        left, top, right, bottom = trace["box"]
        horizontal_overlap = min(x1, right) - max(x0, left)
        vertical_gap = top-y1 if index == 0 else y0-bottom
        if not 0 <= vertical_gap <= 20:
            return False
        if short:
            if not (60 <= trace["pixels"] <= 1800 and right-left <= (x1-x0)*.25
                    and horizontal_overlap >= .8*(right-left)):
                return False
        elif horizontal_overlap < .8*(x1-x0):
            return False
    return True


def _central_pixels(frame, groups, palette):
    if len(groups) != 2:
        return None
    top, bottom = [row["center"][1] for row in groups]
    start = round(top+.30*(bottom-top))
    end = round(top+.70*(bottom-top))
    return sum(int(np.count_nonzero(frame[2][color][start:end])) for color in palette)


def full_span_separation_check(frames, reference, output, attachment, connector):
    only = frames["separate_only_spec"]
    initial = _components(only[.05], reference)
    paired = _vertical_gap(initial)
    connector_pixels = _count(only[.05], connector)
    rows = [{"probe":"separate_only_spec", "t":.05, "reference":initial, "reference_gap":paired,
             "connector_pixels":connector_pixels,
             "passed":paired is not None and 0 <= paired <= 42 and connector_pixels >= 120}]
    for key in ("separate_only_spec", "dual_full_duplex_spec"):
        frame = frames[key][.95]
        references = _components(frame, reference)
        products = _components(frame, output)
        ref_gap, product_gap = _vertical_gap(references), _vertical_gap(products)
        central = _central_pixels(frame, references, (reference, output, attachment, connector))
        paired_product = _paired(references, products)
        product_valid = (product_gap is not None and product_gap >= 60 and paired_product
                         if key == "dual_full_duplex_spec" else _count(frame, output) <= 15)
        rows.append({"probe":key, "t":.95, "reference":references, "output":products,
                     "reference_gap":ref_gap, "output_gap":product_gap, "central_pixels":central,
                     "paired_output":paired_product,
                     "passed":ref_gap is not None and ref_gap >= 80 and central is not None and central <= 15
                               and product_valid})
    return rows


def sequence_times(spec):
    values = list(TIMES)
    for key in ("separation_window", "attachment_window", "growth_window"):
        start, end = spec[key]
        values.extend((round(start-.04, 4), round((start+end)/2, 4), round(end+.03, 4)))
    return tuple(sorted(set(values)))


def sequence_window_checks(frames, spec, reference, output, attachment, connector):
    so, se = spec["separation_window"]
    ao, ae = spec["attachment_window"]
    go, ge = spec["growth_window"]
    reference_before = frames[round(so-.04, 4)]
    reference_after = frames[round(se+.03, 4)]
    old_gap = _vertical_gap(_components(reference_before, reference))
    new_gap = _vertical_gap(_components(reference_after, reference))
    comparison = _compare_references(frames[.05], reference_before, (reference,), same_mode=True)
    rows = [{"phase":"separation", "before_gap":old_gap, "after_gap":new_gap,
             "before_connectors":_count(reference_before,connector), "after_connectors":_count(reference_after,connector),
             "passed":comparison["passed"] and old_gap is not None and old_gap <= 42
                       and new_gap is not None and new_gap >= 80 and _count(reference_before,connector) >= 120
                       and _count(reference_after,connector) <= 15}]
    for key, color, start, end in (("attachment", attachment, ao, ae), ("growth", output, go, ge)):
        before = max(_count(frame, color) for t, frame in frames.items() if t <= round(start-.04, 4))
        final = frames[round(end+.03, 4)]
        pixels = _count(final, color)
        groups = _components(final, color)
        references = _components(final, reference)
        paired = _paired(references, groups, short=key == "attachment")
        rows.append({"phase":key,"before_pixels":before,"after_pixels":pixels,"after_groups":groups,
                     "paired":paired,"passed":before <= 15 and pixels >= 120 and paired})
    return rows


def independent_attachment_check(frames, probes, reference, output, attachment, connector):
    off = frames["attachment_off_spec"]
    only = frames["attachment_only_spec"]
    spec = probes["attachment_only_spec"]
    early = round(spec["attachment_window"][0]-.04, 4)
    off_counts = [_count(off[t], attachment) for t in TIMES]
    output_groups = _components(off[.95], output)
    off_refs = _components(off[.95], reference)
    rows = [{"probe":"attachment_off_spec", "sample_pixels":off_counts, "products":output_groups,
             "passed":max(off_counts) <= 15 and _paired(off_refs, output_groups)}]
    end = only[.95]
    ref = _components(end, reference)
    docks = _components(end, attachment)
    dock_gap = _vertical_gap(docks)
    dock_on = _paired(ref, docks, short=True)
    before = max(_count(only[t], attachment) for t in only if t <= early)
    products = max(_count(frame, output) for frame in only.values())
    rows.append({"probe":"attachment_only_spec", "before_pixels":before, "attachment":docks,
                 "attachment_gap":dock_gap, "output_pixels":products,
                 "passed":before <= 15 and products <= 15 and dock_gap is not None and dock_gap >= 60 and dock_on})
    rows.append({"probe":"attachment_only_spec", **_compare_references(end,off[.95],(reference,),same_mode=True)})
    full = frames["full_sequence_spec"]
    spec = probes["full_sequence_spec"]
    rows.extend(sequence_window_checks(full, spec, reference, output, attachment, connector))
    if spec.get("opposite_direction") is True:
        g0,g1 = spec["growth_window"]
        a1 = spec["attachment_window"][1]
        mid = full[round((g0+g1)/2,4)]
        docks = _components(full[round(a1+.03,4)],attachment)
        groups = _components(mid,output)
        refs = _components(mid,reference)
        offsets = [round(row["center"][0]-track["center"][0],2) for row,track in zip(groups,refs)]
        origins = [round(row["center"][0]-track["center"][0],2) for row,track in zip(docks,refs)]
        same_origin = len(origins) == len(offsets) == 2 and all(
            a*b > 0 and abs(a) > abs(b)+8 and abs(a) >= .32*(track["box"][2]-track["box"][0])
            for a,b,track in zip(origins,offsets,refs))
        opposite = len(offsets)==2 and offsets[0]*offsets[1] < 0 and min(map(abs, offsets)) >= 12
        rows.append({"probe":"full_sequence_spec","growth_centers_from_track_midpoints":offsets,
                     "attachment_centers_from_track_midpoints":origins,"passed":opposite and same_origin})
    return rows
