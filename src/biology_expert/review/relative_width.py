"""Audit endpoint width change of one visible subject against a stable reference."""
import json
import math

import av
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..state import digest


def contract_error(rule, duration):
    if not isinstance(rule, dict):
        return "expected a relative_width object"
    names = [rule.get(k) for k in ("subject", "reference")]
    if any(not isinstance(n, str) or not n.strip() for n in names) or names[0].strip().casefold() == names[1].strip().casefold():
        return "name distinct visible subject and reference"
    if rule.get("direction") not in ("increase", "decrease"):
        return "expected increase or decrease"
    for flag in ("fixed_framing", "monotonic"):
        if flag in rule and type(rule[flag]) is not bool:
            return f"expected a boolean for {flag}"
    start, end = rule.get("start"), rule.get("end")
    if not all(type(t) in (int, float) and math.isfinite(t) for t in (start, end, duration)) or not 0 <= start < end <= duration:
        return "expected a valid scene-relative interval"


def sample_frames(video, fractions):
    with av.open(str(video)) as media:
        stream = media.streams.video[0]
        times = [frame.time for frame in media.decode(stream)]
    if len(times) < 2 or any(t is None for t in times):
        raise ValueError("missing presentation timestamps")
    indices = [min(range(len(times)), key=lambda i: abs(times[i]-times[0]-f*(times[-1]-times[0]))) for f in fractions]
    if len(set(indices)) != len(indices):
        raise ValueError("interval too short for distinct review frames")
    with av.open(str(video)) as media:
        return [(times[i]-times[0], frame.to_image()) for i, frame in enumerate(media.decode(video=0)) if i in indices]


def edge_width(image, span):
    """Snap approximate horizontal endpoints to nearby high-contrast image edges."""
    w, h = image.size
    if not isinstance(span, list) or len(span) != 3 or not all(type(v) in (int,float) and 0 < v < 1000 for v in span):
        raise ValueError("missing normalized [left,right,y] span")
    left, right, y = (round(span[0]*w/1000), round(span[1]*w/1000), round(span[2]*h/1000))
    radius = min(round((right-left)*.20), max(7, round(w*.015)))
    if radius < 2 or left-radius < 1 or right+radius >= w-1 or y < 2 or y >= h-2:
        raise ValueError("span too small or clipped")
    strip = np.asarray(image.convert("RGB"), dtype=float)[y-2:y+3].mean(axis=0)
    slope = np.linalg.norm(np.diff(gaussian_filter1d(strip, 1, axis=0), axis=0), axis=1)
    edges = []
    for x in (left, right):
        segment = slope[x-radius:x+radius+1]
        peak = int(segment.argmax())
        if peak in (0, len(segment)-1) or segment[peak] < 6:
            raise ValueError("edge not resolved near the proposed landmark")
        edges.append(x-radius+peak)
    return edges[1]-edges[0]


def audit(models, scene, raw, folder):
    rule = scene["observable_contract"]["relative_width"]
    report = {"raw_sha256": digest(raw), "requirement": rule, "samples": [], "status": "UNMEASURED"}
    try:
        count = 5 if rule.get("fixed_framing") or rule.get("monotonic") else 2
        fractions = np.linspace(rule["start"], rule["end"], count) / scene["duration"]
        frames = sample_frames(raw, fractions)
        images = []
        for i, (_, image) in enumerate(frames):
            path = folder / f"width_endpoint_{i}.png"
            image.save(path)
            images.append(path)
        names = json.dumps({k:rule[k] for k in ("subject","reference")}, ensure_ascii=False)
        prompt = ("Locate the same subject and size reference in every image in input order. "
                  "For each, report the widest visible horizontal diameter between its own boundaries, on one row. "
                  "Coordinates normalized 0..1000 relative to each entire image. "
                  "Return JSON {same_subject:bool,comparable_view:bool,frames:[{subject:[left,right,y],"
                  "reference:[left,right,y]}, ...]}. Include exactly one row per image. "
                  "Use null for ambiguous, occluded or unidentifiable spans. Ignore labels. Objects: "+names)
        views = [image for _, image in frames]
        for attempt in range(2):
            loc = models.vision("width_landmarks", prompt, images[0], scene["scene_id"], references=images[1:])
            report.setdefault("localizations", []).append(loc)
            rows = loc.get("frames")
            if loc.get("same_subject") is not True or loc.get("comparable_view") is not True or not isinstance(rows,list) or len(rows)!=len(frames):
                raise ValueError("endpoints do not show comparable identified subjects")
            samples = []
            try:
                for (t,_), image, row in zip(frames, views, rows):
                    if not isinstance(row,dict):
                        raise ValueError("missing frame landmarks")
                    a,b = [edge_width(image,row.get(k)) for k in ("subject","reference")]
                    if min(a,b) <= 4:
                        raise ValueError("insufficient edge separation")
                    samples.append(dict(raw_time_s=t, subject_px=a, reference_px=b, ratio=a/b))
            except ValueError as exc:
                if attempt:
                    raise
                # Center each crop on the proposed structures. Retain original pixel scale.
                report["relocalization_reason"] = str(exc)
                crops = []
                images = []
                for i,(image,row) in enumerate(zip(views,rows)):
                    spans = [row.get(k) for k in ("subject","reference")] if isinstance(row,dict) else []
                    if len(spans)!=2 or any(not isinstance(v,list) or len(v)!=3 or
                            not all(type(n) in (int,float) and 0<n<1000 for n in v) or v[1]<=v[0] for v in spans):
                        raise
                    w,h = image.size
                    left = min(v[0] for v in spans)*w/1000
                    right = max(v[1] for v in spans)*w/1000
                    mid = sum(v[2] for v in spans)*h/2000
                    pad = (right-left)*.6
                    box = (max(0,int(left-pad)),max(0,int(mid-1.5*pad)),
                           min(w,int(right+pad)),min(h,int(mid+1.5*pad)))
                    cropped = image.crop(box)
                    path = folder / f"width_detail_{i}.png"
                    cropped.save(path)
                    crops.append(cropped)
                    images.append(path)
                views = crops
                continue
            report["samples"] = samples
            break
        report.update(classify(rule, report["samples"]))
    except ValueError as exc:
        report["reason"] = str(exc)
    return report

def classify(rule, samples):
    """Bound localization noise before assigning a teachable motion or camera defect."""
    def bounds(row):
        a, b = row["subject_px"], row["reference_px"]
        return (a-2)/(b+2), (a+2)/(b-2)

    def direction(left, right):
        lo, hi = bounds(left)
        final_lo, final_hi = bounds(right)
        if final_lo > hi:
            return "increase"
        if final_hi < lo:
            return "decrease"

    def defect(kind, first, last, instruction):
        return dict(status="REVISE", defect=kind, time_range=[first["raw_time_s"], last["raw_time_s"]],
                    repair=instruction)

    if rule.get("fixed_framing"):
        smallest = min(samples, key=lambda row: row["reference_px"])
        largest = max(samples, key=lambda row: row["reference_px"])
        # Allow 10% reference scale variation after accounting for pixel uncertainty.
        if largest["reference_px"]-2 > 1.10*(smallest["reference_px"]+2):
            first, last = sorted([smallest, largest], key=lambda row: row["raw_time_s"])
            return defect("framing_drift", first, last,
                          f"Lock the viewpoint and screen width of {rule['reference']} to the opening frame.")
    expected = rule["direction"]
    if rule.get("monotonic"):
        for j, right in enumerate(samples):
            for left in reversed(samples[:j]):
                observed = direction(left, right)
                if observed and observed != expected:
                    return defect("opposite_motion", left, right,
                                  f"Keep the relative width of {rule['subject']} changing in the {expected} direction throughout this interval.")
    observed = direction(samples[0], samples[-1])
    if observed is None:
        return dict(status="UNMEASURED", reason="change falls within pixel tolerance")
    if observed != expected:
        return defect("wrong_direction", samples[0], samples[-1],
                      f"Change the width of {rule['subject']} relative to {rule['reference']} in the {expected} direction.") | {"direction": observed}
    return dict(status="PASS", direction=observed)
