"""Deterministic video checks and one-image reviews grounded in frozen claims."""
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ..prompts.composition import layout, policy
from ..rendering.media import probe
from ..rendering.overlay_composer import ffmpeg, font, layout_report
from ..planning.guidance import DIAGRAM
from ..planning.style import MICRO, scene_context
from ..planning.visual_spec import MICRO_GUIDANCE
from ..state import digest
from ..retrieval.textbook_figures import scoped_references
from ..workflows.artifacts import load, save


class Reviewer:
    """Check a candidate against the scene contract without scheduling repairs."""

    def __init__(self, models, root, facts, morphology_report):
        self.models = models
        self.root = root
        self.facts = facts
        self.morphology_report = morphology_report

    def run(self, state, candidate):
        from openai import APIConnectionError, APIStatusError
        from ..harness.archetypes import ArchetypeRegistry

        scene = {k:v for k,v in state["contract"].items() if k!="evidence_checklist"}
        movie = Path(candidate["video_path"])
        sheet = movie.parent/"contact_sheet.jpg"
        sample_sheet(movie,scene | {"review_tile_width":640},sheet)
        l0 = json.loads(candidate["l0_report_json"])
        registry = load(movie.parent/"object_registry.json",{})
        measured = l0["metrics"].get("registered_motion")
        if measured:
            ir=registry.get("ir",{})
            timing=[*registry.get("events",[]),*ir.get("transitions",[]),*ir.get("phases",[])]
            windows=[]
            for event in timing:
                start=event.get("start_frac",event.get("start"))
                end=event.get("end_frac",event.get("stop",1))
                if start is not None:
                    windows.append(dict(id=event.get("id"),start_s=round(start*scene["duration"],3),
                                        end_s=round(end*scene["duration"],3)))
            measured=review_seconds(measured,scene["duration"]) | {"scheduled_windows_seconds":windows}
        plugin = ArchetypeRegistry().plugins.get(scene.get("archetype"))
        supplement = {"visual_conventions": plugin.visual_conventions if plugin else "",
                      "decoded_event_measurements": measured}
        layout_ids = set()
        if plugin and plugin.fixed_layout:
            layout_ids = {obj["id"] for obj in registry.get("objects",[]) if obj.get("role") in ("label","leader")}
            layout_ids.update(event["id"] for event in registry.get("events",[]) if event.get("kind") == "label")
            supplement["compiler_layout"] = {"target_ids": sorted(layout_ids),
                                             "overlap_count": l0.get("overlap_count"),
                                             "out_of_bounds_count": l0.get("out_of_bounds_count")}
        try:
            report = critic(self.models,scene,self.facts,sheet,movie,
                            supplement=supplement,
                            references=scoped_references(scene,self.morphology_report,self.root))
        except (ValueError,APIConnectionError,APIStatusError) as error:
            return {"verdict":"SERVICE_INTERRUPTED","reason":str(error)[:600]}
        report = normalize_fixed_layout_review(report, l0, layout_ids)
        save(movie.parent/"l1.json",report)
        if report["verdict"]=="UNCERTAIN" or report.get("evidence_conflict"):
            return report | {"reported_verdict":report["verdict"],"verdict":"REVISE"}
        return report


MIN_PIXEL_MOTION = .00065

CATEGORIES = {"LAYOUT", "CODE", "MORPHOLOGY", "MOTION", "EVIDENCE"}


def media_metrics(video):
    raw = ffmpeg("-i", video, "-an", "-vf", "fps=6,scale=160:90,format=gray",
                 "-c:v", "rawvideo", "-threads", 1, "-f", "rawvideo", "-")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 90, 160).astype(np.float64) / 255
    if len(frames) < 4:
        raise ValueError("Not enough frames for motion evaluation")
    left, right = frames[:-1], frames[1:]
    differences = np.abs(left - right)
    motion = float(np.quantile(differences.mean(axis=(1, 2)), .8))
    first, second = left.mean(axis=(1, 2)), right.mean(axis=(1, 2))
    lc, rc = left - first[:, None, None], right - second[:, None, None]
    covariance = (lc * rc).mean(axis=(1, 2))
    ssim = ((2*first*second + .0001) * (2*covariance + .0009)
            / ((first**2 + second**2 + .0001)
               * ((lc**2).mean(axis=(1, 2)) + (rc**2).mean(axis=(1, 2)) + .0009)))
    transitions = np.where((ssim < .30) & (differences.mean(axis=(1, 2)) > .16))[0]
    return {"motion_score": motion, "min_adjacent_ssim": float(ssim.min()),
            "jump_times": [round((int(index)+1)/6, 3) for index in transitions],
            "sampled_frames": len(frames)}


def l0_check(video, base, expected_duration, layout, canvas_audit=None, *, registered_audit=None):
    metrics, error = {}, None
    checks = {"decode_and_duration": False, "motion": False, "continuity": False}
    counts = layout_report(layout["elements"])
    checks["layout"] = not (layout.get("unplaced") or any(counts.values()))
    if canvas_audit is not None:
        checks["in_canvas_layout"] = (
            canvas_audit.get("pass") is True and bool(canvas_audit.get("sampling_times"))
            and not canvas_audit.get("issues")
        )
    try:
        info = probe(video)
        checks["decode_and_duration"] = (abs(info["duration"] - expected_duration) <= .12
                                         and (info["width"], info["height"], info["fps"]) == (1280, 720, "30/1"))
        metrics = media_metrics(base)
        object_motion = (canvas_audit or {}).get("object_motion", {})
        geometric = checks.get("in_canvas_layout") is True and object_motion.get("passed") is True
        pixel = metrics["motion_score"] >= MIN_PIXEL_MOTION
        motion = pixel or geometric
        registry = Path(base).parent / "object_registry.json"
        if registry.exists():
            data = json.loads(registry.read_text())
            labels = [event for event in data.get("events", ()) if event.get("kind") == "label"]
            if any(event.get("managed_label") for event in labels):
                duration = data["duration"]
                elements = [dict(zone="stage", box=event["box"], start=event["start"]*duration, end=duration)
                            for event in labels]
                counts = layout_report([*layout["elements"], *elements])
                checks["layout"] = not (layout.get("unplaced") or any(counts.values()))
            if registered_audit is None:
                from ..harness.archetypes import ArchetypeRegistry
                registered_audit = ArchetypeRegistry().plugins[data.get("archetype","flow_chain")].audit_l0
            metrics["registered_motion"] = registered_audit(video,data)
            motion = metrics["registered_motion"]["passed"]
        checks.update(motion=motion, continuity=not metrics["jump_times"])
        metrics.update(motion_threshold=MIN_PIXEL_MOTION, pixel_motion_pass=pixel, object_motion_pass=geometric)
    except Exception as exception:
        error = str(exception)[:1300]
    category = (None if all(checks.values()) else "LAYOUT" if not checks["layout"] or checks.get("in_canvas_layout") is False else
                "CODE" if not checks["decode_and_duration"] else "MOTION")
    return {"passed": category is None, "checks": checks, "category": category,
            "metrics": metrics, "error": error, "in_canvas": canvas_audit, **counts}


def l0_feedback(report, visible_action=None):
    checks = report["checks"]
    notes = []
    for claim in report.get("metrics", {}).get("time_claims", []):
        if not claim["passed"]:
            notes.append(f"Verify the visible population throughout {claim['interval_s']} s: {claim['text']}. "
                         "Qualify an onset-only statement or revise the timing.")
    if checks.get("motion") is False and "registered_motion" in report["metrics"]:
        failed = [row["id"] for row in report["metrics"]["registered_motion"]["events"] if not row["passed"]]
        notes.append("Restore the declared visible event and timing for: " + ", ".join(failed))
    elif checks.get("motion") is False and "motion_score" in report["metrics"]:
        score = report["metrics"]["motion_score"]
        notes.append(f"The current motion_score is {score:.7f}; pixel motion requires at least "
                     f"{MIN_PIXEL_MOTION:.5f}, and the canvas probe did not verify sustained geometry motion. "
                     "Make the specified movement legible on the actual moving subjects during the planned interval. "
                     "Preserve stationary references, planned holds and the declared direction and boundaries.")
        if visible_action:
            notes.append("Required visible action: " + visible_action)
    if checks.get("continuity") is False and report["metrics"].get("jump_times"):
        notes.append("Use continuous interpolation across the jumps at seconds "
                     + ", ".join(map(str, report["metrics"]["jump_times"])) + ".")
    if checks.get("decode_and_duration") is False:
        notes.append("Produce a decodable 1280x720 scene at 30 FPS matching the planned duration.")
    if checks.get("layout") is False:
        notes.append("Fit the caption and condition tracks within their measured safe zones.")
    if checks.get("in_canvas_layout") is False:
        issues = report["in_canvas"].get("issues", [])
        # Give every distinct failure a slot before repeating examples of one kind.
        first = {}
        for pos, issue in enumerate(issues):
            first.setdefault(issue["type"], pos)
        order = list(first.values()) + [pos for pos in range(len(issues)) if pos not in first.values()]
        for pos in order[:max(10, len(first))]:
            issue = issues[pos]
            where = " at " + str(issue["time_s"]) + " seconds" if "time_s" in issue else ""
            objects = ", ".join(issue.get("objects", []))
            advice = {
                "low_luminance": "Use high-luminance lettering such as #FFFFFF or #E2E8F0.",
                "out_of_bounds": "Move the visible geometry inside the canvas safe area.",
                "text_shape_overlap": "Move the foreground shape away from the text.",
                "text_border_overlap": "Move the label off the container stroke.",
               "text_overlap": "Separate the visible labels.",
                "arrow_through_text": "Move the arrow path clear of the label.",
                "timeline_drift": "Match the authored motion timeline to the planned duration.",
                "missing_samples": "Keep the required states visible at their sample times.",
            }.get(issue["type"], issue.get("actionable_fix", "Correct the reported canvas issue and render again."))
            boxes = issue.get("boxes")
            if boxes and len(boxes) == 2 and len(issue.get("objects", [])) == 2:
                a, b = boxes
                label, obstacle = issue["objects"]
                coordinates = lambda box: "[" + ", ".join(f"{value:.2f}" for value in box) + "]"
                objects = f"{label!r} box={coordinates(a)}, {obstacle!r} box={coordinates(b)}"
                if issue["type"] == "text_overlap":
                    advice += (f" Move {label!r} left or {obstacle!r} right when their centers are ordered left to right; "
                               "otherwise reverse those directions. Keep at least 0.12 horizontal or 0.08 vertical clearance.")
                elif issue["type"] == "text_border_overlap":
                    advice += " Move the label inward or outward perpendicular to the intersecting edge."
                elif issue["type"] == "text_shape_overlap":
                    advice += " Move the label above or below the swept path, clear of both bounding boxes."
            kind = issue["type"]
            if kind == "particle_border_overlap":
                advice = ("Change the resting particle positions in their placement rule. Keep the full marker "
                          "box clear of the actual outer stroke by more than 0.02 scene units on its assigned "
                          "side at every resting sample. Preserve intentional crossings during transit.")
            if "target_endpoint" in issue:
                advice += f" Measured target endpoint {issue['target_endpoint']}. Verify attachment to the intended object and clear intervening objects throughout motion."
            if "padded_text_box" in issue:
                advice += f" Keep the particle path clear of the padded text box {issue['padded_text_box']}."
            notes.append(f"Canvas {issue['type']}{where}{' (' + objects + ')' if objects else ''}. {advice}")
    return " ".join(notes + ([report["error"]] if report.get("error") else []))


def contact_sheet(items, target, columns=2, *, crop=None, frame_indices=None, tile_width=480):
    tile_w, tile_h, label_h = tile_width, tile_width*9//16, 32
    rows = (len(items)+columns-1)//columns
    board = Image.new("RGB", (tile_w*columns, (tile_h+label_h)*rows), "#080d15")
    draw = ImageDraw.Draw(board)
    for index, (video, time, label) in enumerate(items):
        seek = ("-ss", f"{time:.4f}") if frame_indices is None else ()
        select = "" if frame_indices is None else f"select=eq(n\\,{frame_indices[index]}),"
        raw = ffmpeg(*seek, "-i", video, "-frames:v", 1,
                     "-vf", select + (crop + "," if crop else "") + f"scale={tile_w}:-2",
                     "-threads", 1, "-f", "image2pipe", "-vcodec", "png", "-")
        with Image.open(io.BytesIO(raw)) as actual:
            image = ImageOps.pad(actual.convert("RGB"), (tile_w, tile_h), color="#080d15")
        x, row = index % columns * tile_w, index//columns
        y = row*(tile_h+label_h)
        board.paste(image, (x, y+label_h))
        draw.text((x+10, y+4), label, fill="white", font=font(18, True))
    board.save(target, format="JPEG", quality=85, optimize=True)
    return target


def sample_sheet(video, scene, target, window=None):
    start, end = window or (0, scene["duration"])
    times = [start + (end-start)*part for part in (.025, .34, .66, .986)]
    if scene.get("review_state_midpoints"):
        # A movement can occur entirely between two of the standard cut samples.
        midpoints=[(state["start"]+state["end"])/2 for state in scene.get("states",[])
                   if start<=state["start"]<state["end"]<=end]
        times=sorted(set(times+midpoints))
    # Read presentation times from the video stream, including variable-rate and short final frames.
    data = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                                    "-show_entries", "frame=best_effort_timestamp_time", "-of", "json",
                                    str(video)], timeout=30)
    frames = [(i, float(row["best_effort_timestamp_time"])) for i, row in enumerate(json.loads(data)["frames"])
              if row.get("best_effort_timestamp_time") not in (None, "N/A")]
    if not frames:
        raise ValueError("Review video has no timestamped frames")
    origin = frames[0][1]
    frames = [(i, pts - origin) for i, pts in frames]
    selected = [min(frames, key=lambda frame: abs(frame[1] - t)) for t in times]
    indices, times = zip(*selected)
    tiles = [{"id": f"FULL {i}", "view": "full", "time_s": round(t, 4)} for i,t in enumerate(times, 1)]
    result = contact_sheet([(video, t, f"{row['id']} | {scene['scene_id']} | {t:.2f} s")
                            for row,t in zip(tiles,times)], target, frame_indices=indices,
                           tile_width=scene.get("review_tile_width", 480))
    Path(target).with_suffix(".tiles.json").write_text(json.dumps(tiles))
    return result


def full_review_sheet(overview, detail, target):
    tiles = json.loads(overview.with_suffix(".tiles.json").read_text())
    extra = json.loads(detail.with_suffix(".tiles.json").read_text())
    with Image.open(overview) as top, Image.open(detail) as bottom:
        board = Image.new("RGB", (top.width, top.height + bottom.height))
        board.paste(top)
        board.paste(bottom, (0, top.height))
        draw = ImageDraw.Draw(board)
        for i, tile in enumerate(extra):
            tile["id"] = f"DETAIL {i+1}"
            x, y = i%2 * bottom.width//2, top.height + i//2 * bottom.height//2
            draw.rectangle((x, y, x+bottom.width//2-1, y+31), fill="#080d15")
            draw.text((x+10, y+4), f"{tile['id']} | FULL | {tile['time_s']:.2f} s", fill="white", font=font(18, True))
        board.save(target, quality=90)
    target.with_suffix(".tiles.json").write_text(json.dumps(tiles + extra))
    return target


def repair_sheet(baseline, candidate, sheet, duration, target, window=None):
    """Keep the full candidate sheet and add matching crops of both attempts."""
    start, stop = window or (0., duration)
    middle = min(duration-1/30, max(0., (start+stop)/2))
    crops = [(baseline, middle, "OLD VERSION"), (candidate, middle, "CURRENT VERSION"),
             (candidate, 0., "CURRENT OPENING"),
             (candidate, max(0., duration-2/30), "CURRENT END")]
    closeups = contact_sheet([(video, t, f"{name} | {t:.2f} s") for video, t, name in crops],
                             target, crop="crop=iw*0.46:ih*0.64:iw*0.27:ih*0.18")
    with Image.open(sheet) as full, Image.open(closeups) as detail:
        board = Image.new("RGB", (full.width, full.height+detail.height))
        board.paste(full, (0, 0))
        board.paste(detail, (0, full.height))
        board.save(target, quality=85, optimize=True)
    source = Path(sheet).with_suffix(".tiles.json")
    if source.exists():
        manifest = json.loads(source.read_text()) + [
            {"id": name, "view": "crop", "version": "baseline" if name == "OLD VERSION" else "candidate",
             "time_s": round(t, 4)} for _, t, name in crops]
        Path(target).with_suffix(".tiles.json").write_text(json.dumps(manifest))
    return target


def visual_measurements(canvas, ir, video_hash):
    """Read observations bound to objects during the actual audited render."""
    raw = (canvas or {}).get("visual_samples", [])
    if not raw:
        return {}
    scopes = {e["target_id"] for e in ir.get("events", ())
              if e["type"] in {"compartment_transform", "boundary_forces"}}
    parent = {}
    layers = sorted(ir.get("compartments", ()), key=lambda row: row.get("layer_order", 0))
    if ir.get("archetype") == "nested_compartments":
        parent = {inner["id"]: outer["id"] for outer, inner in zip(layers, layers[1:])}
        scopes.update(row["id"] for row in layers)
    wanted = {0., raw[-1]["time_s"]}
    for event in [*ir.get("events", ()), *ir.get("state_trace", {}).get("segments", ())]:
        if "start_frac" not in event:
            continue
        duration = canvas["expected_duration"]
        start, stop = (event[key]*duration for key in ("start_frac", "end_frac"))
        wanted.update((start-1/30, start, (start+stop)/2, stop-1/30, stop, stop+1/30))
    selected = {min(range(len(raw)), key=lambda index: abs(raw[index]["time_s"]-time)) for time in wanted}
    arrows = {}
    for sample in raw:
        for row in sample["objects"].values():
            if row["kind"] == "force_arrow":
                arrows.setdefault(row["id"], sample["time_s"])
    rows = []
    for index in sorted(selected):
        sample = raw[index]
        shapes = {row["id"]: row["box"] for row in sample["objects"].values() if row["kind"] == "outline"}
        geometry = {}
        for name, box in shapes.items():
            if name not in scopes:
                continue
            outer = shapes.get(parent.get(name))
            geometry[name] = {"width": round(box[2]-box[0], 4), "height": round(box[3]-box[1], 4),
                              "parent_box_edge_gaps": ([round(gap, 4) for gap in
                                  (box[0]-outer[0], box[1]-outer[1], outer[2]-box[2], outer[3]-box[3])]
                                  if outer else None)}
        traces = {row["id"]: [round((box[0]+box[2])/2, 4), round((box[1]+box[3])/2, 4)]
                  for row in sample["objects"].values() if row["kind"] == "trace" for box in [row["box"]]}
        objects = sample["objects"].values()
        counts = {}
        for marker in objects:
            if marker["kind"] != "particle" or not marker.get("paint_visible"):
                continue
            a, b, c, d = marker["box"]
            containing = [key for key, (left, bottom, right, top) in shapes.items()
                          if left <= a <= c <= right and bottom <= b <= d <= top]
            smallest = min(containing, key=lambda k: (shapes[k][2]-shapes[k][0])*
                           (shapes[k][3]-shapes[k][1]), default="outside_all_boxes")
            by_box = counts.setdefault(marker["id"], {})
            by_box[smallest] = by_box.get(smallest, 0) + 1
        rows.append({"time_s": sample["time_s"], "painted_marker_counts_by_enclosing_box": counts,
                     "geometry": geometry, "trace_tip_xy": traces,
                     "reference_y": {r["id"]: round((r["box"][1]+r["box"][3])/2, 4)
                                     for r in objects if r["kind"] == "reference"},
                     "gate_opening": {r["id"]: round(r["opening"], 4) for r in objects if "opening" in r},
                     "label_boxes": {r["id"]: [round(v, 4) for v in r["box"]] for r in objects if r["kind"] == "label" and r.get("paint_visible") is not False}})
    return {"source": "render_canvas_probe", "video_sha256": video_hash,
            "region_labels": {r["id"]: r["label"] for r in layers if r.get("label")},
            "units": "Manim canvas units (box edge gaps are not stroke clearances)",
            "safe_box": canvas.get("safe_box"), "first_visible_force_s": arrows, "samples": rows,
            "label_clearance_issues": [item for item in canvas.get("issues", ())
                                       if any(word in item["type"] for word in ("text", "label", "leader"))][:8]}


def evidence_conflict(review, tiles, measured):
    """Find rejections whose cited view, time or geometry cannot support the allegation."""
    if review.get("verdict") != "REVISE" or not tiles:
        return None
    finding = review.get("visual_finding")
    if not isinstance(finding, dict):
        return "missing frame citation"
    tile = next((row for row in tiles if row["id"] == finding.get("tile_id")), None)
    t = finding.get("time_s")
    if not tile or tile["id"] in ("CROP BEFORE", "OLD VERSION") or type(t) not in (float, int) or abs(t - tile["time_s"]) > .04:
        return "invalid candidate frame or timestamp"
    kind, obj = finding.get("kind"), finding.get("object")
    if kind not in ("frame_edge", "reference_timing", "other") or not isinstance(obj, str) or not obj.strip():
        return "missing object or observation type"
    if kind == "frame_edge" and tile["view"] != "full":
        return "frame edge reported from crop"
    samples = measured.get("samples") or []
    sample = min(samples, key=lambda r: abs(r["time_s"] - t)) if samples else {}
    if abs(sample.get("time_s", -10)-t) > .06:
        return None
    if kind == "reference_timing":
        ref = finding.get("reference_id")
        if any(row.get("id") == ref and row.get("kind") in {"contact", "separation"}
               for row in measured.get("relationships", [])):
            return "Contour citation requires painted gap and penetration in pixels; reference_y is a different measurement"
        observed = sample.get("reference_y", {}).get(ref) if isinstance(ref, str) else None
        cited = finding.get("reference_y")
        if observed is not None and (type(cited) not in (int, float) or abs(observed-cited) > .02):
            return "reference coordinate conflicts with render probe"
    if kind == "frame_edge":
        box = sample.get("label_boxes", {}).get(obj)
        safe = measured.get("safe_box")
        if box and safe and all((box[0] > safe[0], box[1] > safe[1], box[2] < safe[2], box[3] < safe[3])):
            return "edge allegation conflicts with measured label bounds"
    return None


def review_seconds(value,duration):
    """Translate registered timing fields, preserving coordinates and measured values."""
    if isinstance(value,list):
        return [review_seconds(row,duration) for row in value]
    if not isinstance(value,dict):
        return value
    fields={"start":"start_s","start_frac":"start_s","stop":"end_s","end_frac":"end_s"}
    result={}
    for key,item in value.items():
        if key in fields and type(item) in (float,int):
            result[fields[key]]=round(item*duration,3)
        else:
            result[key]=review_seconds(item,duration)
    return result


FIXED_LAYOUT_SCOPE = "fixed_leader_or_slot_aesthetics"


def normalize_fixed_layout_review(review, l0, target_ids):
    """Preserve all blockers unless L0 and explicit finding scopes establish a cosmetic-only review."""
    if (review.get("verdict") != "REVISE" or review.get("defect_category") != "LAYOUT"
            or review.get("morphology_pass") is not True or review.get("mechanism_pass") is not True
            or l0.get("passed") is not True or l0.get("overlap_count") != 0 or l0.get("out_of_bounds_count") != 0
            or review.get("evidence_conflict") or review.get("evidence_issue")
            or review.get("review_key_normalization", {}).get("conflicts")):
        return review
    findings = review.get("findings")
    if not isinstance(findings, list) or not all(isinstance(item, dict) for item in findings):
        return review
    blockers = [item for item in findings if item.get("blocking") is True]
    if not blockers:
        return review
    for item in blockers:
        targets = item.get("target_ids")
        if (item.get("layout_scope") != FIXED_LAYOUT_SCOPE or not isinstance(targets, list) or not targets
                or not all(isinstance(target, str) and target in target_ids for target in targets)):
            return review
    return review | {
        "verdict": "PASS", "reported_verdict": review["verdict"],
        "defect_category": None, "actionable_fix": "", "visual_clarity_pass": True,
        "checks": (review.get("checks") or {}) | {"visual_clarity_pass": True, "visual_layout": True, "evidence": True},
        "findings": [item | {"blocking": False, "reported_blocking": True}
                     if item.get("blocking") is True else item for item in findings],
    }


def critic(models, scene, facts, sheet, video, purpose="l1_review", supplement=None, *, references=(),
           measurements=None):
    diagram = scene.get("modality_route") == DIAGRAM
    clarity_rules = (
        "Central Manim entity labels and a small legend are allowed and required where appropriate. "
        "Reject stick figures, detached geometric blocks, or stylized inserts used to represent natural "
        "macro organism or organ deformation. This fails morphology_pass and visual_clarity_pass. "
        "During motion, required attached parts must stay connected and nested boundaries and their "
        "interiors must deform coherently. Floating detached parts or implausible collapse fail both "
        "checks and require a REVISE verdict. Preserve scientifically intended separation when the "
        "frozen facts and scene contract require it. "
        "Require a short identity or condition label for each distinct comparison container, reference outline, or auxiliary comparison group. Fail visual_clarity_pass for an unlabeled comparison. Check clear spatial reference: each label sits beside, inside or is linked by a short leader "
        "to its exact target. Fail readability or visual_clarity_pass if lettering is obscured, "
        "arrows or other graphics cross it, color/shape identity changes erroneously, anatomy is "
        "ambiguous, or any numeric axis or rate is invented. The main entities must appear in the "
        "opening tile around 0.15s. For every sampled timestamp, compare the observable state, "
        "in-canvas state labels and outer condition/subtitle tracks to the state time anchors. "
        "A stale or early label fails visual_clarity_pass and state/mechanism mismatch fails "
        "mechanism_pass. Name the timestamp and exact timeline correction."
        if diagram else (
            "The central Wan visual must have no embedded text. When the contract requires boundary "
            "separation, detachment or outward contact, track the actual boundary relative to the enclosing "
            "frame over time. If only an internal feature changes size and the required boundary stays fixed, "
            "set mechanism_pass = false and specify the required relative boundary motion."
        )
    )
    if diagram and references:
        clarity_rules += (" Compare each principal subject with the reference image. Mentally hide the labels. "
                          "Identify its distinguishing silhouette or landmarks and the neighboring structures. "
                          "If interchangeable geometric blocks or an obscured outline prevent recognition "
                          "at this viewpoint, fail morphology_pass and identify the frame and subject.")
    if diagram:
        clarity_rules += (
            "\nMandatory annotation checklist at opening, middle and final samples: "
            "reject any particle shape or arrow touching, obscuring or resting on a label letter; "
            "reject dangling leaders pointing into empty background, leaders crossing the main drawing "
            "or non-target particles, and intersecting leaders; reject premature result labels that "
            "contradict the topology actually visible in that frame. For any checklist failure return "
            "visual_clarity_pass: false, verdict: REVISE, defect_category: LAYOUT. "
            "Name the exact label and timestamp."
        )
    context = scene_context(scene, facts)
    if not diagram and context.get("visual_scale") == MICRO:
        clarity_rules += "\n" + MICRO_GUIDANCE
    final_visual_flag = "visual_clarity_pass" if diagram else "no_embedded_text_pass"
    layered = layout() != "original"
    data = {}

    def attach(field, value, *, ascii_only=False):
        if layered:
            data[field] = value
            return f"(see input field {field})"
        return json.dumps(value, ensure_ascii=ascii_only)

    prompt = """Inspect four chronological timestamps from this actual composed scene.
The controlled title and bottom subtitle tracks and the grid timestamp strips are
allowed. Require the observable
action, with visually distinct initial and end states. Do not credit captions,
camera zoom, arrows or generic particles alone as a biological mechanism.
When the contract specifies translocation, verify that the visible subject or
particles actually cross the declared boundary or traverse the declared route.
Keep the ongoing containment or attachment relationship and terminal shape accountable
at the measured time points. Check morphology and persistent identity only against this shot's observable_contract
and its scoped entity_style_guide. Never require structures assigned to a different shot.
An abstract comparison may depict compartments without drawing a complete organism or cell.
Return one JSON object with these exact keys and no renamed or prefixed keys:
{morphology_pass:bool,mechanism_pass:bool,VISUAL_FLAG:bool,
verdict:PASS|REVISE|UNCERTAIN,defect_category:LAYOUT|CODE|MORPHOLOGY|MOTION|EVIDENCE|null,
actionable_fix:string,time_range:[relative start,relative end],
visual_finding:null|{tile_id:string,time_s:number,object:string,kind:frame_edge|reference_timing|other,
reference_id:string|null,reference_y:number|null},evidence_issue:null|{claim_id:string,problem:string}}.
EVIDENCE is reserved for a specific frozen claim that is scientifically wrong
or unsupported by its cited source. Supply that claim ID and a concrete evidence
problem. If motion, particle flow, arrows, geometry, labels or timing differ
from the intended contract, report MOTION, MORPHOLOGY or LAYOUT. A missing or
incorrect depiction is a visual defect.
For a revision, identify the observed state of the named object, the expected state at the
same time and the smallest change whose success can be verified in a new render.
Assess only the scene's frozen claims. Require causal conditions to be visible before function where declared.
When observable_contract.transition.cue is declared, the compositor adds it for up to two seconds at the
handoff state onset. The opening shot uses the second state if present. A cue already at the start of
the condition label is displayed once as part of that label. The brief system cue can end while the
condition label continues in the same state.
A caption or condition label must match the current biological state, and stale state labels fail.
For a quantitative diagram, also check that
visual encodings do not imply invented measurements. For uncertainty use a local time range.
""".replace("VISUAL_FLAG", final_visual_flag) + clarity_rules + "\nContext: " + attach("context", context | {"supplemental_evidence": supplement})
    if references or getattr(references, "assignments", None):
        from ..retrieval.textbook_figures import reference_guidance, reference_rules

        if layered:
            data["source_assignments"] = getattr(references, "assignments", [])
            prompt += "\n" + reference_rules(references)
        else:
            prompt += "\n" + reference_guidance(references)
    if measurements:
        # Annotate the measured geometry with its physical units and independent
        # painted-edge evidence, preserving the observations the critic may dispute.
        measurements = json.loads(json.dumps(measurements))
        for version in measurements.values():
            if not isinstance(version, dict):
                continue
            samples = version.get("samples", [])
            duration = max((s["time_s"] for s in samples), default=0)
            for row in version.get("relationships", []):
                if row.get("kind") not in {"contact", "separation"} or row.get("status") not in {"PASS", "FAIL"}:
                    continue
                for sample in samples:
                    if row["start_frac"]*duration <= sample["time_s"] <= row["end_frac"]*duration:
                        entry = sample.get("geometry", {}).get(row["entities"][0], {})
                        if "parent_box_edge_gaps" in entry:
                            entry["centerline_box_gaps_scene_units"] = entry.pop("parent_box_edge_gaps")
                        entry["painted_contour_report_id"] = row["id"]
        prompt += ("\nCanvas y increases upwards. Read a label by its leader endpoint. Stable identity "
                   "labels may be introduced in sequence unless the plan explicitly requires simultaneous "
                   "display at opening. Compare each frame with its own timestamp. ")
        prompt += ("\nRender observations. Use timestamps and relative changes together with the full video "
                   "tiles. Box gaps measure bounding geometry and do not prove contact. "
                   "Use relationships for independently measured painted contour contact/separation; do not infer "
                   "contact from centerline box gaps. A measured pass does not certify readability or timing outside "
                   "the sampled window. Empty or absent observations are unmeasured. "
                   + attach("measurements", review_seconds(measurements,scene["duration"])))
    prompt += """
Inspect morphology, temporal mechanism and cause, annotations, captions and layout in one pass.
Include findings:[{issue:string,status:open|persistent|introduced|resolved|uncertain,
blocking:bool,evidence:string,fix:string}]. Report every distinct supported defect, cite candidate
frames or measurements, and give a local fix for each open defect. Check each prior issue if supplied.
Use introduced only with comparable earlier evidence. A persistent or introduced blocking issue
requires REVISE. A missing comparison is uncertain. Primary visual_finding is still required for REVISE."""
    if (Path(video).parent / "object_registry.json").exists():
        registry = json.loads((Path(video).parent / "object_registry.json").read_text())
        route = Path(video).parent / "diagram_pipeline.json"
        prompt += "\nUse target_ids from the compiled objects and events: " + attach("registry", {"archetype":json.loads(route.read_text()).get("pipeline") if route.exists() else None, **review_seconds({k:registry.get(k,[]) for k in ("objects","events")},scene["duration"])}, ascii_only=True)
        prompt += (" For rigid subjects, pose, facing, minor leaf shape and shared colors for equivalent edges "
                   "are WARNING only when the teaching relationship remains clear. Set blocking=false. "
                   "Pass if only warnings remain. Unrecognizable subjects, stray background strokes, reversed "
                   "direction, timing errors, missing or clipped text and science errors are blocking. "
                   "Identify the entity_id for every blocking sprite defect.")
    manifest = Path(sheet).with_suffix(".tiles.json")
    tiles = json.loads(manifest.read_text()) if manifest.is_file() else []
    if tiles:
        prompt += ("\nFor each REVISE give the primary visual_finding:{tile_id,time_s,object,kind,"
                   "reference_id,reference_y}. kind is frame_edge, reference_timing, or other. "
                   "Use full candidate frames for layout. Crops show detail only. Use measured reference_y "
                   "and gate_opening at matching times, never estimate reference coordinates from tile pixels. "
                   "Candidate temporal order is defined by the timestamp on each tile. Inspect the opening and final FULL tiles independently. OLD and CURRENT crops compare versions at the same time. "
                   "Judge temporal changes only across candidate frames in timestamp order. "
                   "If the crucial time is between tiles request UNCERTAIN with time_range. "
                   "Distinguish measured geometry from perceptual legibility. Tiles: " + attach("tiles", tiles, ascii_only=True))
    if supplement and supplement.get("visual_conventions"):
        prompt += "\nRegistered visual conventions are binding for schematic abstraction. Never mark a finding blocking or set morphology_pass=false for omitting a layer explicitly excluded by the selected convention. Judge identity, anchors, motion and timing of the supported layers. Check actual execution, timing, readability and scientific accuracy independently."
    if (supplement or {}).get("compiler_layout") is not None:
        prompt += (
            "\nThe compiler fixes canvas slots and leader paths. The producer cannot change these coordinates. "
            "With L0 layout checks clear, crossing a border or preferring a different fixed slot is advisory. "
            "Actual overlap, clipping, an absent or mistimed label, and a semantically wrong target remain blocking. "
            f"Use layout_scope={FIXED_LAYOUT_SCOPE} only for cosmetic fixed positions or paths, "
            "with target_ids from compiler_layout. For other findings omit layout_scope."
        )
    prompt += "\nRespond with one full JSON review object including verdict, morphology_pass, mechanism_pass, " + final_visual_flag + ", actionable_fix and findings. Put target_ids inside findings only."
    options = {"references": references} if references else {}
    if layered:
        options["system_prompt"] = policy("review") + "\n" + prompt
        prompt = json.dumps(data, ensure_ascii=False)
    result = models.vision(purpose, prompt, sheet, scene["scene_id"], **options)
    required_fields = ("morphology_pass", "mechanism_pass", final_visual_flag)
    normalized, conflicts = {}, []
    for key in required_fields:
        alias = "return_" + key
        if alias not in result:
            continue
        if key not in result:
            result = result | {key: result[alias]}
            normalized[alias] = key
        elif type(result[key]) is not type(result[alias]) or result[key] != result[alias]:
            conflicts.append(key)
    flags = {key: result.get(key) for key in required_fields}
    verdict = result.get("verdict")
    if (conflicts or verdict not in {"PASS", "REVISE", "UNCERTAIN"}
        or any(type(v) is not bool for v in flags.values())):
        verdict = "UNCERTAIN"
    elif verdict == "PASS" and not all(flags.values()):
        verdict = "REVISE"
    findings = result.get("findings")
    if isinstance(findings, list):
        # Version attribution requires an actual baseline image, not a prior verdict alone.
        if not any(tile.get("version") == "baseline" or tile.get("id") == "OLD VERSION" for tile in tiles):
            findings = [item | {"status": "open", "reported_status": item["status"]}
                        if isinstance(item, dict) and item.get("status") in ("persistent", "introduced")
                        else item for item in findings]
            result = result | {"findings": findings}
        active = [item for item in findings if isinstance(item, dict) and item.get("blocking") is True
                  and item.get("status") in ("open", "persistent", "introduced")]
        if active:
            verdict = "REVISE"
            fixes = [item["fix"] for item in active if isinstance(item.get("fix"), str) and item["fix"].strip()]
            if fixes:
                result = result | {"actionable_fix": " ".join(dict.fromkeys([result.get("actionable_fix") or "", *fixes])).strip()}
        elif verdict == "PASS" and any(isinstance(item, dict) and item.get("blocking") is True
                                       and item.get("status") == "uncertain" for item in findings):
            verdict = "UNCERTAIN"
    category = result.get("defect_category")
    evidence_issue = result.get("evidence_issue")
    claim_ids = {claim["id"] for claim in context["claims"]}
    evidence_verified = (
        isinstance(evidence_issue, dict) and isinstance(evidence_issue.get("claim_id"), str)
        and evidence_issue["claim_id"] in claim_ids
        and isinstance(evidence_issue.get("problem"), str) and bool(evidence_issue["problem"].strip())
    )
    if verdict != "PASS" and category == "EVIDENCE" and not evidence_verified:
        category = ("MORPHOLOGY" if flags["morphology_pass"] is False else
                    "LAYOUT" if flags[final_visual_flag] is False else "MOTION")
    if verdict != "PASS" and category not in CATEGORIES:
        category = "MORPHOLOGY" if flags["morphology_pass"] is False else "MOTION"
    if diagram and flags.get("visual_clarity_pass") is False:
        category = "MORPHOLOGY" if flags["morphology_pass"] is False else "LAYOUT"
    flags["evidence"] = True if verdict == "PASS" else False if category == "EVIDENCE" else None
    flags["visual_layout"] = True if verdict == "PASS" else False if category == "LAYOUT" else None
    conflict = evidence_conflict(result | {"verdict": verdict}, tiles, (measurements or {}).get("candidate") or {})
    return result | {"evidence_conflict": conflict, "tiles": tiles, "textbook_reference_sha256": [digest(path) for path in references], "verdict": verdict, "defect_category": category,
                     "review_key_normalization": {"aliases": normalized, "conflicts": conflicts,
                                                  "reported_category": result.get("defect_category")},
                     "checks": flags, "video_sha256": digest(video),
                     "fact_sheet_sha256": digest(facts), "contact_sheet": Path(sheet).name}

