"""Verify the visible evidence on both sides of each cut in the encoded movie."""
import json
import subprocess

from PIL import Image, ImageDraw

from ..rendering.overlay_composer import ffmpeg, font
from ..state import digest
from .artifacts import load, save

DIMENSIONS = ("distribution", "structure", "indicator", "transition_cue")
TRANSITIONS = {"condition_change", "view_change", "replay", "time_jump"}


def transition_problem(value):
    if not isinstance(value, dict) or value.get("kind") not in TRANSITIONS:
        return "declare a condition_change, view_change, replay or time_jump"
    if "changed_population_ids" in value:
        changed = value["changed_population_ids"]
        if (value["kind"] != "condition_change" or not isinstance(changed, list)
                or any(not isinstance(key, str) or not key.strip() for key in changed)):
            return "changed_population_ids requires a list of entity IDs on a condition change"
    for field in ("allowed_change", "cue"):
        if not isinstance(value.get(field), str) or not value[field].strip():
            return f"transition.{field} requires visible, specific text"
    if len(value["cue"]) > 60:
        return "use a transition cue of at most 60 characters"


def frame_count(path):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)], timeout=120)
    count = int(result.strip())
    if count <= 0:
        raise ValueError("No decoded frames")
    return count


def cut_context(scene, side):
    contract = scene.get("observable_contract", {})
    context = {"scene": scene["scene_id"], "title": scene.get("title"),
               "state": contract.get("initial_state" if side == "opening" else "end_state"),
               "entities": contract.get("entity_states", {}), "scale": scene.get("visual_scale")}
    if side == "opening":
        context.update(initial_state=contract.get("initial_state"), visible_action=contract.get("visible_action"),
                       states=[{key: row[key] for key in ("start", "end", "visual_state") if key in row}
                               for row in scene.get("states", [])])
    return context


def _check_statuses(review):
    checks = review.get("checks") if isinstance(review, dict) else None
    if not isinstance(checks, dict):
        return None
    statuses = []
    for name in DIMENSIONS:
        item = checks.get(name)
        if not isinstance(item, dict) or item.get("status") not in ("PASS", "FAIL", "ABSENT", "UNCERTAIN"):
            return None
        if not all(isinstance(item.get(k), str) and item[k].strip() for k in ("before", "after")):
            return None
        statuses.append(item["status"])
    return statuses


def verdict(review):
    statuses = _check_statuses(review)
    if statuses is None:
        return "UNMEASURED"
    if "FAIL" in statuses:
        return "REVISE" if isinstance(review.get("fix"), str) and review["fix"].strip() else "UNMEASURED"
    if "UNCERTAIN" in statuses or all(s == "ABSENT" for s in statuses):
        return "UNMEASURED"
    return "PASS"


def observed_indicator(candidate, root, opening):
    raw = candidate.get("raw")
    if not raw:
        return None
    samples = load((root / raw).parent / "render_canvas_l0.json", {}).get("visual_samples", [])
    if not samples:
        return None
    sample = samples[0 if opening else -1]
    marker = sample["objects"].get("indicator_marker", {})
    if marker.get("kind") == "trace" and marker.get("box"):
        _, bottom, _, top = marker["box"]
        return {"id": marker["id"], "y": (top+bottom)/2, "height": top-bottom,
                "time_s": sample["time_s"]}


def cut_board(images, path, frames):
    tags = []
    panels = []
    for image, role, index in zip(images, ("BEFORE", "AFTER"), frames):
        with Image.open(image) as source:
            panels.append(source.convert("RGB"))
        tags.append(f"{role}-{index}-{digest(image)[:5]}")
    width, height = panels[0].size
    board = Image.new("RGB", (2*width, height+48), "#162234")
    draw = ImageDraw.Draw(board)
    for column, (panel, tag) in enumerate(zip(panels, tags)):
        board.paste(panel, (column*width, 48))
        draw.text((column*width+4, 6), tag, fill="white", font=font(24))
    board.save(path)
    return tags


def _review_cut(models, prompt, board, tags, references):
    for attempt in range(3):
        instruction = prompt
        if attempt:
            instruction += (
                f"\nFormat retry {attempt}. Return only the complete JSON cut review: "
                "{frame_tags:[leftTag,rightTag],checks:{distribution,structure,indicator,transition_cue},fix:string}. "
                "Each check requires status, before and after. Include a concrete fix for any FAIL. "
                "Transcribe the two tags in image order and reassess the same cut."
            )
        try:
            review = models.vision("cut_continuity", instruction, board, None, references=references)
            if not isinstance(review, dict) or review.get("frame_tags") != tags:
                raise ValueError("Evidence order not verified")
            statuses = _check_statuses(review)
            if statuses is None or ("FAIL" in statuses and verdict(review) == "UNMEASURED"):
                raise ValueError("Incomplete structured cut review")
            return review
        except ValueError:
            if attempt == 2:
                raise


def review_cuts(movie, scenes, clips, folder, models, *, indicators=None):
    folder.mkdir(parents=True, exist_ok=True)
    report = {"movie_sha256": digest(movie), "cuts": [], "passed": False}
    try:
        counts = [frame_count(clip) for clip in clips]
        if len(counts) != len(scenes) or sum(counts) != frame_count(movie):
            raise ValueError("Encoded frame counts do not match the assembled scenes")
        boundary = 0
        for index, (left, right) in enumerate(zip(scenes, scenes[1:])):
            boundary += counts[index]
            ids = [left["scene_id"], right["scene_id"]]
            row = {"scenes": ids, "frames": [boundary-1, boundary], "status": "UNMEASURED"}
            report["cuts"].append(row)
            try:
                images = []
                for n in row["frames"]:
                    path = folder / f"frame_{n:06}.png"
                    ffmpeg("-y", "-i", movie, "-vf", f"select=eq(n\\,{n})", "-frames:v", 1,
                           "-threads", 1, path)
                    images.append(path)
                row["evidence"] = [{"file": p.name, "sha256": digest(p)} for p in images]
                transition = right.get("observable_contract", {}).get("transition")
                context = {"end": cut_context(left, "end"), "opening": cut_context(right, "opening"),
                           "allowed_transition": transition}
                markers = (indicators[index][1], indicators[index+1][0]) if indicators else (None, None)
                comparable = all(markers) and markers[0]["id"] == markers[1]["id"]
                if comparable:
                    context["observed_indicator"] = {"end": markers[0], "opening": markers[1],
                        "coordinates": "Same fixed vertical instrument, up is increasing, scene units."}
                row["context"] = context
                prompt = """Audit this single cut in a science lesson. Compare the outgoing final frame to the incoming opening frame. Read each picture independently. Text below states intentions only.
Compare distribution (which marker shapes/colors are in which regions), structure (position,
identity, pose and opening), indicator (marker vs reference level), and transition_cue.
For each dimension describe concrete BEFORE and AFTER image observations. Distinguish these legal modes:
A. Seamless continuous cut. If AFTER preserves BEFORE's geometry and distribution, compare it with the
incoming initial_state, then check the later FULL samples against visible_action and its stated time windows.
When the declared transition plays out smoothly inside the incoming shot and completes as scheduled,
structure and transition_cue must both be PASS. At the cut itself the inherited pose is correct.
Never demand an instant completion in the first frame or call the shared boundary pose a freeze or reset.
If later evidence is unreadable, use UNCERTAIN instead of inferring a freeze from the boundary alone.
B. Explicit cut-boundary jump. Only if AFTER changes abruptly from BEFORE, compare the affected properties
against the declared transition and look for a visible cue that explains the jump. An unexplained backward
state change or structural reset at the cut must be FAIL, including restored connections or an earlier pose
that contradicts established progress. A later action cannot excuse an illegal jump.
Changing titles alone does not explain a reset. Ordinary motion, reframing or an entity outside
the new field of view is not itself a reset. For a declared change of viewpoint, identify the
overlapping visible region of the two pictures. A structure or contents outside the OLD field of
view may be revealed in the new view; their earlier absence from the camera frame supplies no
measurement of their earlier biological state. Compare counts or concentrations only within
homologous visible regions at comparable scale. Still reject a reset or a reversed gradient
within those comparable regions, an unsupported jump, or a missing cue for a jump. For a continuous cut
with no declared change, transition_cue may PASS with observations. Use ABSENT only if the dimension is visibly
inapplicable, UNCERTAIN for unreadable evidence. Return JSON {frame_tags:[leftTag,rightTag],checks:{distribution,structure,
indicator,transition_cue},fix:string}. Each check is {status:PASS|FAIL|UNCERTAIN|ABSENT,
before:string,after:string}. If a defect exists give the specific object, state and correction
needed in the incoming scene. Context: """ + json.dumps(context, ensure_ascii=False)
                board = folder / f"cut_{boundary:06}.png"
                tags = cut_board(images, board, row["frames"])
                row["ordered_board"] = {"file": board.name, "sha256": digest(board), "tags": tags}
                prompt += ("\nOne side-by-side evidence board. LEFT = outgoing BEFORE. RIGHT = incoming AFTER. "
                           "Read the full tags printed above the pictures. Return frame_tags:[leftTag,rightTag]. "
                           "Write all before observations about LEFT and after observations about RIGHT. "
                           "Use the printed scene titles to anchor observations. Treat labels as annotations "
                           "and instruments as instruments. Use the actual direction left to right for the fix.")
                references = ()
                registered = (clips[index+1].parent / "object_registry.json").is_file()
                if registered or (right.get("modality_route") == "PROGRAMMATIC_DIAGRAM" and right.get("duration")):
                    from ..agents.reviewer import sample_sheet
                    progression = folder / f"incoming_{boundary:06}.jpg"
                    sample_sheet(clips[index+1], right | {"review_state_midpoints":True}, progression)
                    references = (progression,)
                    prompt += (" The second board contains chronological samples from the incoming clip. "
                               "Separate persistent subjects from time-varying annotations. Check whether a "
                               "disappearing annotation is explained by the visible new lesson cue and its "
                               "subsequent progression. A reset of an unexplained physical state still fails. "
                               "Cite the exact adjacent frames for a discontinuity. For Mode A, cite later FULL "
                               "samples and their times as evidence of the scheduled evolution. Use the boundary "
                               "frames for inheritance and the later frames for change inside the shot.")
                review = _review_cut(models, prompt, board, tags, references)
                row.update(review=review, status=verdict(review))
                if comparable and transition is None and abs(markers[0]["y"]-markers[1]["y"]) > max(
                        m["height"] for m in markers):
                    row["indicator_reset"] = {"before": markers[0], "after": markers[1],
                        "fix": "Continue this indicator at its previous measured height in the opening frame."}
                    row["status"] = "REVISE"
                if transition is not None and (transition_problem(transition) or
                        row["status"] == "PASS" and review["checks"]["transition_cue"]["status"] != "PASS"):
                    row["status"] = "UNMEASURED"
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {str(error)[:600]}"
        report["passed"] = all(row["status"] == "PASS" for row in report["cuts"])
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {str(error)[:600]}"
    save(folder / "report.json", report)
    return report
