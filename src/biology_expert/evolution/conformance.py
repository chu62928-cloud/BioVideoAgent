"""Trusted conformance checks run inside the renderer sandbox against encoded video."""
from copy import deepcopy
from time import monotonic
from traceback import format_exc

from ..rendering.overlay_composer import FPS, STAGE_HEIGHT, TITLE_HEIGHT, WIDTH, OverlayComposer, encode_args, ffmpeg
from ..parametric_scene import RasterScene, Samples
from ..agents.reviewer import l0_check
from .sdk_reference import sdk_error_hint
from .behavior_profiles import SEPARATION_CHECKS, SEPARATION_PROBES, behavior_profile, profile_checks
from .separation_checks import (
    full_span_separation_check, independent_attachment_check, sequence_times, sequence_window_checks,
)
from .behavior_checks import (
    BEHAVIOR_CHECKS, LEGACY_BEHAVIOR_CHECKS, DELAYED_PROBE, DELAYED_TIMES, PROBE_NAMES, TIMES, build_stage_roi_mask, counterfactual_control,
    compare_single_changes, connector_integrity, measure, midstate_hold, multi_frame_disjoint_groups,
    LOCAL_OUTPUT_CHECK, delayed_onset_gating, local_output_confinement, read_probe,
    single_side_exclusivity, substate_absence,
)

CHECKS = ("contract", "positive", "frozen", "reversed", "blank")
DURATION = 6
ALL_CHECKS = CHECKS + BEHAVIOR_CHECKS + tuple(key for key in SEPARATION_CHECKS if key not in BEHAVIOR_CHECKS)


def require_audit(report):
    if not isinstance(report, dict) or type(report.get("passed")) is not bool or not isinstance(
            report.get("events"), list) or not report["events"] or not all(
                isinstance(event, dict) and isinstance(event.get("id"), str)
                and type(event.get("passed")) is bool for event in report["events"]):
        raise ValueError("audit must report a boolean passed and nonempty events with id and boolean passed")
    return report


def conformance_passed(report, *, require_behavior=False, capabilities=()):
    checks = report.get("checks")
    if report.get("passed") is not True or not isinstance(checks, dict):
        return False
    local = set(CHECKS + BEHAVIOR_CHECKS)
    separation = set(CHECKS + SEPARATION_CHECKS)
    if capabilities:
        allowed = (set(CHECKS + profile_checks(behavior_profile(capabilities))),)
    elif require_behavior:
        allowed = (local, separation)
    else:
        allowed = (set(CHECKS), set(CHECKS + LEGACY_BEHAVIOR_CHECKS), set(CHECKS + BEHAVIOR_CHECKS[:-2]),
                   local - {LOCAL_OUTPUT_CHECK}, local - {"delayed_onset_gating"}, local, separation)
    return checks.keys() in allowed and all(isinstance(row, dict) and row.get("passed") is True for row in checks.values())


def _run_check(name, check, *, diagnose=False):
    started = monotonic()
    row = {"check": ALL_CHECKS.index(name) + 1, "passed": False, "error": None, "audit_events": []}
    try:
        check(row)
        row["passed"] = True
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}", traceback=format_exc(limit=7)[-4500:])
        if diagnose and (hint := sdk_error_hint(exc)):
            row["sdk_hint"] = hint
            row["error"] += " " + hint
    row["elapsed_s"] = round(monotonic() - started, 3)
    return row


def _skipped(name, prerequisite):
    return {"check": ALL_CHECKS.index(name) + 1, "passed": False, "error": f"Prerequisite {prerequisite} failed",
            "audit_events": [], "elapsed_s": 0, "skipped": True}


def validated_primitive_ir(candidate, ir, *, labels_required=False):
    """Restore the verified envelope for persisted IR and compiler inputs."""
    validated = candidate.validate(ir, labels_required=labels_required)
    if callable(getattr(candidate, "validate_payload", None)):
        return validated | {"archetype": candidate.NAME}
    return validated


def fast_contract_and_dry_run(candidate, root, ctx, example_spec=None):
    """Stage A runs the actual compiler and two endpoint frames without encoding video."""
    prepared = None

    def contract(row):
        nonlocal prepared
        example = candidate.EXAMPLE_SPEC if example_spec is None else example_spec
        ir = validated_primitive_ir(candidate, deepcopy(example), labels_required=True)
        if not isinstance(ir, dict) or ir.get("archetype") != candidate.NAME:
            raise ValueError("validate must return the normalized example with its archetype")
        labels = [event["text"] for event in ir.get("label_events", [])]
        if not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError("Example needs nonempty label_events for conformance")
        row["valid_example"] = True
        if callable(getattr(candidate, "validate_payload", None)):
            try:
                candidate.validate(deepcopy(example) | {"archetype": ""})
            except ValueError:
                row["wrong_archetype_rejected"] = True
            else:
                raise ValueError("validate must reject a mismatched archetype")
        try:
            candidate.validate({})
        except ValueError:
            row["empty_rejected"] = True
        else:
            raise ValueError("validate({}) must raise ValueError")

        scene = dict(scene_id="scene_01", duration=DURATION, title="Conformance Test",
                     archetype=candidate.NAME, diagram_labels=labels,
                     states=[dict(state_id="start", start=0, end=3, condition_label="Starting state"),
                             dict(state_id="end", start=3, end=6, condition_label="Ending state")],
                     captions=[dict(start=0, end=3, text="Follow the initial change."),
                               dict(start=3, end=6, text="Compare the resulting position.")])
        renderer = candidate.compile_ir(ir, scene, root, ctx)
        if type(renderer) is not RasterScene:
            raise ValueError("Use compile_scene to construct the raster renderer")
        row["dry_run_frames"] = []
        probe = RasterScene(renderer.frame, deepcopy(renderer.registry))
        for t in (0.0, 1.0):
            probe.image(t)
            row["dry_run_frames"].append(t)
        prepared = scene, renderer

    return _run_check("contract", contract, diagnose=True), prepared


def full_video_conformance(candidate, root, prepared):
    """Stage B verifies the encoded example and all three perturbations."""
    scene, renderer = prepared
    evidence = {}

    def positive(row):
        raw = renderer.render(root)
        movie, layout = OverlayComposer().compose(scene | {"measured_diagram": True, "flow_layout": True},
                                                  raw, DURATION, root)
        if movie is None:
            row["layout"] = layout
            raise ValueError("Positive fixture failed overlay layout")
        positive_video = root / "positive.mp4"
        movie.rename(positive_video)

        def audit(video, registry):
            report = require_audit(candidate.audit(video, deepcopy(registry)))
            row["audit_events"] = report["events"]
            row["audit_passed"] = report["passed"]
            return report

        check = l0_check(positive_video, raw, DURATION, layout, registered_audit=audit)
        row["l0"] = check
        if not check["passed"] or row.get("audit_passed") is not True:
            raise ValueError(f"Positive L0 or plugin audit failed: {check['checks']}; {check['error']}")
        samples = Samples(positive_video)
        try:
            row["label_checks"] = samples.labels(renderer.registry)
            if len(row["label_checks"]) != len(scene["diagram_labels"]) or not all(
                    event["passed"] for event in row["label_checks"]):
                raise ValueError("The example labels must be visible at the declared onsets")
            if samples.count != FPS * DURATION:
                raise ValueError(f"Expected {FPS * DURATION} frames, decoded {samples.count}")
            evidence.update(video=positive_video, frames=samples.count, registry=renderer.registry)
        finally:
            samples.cap.release()

    def negative(name, filter_chain, row):
        target = root / (name + ".mp4")
        ffmpeg("-y", "-filter_threads", 1, "-threads", 1, "-i", evidence["video"], "-vf", filter_chain,
               "-frames:v", evidence["frames"], *encode_args(), target)
        samples = Samples(target)
        try:
            if samples.count != evidence["frames"]:
                raise ValueError(f"Perturbation changed the frame count to {samples.count}")
            samples.frame(0)
            samples.frame(1)
        finally:
            samples.cap.release()
        report = require_audit(candidate.audit(target, deepcopy(evidence["registry"])))
        row.update(audit_passed=report["passed"], audit_events=report["events"])
        if report["passed"] is not False:
            raise ValueError(f"Plugin audit accepted the {name} perturbation")

    results = {"positive": _run_check("positive", positive)}
    if "video" in evidence:
        results["frozen"] = _run_check("frozen", lambda row: negative(
            "frozen", f"trim=end_frame=1,tpad=stop_mode=clone:stop={evidence['frames']-1}", row))
        results["reversed"] = _run_check("reversed", lambda row: negative("reversed", "reverse", row))
        results["blank"] = _run_check("blank", lambda row: negative(
            "blank", f"drawbox=x=0:y={TITLE_HEIGHT}:w={WIDTH}:h={STAGE_HEIGHT}:color=black:t=fill", row))
    else:
        results.update({name: _skipped(name, "positive") for name in CHECKS[2:]})
    return results


def verify_probe_behavior(candidate, root, ctx, scene, probes):
    profile = behavior_profile(candidate.CAPABILITIES)
    products = probes["product_color"]
    references = probes["reference_colors"]
    counts = probes["disjoint_color_counts"]
    connector = probes.get("connector_color")
    attachment = probes.get("attachment_color")
    palette = tuple(color for color in (products, *references, connector, attachment) if color)
    frames, audits, failures, timings = {}, {}, {}, {}

    def render_probe(name, spec, times=TIMES):
        started = monotonic()
        try:
            labels = [e["text"] for e in spec.get("label_events", [])]
            probe_scene = scene | {"title": "Behavior probe", "diagram_labels": labels, "duration": 3}
            folder = root/"behavior_probes"/name
            folder.mkdir(parents=True)
            payload = validated_primitive_ir(candidate, deepcopy(spec), labels_required=bool(labels))
            renderer = candidate.compile_ir(payload, probe_scene, folder, ctx)
            if type(renderer) is not RasterScene:
                raise ValueError("Use compile_scene to construct probe renderers")
            video = renderer.render(folder)
            video = video.rename(folder/"scene.mp4")
            frames[name] = read_probe(video, renderer.registry, palette, times=times)
            audit = require_audit(candidate.audit(video, deepcopy(renderer.registry)))
            audits[name] = audit["events"]
            if audit["passed"] is not True:
                raise ValueError("Plugin audit rejected its declared probe")
        except (ValueError, RuntimeError, OSError, TypeError, KeyError) as exc:
            failures[name] = str(exc)
        timings[name] = round(monotonic()-started, 3)

    def evaluate(name, probes_used, check):
        row = {"check": ALL_CHECKS.index(name) + 1,
               "probe_audits": {key: audits.get(key) for key in probes_used},
               "render_s": {key: timings[key] for key in probes_used}}
        errors = {key: failures[key] for key in probes_used if key in failures}
        if errors:
            row.update(passed=False, error=errors, elapsed_s=0)
        else:
            row.update(measure(check))
            diagnostics = list(dict.fromkeys(item["diagnostic"] for item in row["measurements"] if "diagnostic" in item))
            if diagnostics:
                row["diagnostics"] = diagnostics
        row["elapsed_s"] = round(row["elapsed_s"] + sum(row["render_s"].values()), 3)
        return row

    if profile == "separation":
        only, dual, off, docking, full = SEPARATION_PROBES
        hold = "hold_completed_spec"
        for name in (only, dual, off):
            render_probe(name, probes[name])
        early = round(probes[docking]["attachment_window"][0]-.04, 4)
        render_probe(docking, probes[docking], tuple(sorted(set((*TIMES, early)))))
        render_probe(full, probes[full], sequence_times(probes[full]))
        static = {key: [probes[full][key][1]]*2 for key in ("separation", "attachment", "growth")}
        windows = {key+"_window": [0,1] for key in static}
        render_probe(hold, probes[full] | static | windows)
        palette_args = (references[0], products, attachment, connector)
        return {
            "substate_absence": evaluate("substate_absence", (only,),
                                        lambda: substate_absence(frames[only], (products,attachment), references)),
            "multi_frame_disjoint_groups": evaluate("multi_frame_disjoint_groups", (dual,),
                lambda: multi_frame_disjoint_groups(frames[dual], counts)),
            "midstate_hold": evaluate("midstate_hold", (hold,), lambda: midstate_hold(frames[hold], counts)),
            "delayed_onset_gating": evaluate("delayed_onset_gating", (full,),
                lambda: sequence_window_checks(frames[full], probes[full], *palette_args)),
            "full_span_separation_check": evaluate("full_span_separation_check", (only,dual),
                lambda: full_span_separation_check(frames, *palette_args)),
            "independent_attachment_check": evaluate("independent_attachment_check", (off,docking,full),
                lambda: independent_attachment_check(frames, probes, *palette_args)),
        }

    for name in PROBE_NAMES:
        render_probe(name, probes[name])
    if DELAYED_PROBE in probes:
        render_probe(DELAYED_PROBE, probes[DELAYED_PROBE], DELAYED_TIMES)
    only, single, dual, hold = PROBE_NAMES
    # Change only the reference geometry mode and only the channel count in separate trials.
    render_probe("reduced_full", probes[dual] | {"channels": 1})
    dual_local = probes[dual] | {"opening_mode": "local"}
    render_probe("dual_local", dual_local)

    def counterfactual():
        rows = counterfactual_control(frames, products, references)
        rows += compare_single_changes(frames, products, references)
        return rows

    expected_side = (getattr(candidate, "VISUAL_LIMITS", None) or {}).get("single_channel_side")

    def single_channel_rows():
        return [dict(probe=key, **row) for key in (single, "reduced_full")
                for row in single_side_exclusivity(frames[key], products, references, expected_side=expected_side)]

    # A growth phase may begin with a short initial hold; check after its onset.
    stable_times = TIMES[1:]
    checks = {
        BEHAVIOR_CHECKS[0]: evaluate(BEHAVIOR_CHECKS[0], (only,),
                                    lambda: substate_absence(frames[only], (products,), references)),
        BEHAVIOR_CHECKS[1]: evaluate(BEHAVIOR_CHECKS[1], (only, single, dual, "reduced_full", "dual_local"),
                                    counterfactual),
        BEHAVIOR_CHECKS[2]: evaluate(BEHAVIOR_CHECKS[2], (dual,),
                                    lambda: multi_frame_disjoint_groups(frames[dual], counts, times=stable_times)),
        BEHAVIOR_CHECKS[3]: evaluate(BEHAVIOR_CHECKS[3], (hold,),
                                    lambda: midstate_hold(frames[hold], counts)),
        BEHAVIOR_CHECKS[4]: evaluate(BEHAVIOR_CHECKS[4], (single, "reduced_full"),
                                    single_channel_rows),
        BEHAVIOR_CHECKS[5]: (evaluate(BEHAVIOR_CHECKS[5], (only, single), lambda: connector_integrity(
            frames[only], frames[single], connector, references, local_window=probes[single].get("local_window")))
            if connector else dict(check=11, passed=True, applicable=False, elapsed_s=0,
                                   reason="No connector color was declared")),
    }
    side_check = checks[BEHAVIOR_CHECKS[4]]
    if side_check["passed"]:
        sides = {row["single_channel_side"] for row in side_check["measurements"]}
        if len(sides) == 1:
            side_check["single_channel_side"] = sides.pop()
    if DELAYED_PROBE in probes:
        checks["delayed_onset_gating"] = evaluate("delayed_onset_gating", (DELAYED_PROBE,),
            lambda: delayed_onset_gating(frames[DELAYED_PROBE], products, references,
                                         probes[DELAYED_PROBE]["channels"], connector))
    checks[LOCAL_OUTPUT_CHECK] = evaluate(LOCAL_OUTPUT_CHECK, (single, "dual_local", "reduced_full"),
        lambda: [
            *[dict(probe=single, **row) for row in local_output_confinement(
                frames[single], products, references, probes[single].get("local_window"),
                connector, full_control=frames["reduced_full"])],
            *[dict(probe="dual_local", **row) for row in local_output_confinement(
                frames["dual_local"], products, references, dual_local.get("local_window"), connector)],
        ])
    return checks


def verify(candidate, root, ctx, example_spec=None, probes=None):
    started = monotonic()
    contract, prepared = fast_contract_and_dry_run(candidate, root, ctx, example_spec)
    if contract["passed"]:
        video = full_video_conformance(candidate, root, prepared)
        failed_stage = None if all(row["passed"] for row in video.values()) else "stage_b"
    else:
        video = {name: _skipped(name, "contract") for name in CHECKS[1:]}
        failed_stage = "stage_a"
    if probes:
        if failed_stage is None:
            video.update(verify_probe_behavior(candidate, root, ctx, prepared[0], probes))
            if not all(row["passed"] for row in video.values()):
                failed_stage = "stage_b"
        else:
            profile = behavior_profile(candidate.CAPABILITIES)
            video.update({name: _skipped(name, failed_stage) for name in profile_checks(profile)
                          if profile != "local" or name != "delayed_onset_gating" or DELAYED_PROBE in probes})
    return {"passed": failed_stage is None, "failed_stage": failed_stage,
            "checks": {"contract": contract, **video}, "elapsed_s": round(monotonic() - started, 3)}
