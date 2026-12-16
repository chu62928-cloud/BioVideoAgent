import hashlib
import json
import os
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import pytest

from biology_expert.harness.archetypes import ArchetypeRegistry
from biology_expert.evolution.conformance import (
    PROBE_NAMES, TIMES, build_stage_roi_mask, compare_single_changes, connector_integrity,
    counterfactual_control, delayed_onset_gating, midstate_hold, multi_frame_disjoint_groups, read_probe,
    single_side_exclusivity, substate_absence,
)
from biology_expert.evolution.evolved_runtime import DEFAULT_PRIMITIVES, sandbox_call
from biology_expert.evolution.primitive_module import read_primitive_metadata
from biology_expert.planning.visual_limits import CapabilityGap
from biology_expert.agents.planner import plan

FROZEN = "semiconservative_strand_separation"
FROZEN_SHA = "687eea3857850215b7476f6a7b6c8550380bf8d0a943aafbc8eee78ca3831527"


@pytest.fixture(scope="module")
def frozen_videos(tmp_path_factory):
    folder = Path(os.environ.get("BIOVIDEO_FROZEN_REPLAY", "/nonexistent"))
    if folder.is_dir():
        with sqlite3.connect((folder/"harness_state.sqlite").as_uri()+"?mode=ro", uri=True) as db:
            rows = db.execute("SELECT scene_id, video_path, video_sha256 FROM candidates WHERE l0_passed=1 ORDER BY scene_id").fetchall()
        assert [sid for sid, *_ in rows] == ["scene_01", "scene_02", "scene_03"]
        result = []
        for _, path, sha in rows:
            video = folder/Path(path)
            assert hashlib.sha256(video.read_bytes()).hexdigest() == sha
            result.append((video, json.loads((video.parent/"object_registry.json").read_text())))
        return result
    if not Path("/root/autodl-tmp/code2biovideo/env").is_dir():
        pytest.skip("The frozen source replay requires the renderer sandbox")
    source = (DEFAULT_PRIMITIVES/(FROZEN+".py")).read_bytes()
    assert hashlib.sha256(source).hexdigest() == FROZEN_SHA
    spec = read_primitive_metadata(source.decode())["EXAMPLE_SPEC"]
    target = tmp_path_factory.mktemp("frozen-video")
    registry = sandbox_call(source, "render", {"ir": spec, "scene": {
        "scene_id":"scene_01", "archetype":FROZEN, "duration":5,
        "diagram_labels":[e["text"] for e in spec["label_events"]],
    }}, destination=target, primitive_name=FROZEN)
    return [(target/"diagram_raw.mp4", registry)]*3


def test_fafb359_fault_replay(frozen_videos):
    colors = ("#0000FF", "#808080", "#A0A0A0")
    first, middle, final = [read_probe(*probe, colors) for probe in frozen_videos]
    absence = substate_absence(first, colors[:1], colors[1:])
    assert all(r["passed"] for r in absence[:2]), absence
    assert any(not r["passed"] and r["absent"][colors[0]] > 15 for r in absence[2:]), absence
    disjoint = multi_frame_disjoint_groups(middle, {colors[0]:2}, times=TIMES[2:])
    assert any(r["error"] in {"DISJOINT_GROUP_COLLISION", "EXTRA_COMPONENT_LEAKAGE"} for r in disjoint), disjoint
    hold = midstate_hold(final, {colors[0]:2})
    assert any(not r["passed"] and r.get("t", .05) >= .50 for r in hold), hold
    output = os.environ.get("BIOVIDEO_REPLAY_REPORT")
    if output:
        Path(output).write_text(json.dumps(dict(absence=absence, disjoint=disjoint, hold=hold),indent=2))


def _scene(channels):
    image = np.zeros((720,1280,3), np.uint8)
    for y in (260, 450):
        image[y:y+6, 360:780] = (145,145,145)
    for y in (260, 450)[:channels]:
        image[y+6:y+12, 360:780] = (35,130,245)
    return image


def _local_opening(image):
    # Shift both primary colors together so the local span deforms without breaking contact.
    changed = image.copy()
    for x in range(360, 780):
        distance = min(x-360, 779-x)
        offset = max(0, min(distance-12, 20))
        changed[:,x] = np.roll(image[:,x], offset, axis=0)
    return changed


def test_paired_contact_is_legal_in_all_four_checks(tmp_path):
    product, reference = "#2382F5", "#919191"
    frames = {}
    for name, channels in zip(PROBE_NAMES, (0,1,2,2)):
        video = tmp_path/(name+".mp4")
        writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),10,(1280,720))
        image = _scene(channels)
        if name == PROBE_NAMES[1]:
            image = _local_opening(image)
        for _ in range(8):
            writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        writer.release()
        frames[name] = read_probe(video, {}, (product,reference))
    assert all(row["passed"] for row in substate_absence(frames[PROBE_NAMES[0]],(product,),(reference,)))
    comparisons = counterfactual_control(frames,product,(reference,))
    assert all(row["passed"] for row in comparisons), comparisons
    counts = {product:2,reference:2}
    assert all(row["passed"] for row in multi_frame_disjoint_groups(frames[PROBE_NAMES[2]],counts))
    assert all(row["passed"] for row in midstate_hold(frames[PROBE_NAMES[3]],counts))


def test_roi_masks_label_legend_leader_and_caption():
    registry = {"objects":[{"id":"dots","role":"species"},{"id":"edge","role":"leader","endpoints":[300,180,500,200]}],
                "events":[{"kind":"label","target":"dots","box":[500,255,620,280]}]}
    roi = build_stage_roi_mask((720,1280,3), registry)
    assert roi[300,700] and roi[260,470]
    assert not any((roi[10,500],roi[694,500],roi[190,400],roi[260,476],roi[280,624]))


class PlanReached(Exception):
    pass


TASK = dict(engine="v6", duration=15, backend="auto", render_strategy="auto")


@pytest.mark.parametrize("name,plugin,required,external",[
    ("food-chain","flow_chain",["directed_relation"],False),
    ("alveolar-co2","spatial_gradient",["particle_redistribution"],False),
    ("dialysis-membrane","spatial_gradient",["selective_transport"],False),
    ("pupil-response","hinge_valve_aperture",["aperture_change"],False),
    ("osmosis-wilt","observation_then_mechanism",["selective_transport"],True),
])
def test_supported_capabilities_reach_storyboard_planning(name,plugin,required,external):
    def ask(purpose, instruction, context):
        if purpose=="lesson_archetype":
            return dict(archetype=plugin,required_capabilities=required, explicit_external_macro_observation=external)
        assert purpose=="scene_plan"
        assert context["required_capabilities"] == required
        raise PlanReached()
    with pytest.raises(PlanReached):
        plan(TASK | {"request":name}, {}, ask)


@pytest.mark.parametrize("required",[["continuous_track","local_opening","template_guided_growth"],["contact_transfer"]])
def test_missing_capability_stops_before_storyboard(required, tmp_path, monkeypatch):
    from biology_expert.harness import archetypes

    monkeypatch.setattr(archetypes, "ArchetypeRegistry", lambda: ArchetypeRegistry(primitive_dir=tmp_path))

    def ask(purpose, instruction, context):
        assert purpose=="lesson_archetype"
        return dict(archetype="flow_chain",required_capabilities=required)
    with pytest.raises(CapabilityGap) as error:
        plan(TASK | {"request":"Explain the mechanism with a diagram"}, {}, ask)
    assert error.value.details["required_capabilities"] == sorted(required)
    assert error.value.details["recommended_interface"]["capabilities"] == sorted(required)


def test_capabilities_cannot_be_matched_across_incompatible_plugins():
    registry = ArchetypeRegistry(False)
    assert registry.compatible_plugins({"particle_redistribution","selective_transport"}) == {"spatial_gradient"}
    assert not registry.compatible_plugins({"particle_redistribution","aperture_change"})


def test_detects_same_role_collision_in_middle_of_animation():
    product = "#2382F5"
    frames = {}
    for t in TIMES:
        image = _scene(2)
        if t == .50:
            image[268:457, 360:365] = (35,130,245)
        roi = build_stage_roi_mask(image.shape, {})
        product_mask = np.all(image == (35,130,245), axis=2) & roi
        frames[t] = image, roi, {product:product_mask}
    result = multi_frame_disjoint_groups(frames, {product:2})
    assert [(row["t"], row["error"]) for row in result if not row["passed"]] == [
        (.50, "DISJOINT_GROUP_COLLISION")
    ]


def test_lesson_returns_structured_gap_before_dispatch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from biology_expert.workflows import lesson as lesson_module

    monkeypatch.setattr(lesson_module.Researcher, "run", lambda *args: {})
    monkeypatch.setattr(lesson_module, "build_morphology_reference",
                        lambda *args: {"visual_morphology_reference": []})
    monkeypatch.setattr("biology_expert.retrieval.event_references.verified_events", lambda *args: [])
    lesson = lesson_module.LessonRun(tmp_path, TASK | {"request":"Show a contact transfer", "budget":3},
                                 models=SimpleNamespace(ledger=SimpleNamespace(summary=lambda: {})))

    def ask(purpose, instruction, context):
        assert purpose == "non_negotiable_visual_events"
        return {"non_negotiable_visual_events":[{"event_id":"contact","subject_or_action":"contact transfer",
            "visual_requirement":"Show visible contact transfer.", "required_capabilities":["contact_transfer"]}],
            "omittable_details":[]}

    monkeypatch.setattr(lesson, "ask", ask)
    result = lesson.run()
    assert result["release_status"] == "CAPABILITY_GAP"
    assert result["failure"]["stage"] == "planning"
    assert result["failure"]["required_capabilities"] == ["contact_transfer"]
    assert not (tmp_path/"storyboard.json").exists()
    assert not (tmp_path/"harness_state.sqlite").exists()


def test_counterfactual_distinguishes_opening_deformation_from_channel_drift():
    product, reference = "#2382F5", "#919191"

    def probe(image):
        roi = build_stage_roi_mask(image.shape, {})
        masks = dict(zip((product, reference), [
            roi & np.all(image == color, axis=2) for color in ((35,130,245),(145,145,145))
        ]))
        return {.95:(image, roi, masks)}

    only, single, dual, _ = PROBE_NAMES
    frames = {only:probe(_scene(0)), single:probe(_local_opening(_scene(1))), dual:probe(_scene(2)),
              "reduced_full":probe(_scene(1)), "dual_local":probe(_local_opening(_scene(2)))}
    rows = counterfactual_control(frames, product, (reference,))
    assert all(row["passed"] for row in rows)
    assert rows[2]["reference_iou"][reference] < .45
    assert all(row["passed"] for row in compare_single_changes(frames, product, (reference,)))

    full_drift = probe(np.roll(_scene(1), 20, axis=0))
    assert not compare_single_changes(frames | {"reduced_full":full_drift}, product, (reference,))[0]["passed"]
    rows = counterfactual_control(frames | {only:probe(np.roll(_scene(0), 20, axis=0))}, product, (reference,))
    assert not rows[1]["passed"]

    missing = _local_opening(_scene(1))
    missing[300:] = 0
    rows = counterfactual_control(frames | {single:probe(missing)}, product, (reference,))
    assert not rows[2]["references_preserved"] and not rows[2]["passed"]
    rows = compare_single_changes(frames | {"dual_local":probe(_scene(2))}, product, (reference,))
    assert not rows[1]["passed"]


def test_fragmented_primary_tracks_report_painter_order():
    product = "#2382F5"
    roi = np.ones((100, 160), dtype=bool)
    mask = np.zeros_like(roi)
    for x in (10, 40, 70, 100):
        mask[30:35, x:x+20] = True
    pairs = {.95:(None, roi, {product:mask})}
    row, = multi_frame_disjoint_groups(pairs, {product:1}, times=(.95,))
    assert row["error"] == "EXTRA_COMPONENT_LEAKAGE"
    assert row["diagnostic"] == (
        "Color #2382F5 is fragmented into 4 segments along one axis; "
        "draw secondary connectors/rungs BEFORE primary tracks so primary strokes stay contiguous."
    )


def test_plugin_visual_limits_bind_plan_validation_and_audit(tmp_path, monkeypatch):
    from biology_expert.harness import archetypes
    from biology_expert.harness.visual_limits import visual_limits
    from tests.plugins.test_primitive_evolution import NAME, stage
    from tests.planning.test_scope_calibration import FACTS, TASK, proposal

    directory = tmp_path/"primitives"
    directory.mkdir()
    stage(directory, "core")
    limits = visual_limits(1, 1, 1, grammar=["Use a one-hue fixed reference with a moving trace."])
    manifest = directory/"registry_manifest.json"
    contents = json.loads(manifest.read_text())
    contents["primitives"][0]["visual_limits"] = limits
    manifest.write_text(json.dumps(contents))
    monkeypatch.setattr(archetypes, "DEFAULT_PRIMITIVES", directory)
    board = proposal()
    for shot in board["scenes"]:
        shot["archetype"] = NAME
        shot["diagram_labels"] = ["Reference", "Trace"]
        shot.pop("unsupported_reason", None)

    calls = []

    def ask(purpose, prompt, context):
        calls.append(purpose)
        assert context["visual_limits"][NAME] == limits
        if purpose == "lesson_archetype":
            return {"archetype": NAME}
        if purpose == "scene_plan":
            assert "max_managed_labels" in prompt
            return board
        if purpose == "scene_plan_structure_repair":
            errors = context["feedback"]["errors"]
            assert all(e["field"] == "diagram_labels" and "at most 1" in e["expected"] for e in errors)
            return {"edits": [{"scene_id": sid, "field": field, "value": ["Reference and Trace"]}
                              for sid, field in context["allowed_fields"]]}
        assert purpose == "scene_plan_review"
        assert "supports_extra_sprites" in prompt
        assert all(len(shot["diagram_labels"]) == 1 for shot in context["current_proposal"]["scenes"])
        return {"decision": "PASS", "blocker_issues": []}

    plan(TASK | {"engine":"v6"}, FACTS, ask)
    assert calls == ["lesson_archetype","scene_plan","scene_plan_structure_repair","scene_plan_review"]


def _probe_frames(*, loop=False, drop_flanks=False, separate=False):
    reference, output, connector = "#AAAAAA", "#2288FF", "#667777"
    frames = {}
    for t in TIMES:
        roi = np.ones((160, 240), dtype=bool)
        ref, product, links = [np.zeros_like(roi) for _ in range(3)]
        ref[38:43, 20:220] = ref[117:122, 20:220] = True
        product[47:51, 30:200] = not separate
        if loop and t >= .25:
            product[110:114, 30:200] = True
            product[47:114, 30:34] = product[47:114, 196:200] = True
        if (not separate or t == .05) and not (drop_flanks and t == .95):
            links[43:117, 28:30] = links[43:117, 208:210] = True
        frames[t] = None, roi, {reference:ref, output:product, connector:links}
    return frames


def test_single_side_exclusivity_rejects_cross_track_loop():
    args = ("#2288FF", ("#AAAAAA",))
    assert all(row["passed"] for row in single_side_exclusivity(_probe_frames(), *args))
    rows = single_side_exclusivity(_probe_frames(loop=True), *args)
    assert all(not row["passed"] and min(row["lower_px"],row["upper_px"]) > 15 for row in rows)


def test_connector_integrity_rejects_missing_final_flanks():
    only = _probe_frames(separate=True)
    args = ("#667777", ("#AAAAAA",))
    assert all(row["passed"] for row in connector_integrity(only, _probe_frames(), *args, local_window=(.2,.8)))
    bad = connector_integrity(only, _probe_frames(drop_flanks=True), *args, local_window=(.2,.8))
    assert [row["t"] for row in bad if not row["passed"]] == [.95]


@pytest.mark.parametrize("failures,opens,success",[(1,False,True),(1,True,True),(4,False,False),(4,True,False)])
def test_samples_retries_without_leaking_capture(monkeypatch, failures, opens, success):
    from biology_expert import parametric_scene as raster

    opened = []
    delays = []
    class Capture:
        def __init__(self, _):
            self.bad = len(opened) < failures
            self.releases = 0
            opened.append(self)

        def isOpened(self):
            return not self.bad or opens

        def get(self, _):
            return 2

        def read(self):
            return (False,None) if self.bad else (True,np.zeros((720,1280,3), np.uint8))

        def release(self):
            self.releases += 1

    monkeypatch.setattr(raster.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(raster, "sleep", delays.append)
    if success:
        samples = raster.Samples("unavailable-before-retry.mp4")
        try:
            assert samples.count == 2 and samples.frame(0).shape == (720,1280,3)
        finally:
            samples.cap.release()
    else:
        with pytest.raises(ValueError, match="Invalid decoded frame"):
            raster.Samples("damaged.mp4")
    assert len(opened) == (2 if success else 4)
    assert [cap.releases for cap in opened] == [1]*len(opened)
    assert delays == ([.25] if success else [.25,.6,1.2])


def test_delayed_onset_gating_blocks_a_compiler_that_starts_at_zero():
    reference, product, connector = "#AAAAAA", "#2288FF", "#667777"

    def render(t, *, ignores_windows):
        image = np.zeros((160,240,3), dtype=np.uint8)
        roi = np.ones(image.shape[:2], dtype=bool)
        ref, output, links = [np.zeros_like(roi) for _ in range(3)]
        started = ignores_windows or t >= .45
        delta = 15 if started else 0
        ref[38-delta:43-delta,20:220] = ref[117+delta:122+delta,20:220] = True
        if ignores_windows or t >= .55:
            output[23:27,25:160] = True
        if not started:
            links[43:117,28:30] = links[43:117,208:210] = True
        return image, roi, {reference:ref, product:output, connector:links}

    def rows(ignores_windows):
        frames = {t:render(t, ignores_windows=ignores_windows) for t in (.05,.35,.95)}
        return delayed_onset_gating(frames, product, [reference], 1, connector)

    assert all(row["passed"] for row in rows(False))
    always_on, complete = rows(True)
    assert not always_on["passed"] and min(always_on["product_pixels"]) > 15
    assert not complete["passed"]


def test_optional_arrow_does_not_exclude_a_matching_mechanism():
    def ask(purpose, instruction, context):
        if purpose == "lesson_archetype":
            return {"archetype":"hinge_valve_aperture", "required_capabilities":["aperture_change"],
                    "required_visual_features":["supports_direction_arrows"]}
        assert purpose == "scene_plan"
        assert context["selected_route"] == "hinge_valve_aperture"
        assert not context["visual_limits"]["hinge_valve_aperture"]["supports_direction_arrows"]
        raise PlanReached()
    with pytest.raises(PlanReached):
        plan(TASK | {"request":"Explain the staged change"}, {}, ask)


def test_host_blocks_explicit_extra_sprite_even_on_auditor_pass():
    from tests.planning.test_scope_calibration import FACTS, TASK as PLAN_TASK, proposal
    from biology_expert.harness.visual_limits import explicit_extra_sprite

    assert explicit_extra_sprite("Draw a separate detached block")
    assert not explicit_extra_sprite("Do not draw a separate detached block.")
    assert not explicit_extra_sprite("The separate detached block is mentioned only in the caption.")
    planned = 0
    events = []

    def ask(purpose, prompt, context):
        nonlocal planned
        if purpose == "lesson_archetype":
            return {"archetype":"hinge_valve_aperture"}
        if purpose == "scene_plan":
            result = proposal()
            for shot in result["scenes"]:
                shot["archetype"]="hinge_valve_aperture"
                shot.pop("unsupported_reason", None)
            if not planned:
                result["scenes"][0]["states"][0]["visual_state"]="Draw an independent violet oval around the structure."
            else:
                assert "supports_extra_sprites=false" in str(context["feedback"])
                result["scenes"][0]["states"][0]["visual_state"]="Show the original structure."
            planned += 1
            return result
        assert purpose == "scene_plan_review"
        return {"decision":"PASS","blocker_issues":[]}

    result = plan(PLAN_TASK | {"engine":"v6"}, FACTS, ask, lambda *event:events.append(event))
    assert planned == 2 and result["review"]["decision"] == "PASS"
    audits = [event[1] for event in events if event[0] == "scene_plan_review"]
    assert audits == ["REVISE","PASS"]


def test_static_delayed_pair_blocks_before_plugin_validation():
    from types import SimpleNamespace
    from biology_expert.harness.draft_validation import validate_draft

    calls = []
    plugin = SimpleNamespace(validate=lambda ir: calls.append(ir) or ir)
    static = {"opening":[1,1], "opening_window":[.375,.625]}
    with pytest.raises(ValueError, match="opening=.*is static and contradicts delayed opening_window"):
        validate_draft(plugin, static)
    assert not calls
    for spec in (static | {"opening_window":[0,1]}, static | {"opening":[0,1]}):
        assert validate_draft(plugin, spec) == spec
    assert len(calls) == 2


def test_color_validation_suggests_legal_contrasting_replacements():
    from types import SimpleNamespace
    from biology_expert.harness.draft_validation import validate_draft

    def reject(ir):
        raise ValueError("colors.reference and colors.output must be distinct (RGB channel diff >= 60)")

    used = {"reference":"#A8A8A8", "output":"#B4B4B4", "connector":"#526370"}
    with pytest.raises(ValueError, match="colors.reference and colors.output must be distinct") as exc:
        validate_draft(SimpleNamespace(validate=reject), {"colors":used})
    suggestion = str(exc.value).partition("against current colors): ")[2]
    replacements = json.loads(suggestion)
    assert 2 <= len(replacements) <= 3
    for color in replacements:
        for existing in used.values():
            assert max(abs(a-b) for a,b in zip(bytes.fromhex(color[1:]), bytes.fromhex(existing[1:]))) >= 80


@pytest.fixture
def paired_window_directory(tmp_path):
    # Historical replay keeps its original test target regardless of current registry status.
    directory = tmp_path/"paired-window-fixture"
    directory.mkdir()
    manifest = json.loads((DEFAULT_PRIMITIVES/"registry_manifest.json").read_text())
    entry = next(e for e in manifest["primitives"] if e["name"] == "paired_window_tracks")
    (directory/entry["module_file"]).write_bytes((DEFAULT_PRIMITIVES/entry["module_file"]).read_bytes())
    (directory/"registry_manifest.json").write_text(json.dumps(manifest | {
        "primitives":[entry | {"status":"staging"}]
    }))
    return directory


def test_measured_single_channel_side_aligns_registry_planner_and_audit(monkeypatch, paired_window_directory):
    from tests.planning.test_scope_calibration import FACTS, TASK as PLAN_TASK, proposal

    name = "paired_window_tracks"
    source = DEFAULT_PRIMITIVES/(name+".py")
    sha = "ae6cbabaa13204f9ebb84476cb5e7fa8be2e0271033d4c90ffc6a2442a73f267"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == sha
    from biology_expert.harness import archetypes

    monkeypatch.setattr(archetypes, "DEFAULT_PRIMITIVES", paired_window_directory)
    monkeypatch.setenv("BIOVIDEO_INCLUDE_STAGING", "1")
    plugin = ArchetypeRegistry(include_staging=True).plugins[name]
    assert plugin.source_sha256 == sha
    assert plugin.visual_limits["single_channel_side"] == "upper"
    events = []
    planned = 0

    def ask(purpose, prompt, context):
        nonlocal planned
        assert context["visual_limits"][name]["single_channel_side"] == "upper"
        if purpose == "lesson_archetype":
            assert "only for an abstract graph of discrete nodes" in prompt
            assert "independent_stage_control" in prompt
            assert "contact_transfer" in prompt
            return {"archetype":name,"required_capabilities":["continuous_track","template_guided_growth"]}
        assert "Apply single_channel_side only to scenes that choose channels=1" in prompt
        assert "managed label anchor" in prompt
        if purpose == "scene_plan":
            board = proposal()
            for shot in board["scenes"]:
                shot["archetype"] = name
                shot.pop("unsupported_reason", None)
                shot["diagram_labels"] = []
            if planned == 0:
                board["scenes"][0]["states"][0]["visual_state"] = "The opening window slides horizontally along the upper track."
            else:
                assert "supports_independent_object_translation=false" in str(context["feedback"])
                board["scenes"][0]["states"][0]["visual_state"] = "The local opening expands and the upper track gains a trace."
            planned += 1
            return board
        assert purpose == "scene_plan_review"
        return {"decision":"PASS","blocker_issues":[]}

    result = plan(PLAN_TASK | {"engine":"v6"}, FACTS, ask, lambda *event:events.append(event))
    assert planned == 2 and result["review"]["decision"] == "PASS"
    audits = [event[1] for event in events if event[0] == "scene_plan_review"]
    assert audits == ["REVISE","PASS"]


def test_single_channel_measurement_checks_declared_side():
    frames = _probe_frames()
    products, references = "#2288FF", ("#AAAAAA",)
    rows = single_side_exclusivity(frames, products, references)
    sides = {row["single_channel_side"] for row in rows if row["passed"]}
    assert len(sides) == 1
    observed = next(iter(sides))
    other = "lower" if observed == "upper" else "upper"
    assert all(row["passed"] for row in single_side_exclusivity(frames, products, references, expected_side=observed))
    assert not any(row["passed"] for row in single_side_exclusivity(frames, products, references, expected_side=other))


def test_visual_limits_ignore_negative_lists_and_still_block_affirmative_promises():
    from biology_expert.harness.visual_limits import explicit_extra_sprite, explicit_object_translation

    exclusions = "No detached sprites, overlays, envelopes, direction arrows or independent object translation are drawn."
    assert explicit_extra_sprite(exclusions) is None
    assert explicit_object_translation("This is a fixed local opening, not a sliding window.") is None
    assert explicit_object_translation("Keep a fixed opening rather than a sliding window.") is None
    assert explicit_extra_sprite("No arrows, then draw a detached sprite.") == "detached sprite"
    assert explicit_object_translation("Keep the tracks fixed, but show a sliding window.") == "sliding window"


@pytest.fixture
def evolved_draft_host(tmp_path, paired_window_directory):
    from tests.workflow.test_harness_loop import Fixture
    from biology_expert.workflows.artifacts import save

    host = Fixture(tmp_path)
    host.registry = ArchetypeRegistry(include_staging=True, primitive_dir=paired_window_directory)
    name = "paired_window_tracks"
    host.plugin = host.registry.plugins[name]
    host.colors = {"reference":"#7A8CA3","output":"#2E7DD1","connector":"#526370"}
    save(tmp_path/"storyboard.json", {"scenes":[{"scene_id":"a", "archetype":name,
        "locked_layer_palette":[{"entity_name":"Reference","color":"#7A8CA3"},
                               {"entity_name":"Output","color":"#2E7DD1"}]}]})
    host.restart()
    return host


def test_evolved_auxiliary_color_is_repaired_and_logged(evolved_draft_host):
    host = evolved_draft_host
    spec = host.plugin.example_specs["default"] | {"colors":host.colors}
    result = host.tool("a", "update_scene_spec", archetype=host.plugin.name, spec=spec)

    assert result["ok"], result
    repair = result["auto_adjusted_colors"]
    assert repair == {"connector":{"from":"#526370","to":"#CBD5E1"}}
    saved = host.runner.inspect("a")["draft"]["spec"]
    assert saved["colors"] == host.colors | {"connector":"#CBD5E1"}
    assert spec["colors"]["connector"] == "#526370"
    rgb = bytes.fromhex(repair["connector"]["to"][1:])
    assert max(abs(a-b) for a,b in zip(rgb, bytes.fromhex("080D15"))) >= 45
    for color in ("#7A8CA3", "#2E7DD1"):
        assert max(abs(a-b) for a,b in zip(rgb, bytes.fromhex(color[1:]))) >= 80
    logged = host.runner.ledger.db.execute("SELECT result_json FROM tool_invocations").fetchone()[0]
    assert json.loads(logged)["auto_adjusted_colors"] == repair


@pytest.mark.parametrize("extra, expected", [
    ({"state_windows":[]}, "missing=[], extra=['state_windows']"),
    ({"growth":[0.0, 0.5, 1.0]}, "growth requires two fractions"),
])
def test_evolved_schema_feedback_preserves_validation_message(evolved_draft_host, extra, expected):
    host = evolved_draft_host
    spec = host.plugin.example_specs["default"] | extra
    result = host.tool("a", "update_scene_spec", archetype=host.plugin.name, spec=spec)
    assert result["ok"] is False
    text = result["error"]
    assert expected in text
    original, keys, example = text.rsplit("\n", 2)
    assert expected in original
    assert json.loads(keys.removeprefix("Allowed top-level spec keys: ")) == sorted(host.plugin.example_specs["default"].keys() - {"archetype"})
    payload = json.loads(example.removeprefix("Example spec (JSON): "))
    assert payload["opening"] == [0.0, 1.0] and payload["growth"] == [0.0, 1.0]
    assert payload["opening_window"] == [0, .9] and payload["growth_window"] == [0, 1]
    assert payload["label_events"] and "archetype" not in payload and "state_windows" not in payload
    assert not host.runner.inspect("a")["draft"]


def test_evolved_primary_color_collision_is_preserved(evolved_draft_host):
    host = evolved_draft_host
    colors = {"reference":"#7A8CA3","output":"#7A8CA3","connector":"#F59E0B"}
    spec = host.plugin.example_specs["default"] | {"colors":colors}
    result = host.tool("a", "update_scene_spec", archetype=host.plugin.name, spec=spec)
    assert result["ok"] is False
    assert "colors.reference (#7A8CA3) and colors.output (#7A8CA3) must be distinct (RGB channel diff >= 60)" in result["error"]
    assert "Suggested high-contrast replacement hex values" in result["error"]
    assert not host.runner.inspect("a")["draft"]


def test_evolved_producer_first_prompt_anchors_schema(evolved_draft_host, monkeypatch):
    host = evolved_draft_host
    name = host.plugin.name
    calls = []

    def ask(purpose, prompt, context, sid):
        assert "Use ONLY these exact keys and value types; do not invent extra keys." in prompt
        anchor = context["spec_schema"]
        assert anchor["allowed_top_level_keys"] == sorted(host.plugin.example_specs["default"].keys() - {"archetype"})
        assert "label_events" in anchor["allowed_top_level_keys"]
        assert json.loads(anchor["example_spec_json"]) == {
            key:value for key,value in host.plugin.example_specs["default"].items() if key!="archetype"
        }
        calls.append(purpose)
        return {"tool":"declare_gap_and_stop","arguments":{"scene_id":sid,
                "missing_capability":"test stub","evidence":"no production"}}

    monkeypatch.setattr(host,"ask",ask)
    assert host.runner.inspect("a")["contract"]["archetype"] == name
    host.runner.producer.run(host.runner,"a")
    assert calls == ["scene_producer"]


def test_failed_color_adjustment_keeps_every_original_error(evolved_draft_host):
    from dataclasses import replace
    from biology_expert.harness.draft_validation import validate_draft

    host = evolved_draft_host
    spec = host.plugin.example_specs["default"] | {"colors":host.colors,"growth":[0]}
    bad_growth = "1. growth requires two fractions"
    bad_color = "2. colors.reference (#7A8CA3) and colors.connector (#526370) must be distinct (RGB channel diff >= 60)"
    attempts = []

    def validate_candidate(ir):
        attempts.append(ir["colors"]["connector"])
        if ir["colors"]["connector"] == "#526370":
            raise ValueError(f"{bad_growth}\n{bad_color}")
        raise ValueError(bad_growth)

    adjustments = {}
    with pytest.raises(ValueError) as failure:
        validate_draft(replace(host.plugin, validate=validate_candidate), spec, auto_adjusted_colors=adjustments)
    assert str(failure.value).startswith(f"{bad_growth}\n{bad_color}\n")
    assert "Suggested high-contrast replacement hex values" in str(failure.value)
    assert "Example spec (JSON)" in str(failure.value)
    assert attempts == ["#526370","#CBD5E1"]
    assert adjustments == {} and spec["colors"]["connector"] == "#526370"


@pytest.mark.skipif(not Path("/root/autodl-tmp/code2biovideo/env").is_dir(), reason="Requires renderer sandbox host")
def test_check_13_detects_closed_flank_output_in_frozen_renderer(tmp_path):
    name = "paired_window_tracks"
    source = (DEFAULT_PRIMITIVES/(name+".py")).read_bytes()
    assert hashlib.sha256(source).hexdigest() == "ae6cbabaa13204f9ebb84476cb5e7fa8be2e0271033d4c90ffc6a2442a73f267"
    result = sandbox_call(source, "verify", destination=tmp_path/"old", primitive_name=name)
    assert {key for key, row in result["checks"].items() if not row["passed"]} == {"local_output_confinement"}
    check = result["checks"]["local_output_confinement"]
    assert check["check"] == 13
    rows = [row for row in check["measurements"] if "left_flank_output_px" in row]
    assert {row["probe"] for row in rows} == {"single_channel_local_spec", "dual_local"}
    assert any(row["left_flank_output_px"] > 15 for row in rows)
    assert any(row["right_flank_output_px"] > 15 for row in rows)
    assert not check["measurements"][4]["passed"]
    if folder := os.getenv("BIOVIDEO_CHECK13_REPORT_DIR"):
        (Path(folder)/"check13-frozen.json").write_text(json.dumps(result, indent=2))


def test_check_13_limits_tolerance_to_the_open_side_of_closed_connectors():
    from biology_expert.evolution.behavior_checks import local_output_confinement

    ref_color, product_color, rung_color = "#AAAAAA", "#2288FF", "#667777"
    frames = _probe_frames()
    for _, _, masks in frames.values():
        masks[product_color][:] = False
        masks[product_color][51:56, 70:170] = True
        masks[rung_color][43:117, 67:69] = True
        masks[rung_color][43:117, 171:173] = True
    rows = local_output_confinement(frames, product_color, [ref_color], [.25,.75], rung_color)
    assert all(row["passed"] and row["open_span_output_px"] == 500 for row in rows)
    for _, _, masks in frames.values():
        masks[product_color][51:56, 65:69] = True
    rows = local_output_confinement(frames, product_color, [ref_color], [.25,.75], rung_color)
    assert all(not row["passed"] and row["left_flank_output_px"] == 20 for row in rows)


LABEL_TIMING_SCENE = {
    "duration": 8.0,
    "states": [
        {"state_id":"initial","start":0,"end":2},
        {"state_id":"active","start":2,"end":5},
        {"state_id":"hold","start":5,"end":8},
    ],
}


def test_copied_label_fraction_is_blocked_before_plugin_validation():
    from types import SimpleNamespace
    from biology_expert.harness.draft_validation import validate_draft

    calls = []
    plugin = SimpleNamespace(validate=lambda ir: calls.append(ir) or ir)
    label = {"target_id":"lower_label","text":"Product","start_frac":.714286}
    with pytest.raises(ValueError, match=r"lower_label.*5\.71s.*0\.6250 \(5\.0s\)"):
        validate_draft(plugin, {"label_events":[label]}, scene=LABEL_TIMING_SCENE)
    assert calls == []
    for start in (0.0, .625):
        payload = {"label_events":[label | {"start_frac":start}]}
        assert validate_draft(plugin, payload, scene=LABEL_TIMING_SCENE) == payload
    payload = {"label_events":[label],"growth_window":[.714286,1.0]}
    assert validate_draft(plugin, payload, scene=LABEL_TIMING_SCENE) == payload
    assert len(calls) == 3


@pytest.mark.parametrize("declarations", [
    {"diagram_labels":["Product"],"events":[{"kind":"label","text":"Product","state_id":"hold"}]},
    {"diagram_labels":[{"text":"Product","start_s":5.0}]},
])
def test_label_contract_blocks_an_early_valid_anchor(declarations):
    from types import SimpleNamespace
    from biology_expert.harness.context import scene_timing_context
    from biology_expert.harness.draft_validation import validate_draft

    scene = LABEL_TIMING_SCENE | declarations
    assert scene_timing_context(scene)["label_time_anchors"] == [
        {"text":"Product","start_s":5,"start_frac":.625}
    ]
    label = {"target_id":"path","text":"Product","start_frac":.25}
    with pytest.raises(ValueError,match=r"label contract requires 5\.00s.*target_frac=0\.625000"):
        validate_draft(SimpleNamespace(validate=dict), {"label_events":[label]}, scene=scene)
    label["start_frac"] = .625
    assert validate_draft(SimpleNamespace(validate=dict), {"label_events":[label]}, scene=scene)


@pytest.mark.parametrize(("action","capability"), [
    ("Inner rungs dissolve while both fixed tracks remain stationary.", "straight_unbowed_local_opening"),
    ("The local span opens ahead while the trailing flank closes.", "asymmetric_flank_rewinding"),
])
def test_visual_contract_rejects_unsupported_movement_and_preserves_omissions(action, capability, frozen_local_span_plugin):
    from biology_expert.planning.visual_limits import visual_limit_blockers

    name = "paired_local_span_growth"
    plugin = frozen_local_span_plugin
    assert plugin.source_sha256 == "0dbe77e5abade063176ae5cda9c09207736cb19e6d6d27b0a3f9cc73e7802358"
    assert plugin.visual_limits["single_channel_side"] == "upper"
    assert plugin.visual_limits["realized_geometry_semantics"]
    scene = {"scene_id":"scene_01","archetype":name,"modality_route":"PROGRAMMATIC_DIAGRAM",
             "observable_contract":{"visible_action":action}}
    def blockers():
        return visual_limit_blockers({"scenes":[scene]}, {name:plugin.visual_limits})

    assert any(capability in error and "UNSAT" in error for error in blockers())
    scene["observable_contract"] = {
        "visible_action":"The tracks bow in the affected span and retain fixed endpoints.",
        "allowed_simplifications":[action],
        "forbidden_errors":["Do not slide the opening window along the tracks."],
    }
    assert blockers() == []


@pytest.mark.parametrize("decision", ["RECONCILE_WORDING", "CAPABILITY_GAP", "KEEP_CONTRACT"])
def test_one_reconciliation_for_two_distinct_l1_rejections(tmp_path, decision):
    from dataclasses import replace
    from types import SimpleNamespace
    from biology_expert.workflows.production import LessonServices
    from biology_expert.workflows.artifacts import save
    from tests.workflow.test_harness_loop import Fixture

    host = Fixture(tmp_path)
    name = "mock_aperture"
    plugin = host.registry.plugins[name]
    limits = plugin.visual_limits | {"unsupported_kinematics":["straight_unbowed_local_opening"]}
    host.registry.plugins[name] = replace(plugin,visual_limits=limits)
    old = {"scene_id":"a","archetype":name,"modality_route":"PROGRAMMATIC_DIAGRAM","duration":4,
           "design":"A paired structure opens while rails remain straight.",
           "observable_contract":{"claim_ids":["c1"],"initial_state":"Paths paired",
                                  "visible_action":"Rails remain straight as the span opens.",
                                  "end_state":"The span remains open.",
                                  "forbidden_errors":["Invisible opening"]}}
    save(tmp_path/"storyboard.json",{"scenes":[old,{"scene_id":"b"}]})
    host.restart()

    decisions = []
    def ask(purpose, prompt, context):
        decisions.append(purpose)
        assert len(context["blocking_l1_findings"]) == 2
        assert all(len(row)==1 and row[0]["blocking"] for row in context["blocking_l1_findings"])
        assert context["visual_limits"] == limits
        return {"decision":decision,"reason":"Fixture decision","required_by_goal":True,
                "blocking_kinematics":["straight_unbowed_local_opening"],
                "edits":{"design":"A paired structure opens with two bowed rails.",
                         "observable_contract.visible_action":"The span bows as it opens."},
                "allowed_simplifications":["Illustrate only the paired shape."]}

    service = LessonServices(SimpleNamespace(root=tmp_path,ask=ask,task={"request":"Show a paired opening"}), {"claims":[{"id":"c1"}]})
    host.reconcile_scene_contract = service.reconcile_scene_contract
    for number in (1,2):
        sha = host.candidate("a",version=number)
        host.runner.ingest_review_result("a",sha,"l1","REVISE",
            {"verdict":"REVISE","findings":[{"blocking":True,"issue":"The bowed rails violate the wording"}]})
        if number==1:
            assert host.runner.tools.reconcile_if_needed("a") is None and not decisions

    if decision!="CAPABILITY_GAP":
        host.actions=[("update_scene_spec",{"scene_id":"a","archetype":name,"spec":{"version":3}}),
                      ("render_and_check_l0",{"scene_id":"a"})]
        host.verdicts=["PASS"]
    host.runner.producer.run(host.runner,"a")
    expected = "CAPABILITY_GAP" if decision=="CAPABILITY_GAP" else "APPROVED"
    assert host.runner.ledger.scene("a")["status"] == expected
    saved = host.runner.inspect("a",full=True)["contract"]
    assert saved["duration"] == old["duration"]
    assert saved["observable_contract"]["claim_ids"] == ["c1"]
    if decision=="RECONCILE_WORDING":
        assert saved["observable_contract"]["allowed_simplifications"] == ["Illustrate only the paired shape."]
    else:
        assert saved == old
    host.restart()
    assert host.runner.tools.reconcile_if_needed("a") is None
    assert decisions == ["reconcile_scene_contract"]


@pytest.mark.parametrize(("design","states","style","expected"), [
    ("One product trace grows along the exposed face.",
     ["A product trace grows along the inner face of the upper track while the lower track stays visible."],
     [{"entity":"Template strand","geometry":"continuous fixed reference track, lower, bows outward",
       "color":"#2F6DB3"}], "single_channel_side=upper"),
    ("One product trace grows along the exposed face.",
     ["A product trace grows along the inner face of the lower track."], [], "single_channel_side=upper"),
    ("One product trace grows along the exposed face.",
     ["A product trace grows along the inner face of the upper track while the lower track stays visible."],
     [{"entity":"Nontemplate strand","geometry":"lower track","color":"#2F6DB3"}], None),
    ("Two product traces grow along the exposed faces.", [],
     [{"entity":"Template strand","geometry":"lower track","color":"#2F6DB3"}], None),
    ("Open the paired tracks.", ["The paired tracks bow out and the bubble region is pale."], [],
     "independent interior fill"),
    ("Open the paired tracks.", [],
     [{"entity":"Local bubble","geometry":"symmetric span between bowed reference tracks","color":"#F2E6F2"},
      {"entity":"Reference track","geometry":"paired path","color":"#2F6DB3"}], "independent interior fill"),
    ("Open the paired tracks.", ["The hollow opening has no pale fill."],
     [{"entity":"Local bubble","geometry":"central opening bounded by the reference tracks","color":"#2F6DB3"},
      {"entity":"Reference track","geometry":"paired path","color":"#2F6DB3"}], None),
])
def test_visual_limits_bind_active_side_and_exclude_independent_region_fill(design, states, style, expected):
    from biology_expert.harness.visual_limits import visual_limits
    from biology_expert.planning.visual_limits import visual_limit_blockers

    limits = visual_limits(1, 1, 2) | {"single_channel_side":"upper"}
    scene = {"scene_id":"scene_01", "archetype":"fixture", "modality_route":"PROGRAMMATIC_DIAGRAM",
             "design":design, "states":[{"visual_state":state} for state in states], "entity_style_guide":style}
    board = {"scenes":[scene]}
    errors = visual_limit_blockers(board, {"fixture":limits})
    if expected:
        assert len(errors) == 1 and expected in errors[0]
    else:
        assert errors == []


@pytest.mark.parametrize("palette", [
    {"reference":"#2F6DB3"},
    [{"entity_name":"Template strand","geometry":"continuous fixed reference track","color":"#2F6DB3"},
     {"entity_name":"Product trace","geometry":"along the template track","color":"#C2308B"}],
])
def test_schema_example_gray_cannot_override_locked_reference_color(palette):
    from types import SimpleNamespace
    from biology_expert.harness.draft_validation import validate_draft

    calls = []
    draft = {"colors":{"reference":"#a8a8a8","output":"#2588EB"}}
    plugin = SimpleNamespace(validate=lambda spec: calls.append(spec) or spec,
                             visual_limits={"max_reference_colors":1},
                             example_specs={"default":{"colors":{"reference":"#A8A8A8"}}})
    with pytest.raises(ValueError, match=r"colors\.reference=#a8a8a8.*locked reference color #2F6DB3"):
        validate_draft(plugin, draft, locked_palette=palette)
    assert not calls
    assert validate_draft(plugin, draft, locked_palette={"reference":"#AAAAAA"}) == draft
    aligned = {"colors":draft["colors"] | {"reference":"#2F6DB3"}}
    assert validate_draft(plugin, aligned, locked_palette=palette) == aligned



def test_coordinated_passive_omission_does_not_promise_extra_sprites():
    from biology_expert.harness.visual_limits import explicit_extra_sprite

    assert explicit_extra_sprite("Extra sprites and direction arrows are omitted.") is None
    assert explicit_extra_sprite("Extra sprites, direction arrows and markers are not rendered.") is None
    assert explicit_extra_sprite("Extra sprites move while direction arrows are omitted.") == "Extra sprites"
    assert explicit_extra_sprite("Extra sprites and direction arrows are visible.") == "Extra sprites"
