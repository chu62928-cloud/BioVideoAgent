import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest

from biology_expert.harness.archetypes import ArchetypeRegistry
from biology_expert.evolution.behavior_checks import build_stage_roi_mask
from biology_expert.harness.draft_validation import validate_draft
from biology_expert.rendering.overlay_composer import BG, HEIGHT, WIDTH, OverlayComposer, measure_layout
from biology_expert.parametric_scene import Samples, _managed_leader_line, allocate_label_slots, compile_scene, mask
from biology_expert.agents.reviewer import l0_check
from biology_expert.workflows.artifacts import save
from tests.workflow.test_harness_loop import Fixture


@pytest.fixture
def separation_registry():
    if not Path("/root/autodl-tmp/code2biovideo/env").is_dir():
        pytest.skip("Requires renderer sandbox host")
    return ArchetypeRegistry(include_staging=True)


def test_inactive_channels_recover_historical_draft_and_log_repairs(tmp_path, separation_registry):
    name = "paired_rung_separation_docking_growth"
    plugin = separation_registry.plugins[name]
    host = Fixture(tmp_path)
    host.registry = separation_registry
    save(tmp_path/"storyboard.json", {"scenes":[{
        "scene_id":"a", "archetype":name, "locked_layer_palette":{"reference":"#2E6FB7"}
    }]})
    host.restart()

    example = plugin.example_specs["default"]
    colors = example["colors"] | {"reference":"#2E6FB7", "connector":"#6B4FA0"}
    original = example | {
        "separation":[0, 1], "separation_window":[.3, .7], "colors":colors,
        "attachment":[0, 0], "attachment_window":[.3, .7],
        "growth":[0, 0], "growth_window":[.3, .7],
    }
    result = host.tool("a", "update_scene_spec", archetype=name, spec=original)
    assert result["ok"], result
    assert result["next_tool"] == "render_and_check_l0"
    assert result["auto_normalized_windows"] == {
        key:{"from":[.3, .7], "to":[0, 1]} for key in ("attachment_window", "growth_window")
    }
    assert set(result["auto_adjusted_colors"]) == {"output"}
    assert result["auto_adjusted_colors"]["output"]["from"] == "#2A6EE8"
    replacement = result["auto_adjusted_colors"]["output"]["to"]
    chosen = bytes.fromhex(replacement[1:])
    for key, value in colors.items():
        if key != "output":
            assert max(abs(a-b) for a, b in zip(chosen, bytes.fromhex(value[1:]))) >= 80
    assert max(abs(a-b) for a, b in zip(chosen, BG)) >= 45
    draft = host.runner.inspect("a")["draft"]["spec"]
    assert draft["separation_window"] == original["separation_window"]
    assert draft["colors"] == colors | {"output":replacement}
    assert original["growth_window"] == [.3, .7]
    assert original["colors"] == colors
    assert plugin.validate(draft) == draft
    persisted = host.runner.ledger.db.execute("SELECT result_json FROM tool_invocations").fetchone()[0]
    assert json.loads(persisted) == result


def test_dormant_color_never_overrides_a_locked_layer():
    def validate(ir):
        raise ValueError("colors.reference and colors.attachment need RGB channel diff >=60")

    plugin = SimpleNamespace(validate=validate)
    ir = {"attachment":[0, 0], "colors":{"reference":"#A7A7A7", "attachment":"#A9A9A9"}}
    with pytest.raises(ValueError, match="Suggested high-contrast replacement"):
        validate_draft(plugin, ir, locked_palette=ir["colors"])


def test_inactive_attachment_color_can_be_replaced():
    def validate(ir):
        if ir["colors"]["attachment"] == "#A9A9A9":
            raise ValueError("colors.reference and colors.attachment need RGB channel diff >=60")
        return ir

    plugin = SimpleNamespace(validate=validate)
    ir = {"attachment":[0, 0], "colors":{"reference":"#A7A7A7", "attachment":"#A9A9A9"}}
    assert validate_draft(plugin, ir, locked_palette={"reference":"#A7A7A7"})["colors"] == {
        "reference":"#A7A7A7", "attachment":"#334155",
    }


@pytest.mark.parametrize("value", [1, .5])
def test_active_static_channel_cannot_claim_delayed_onset(value):
    channel = {"growth":[value, value], "growth_window":[.3, .7]}
    plugin = SimpleNamespace(validate=lambda _: pytest.fail("Must block before plugin validation"))
    with pytest.raises(ValueError, match="is static and contradicts delayed growth_window"):
        validate_draft(plugin, channel)


@pytest.mark.parametrize("condition, expected", [
    ("  TWO daughter duplexes held · two daughter duplexes held · two hybrid daughter duplexes held ",
     "TWO daughter duplexes held · two hybrid daughter duplexes held"),
    ("  two daughter duplexes held  ", "two daughter duplexes held"),
])
def test_existing_condition_prefix_is_kept_once_for_the_whole_state(condition, expected):
    scene = {"scene_id":"scene_03", "duration":4, "title":"Result", "captions":[],
             "observable_contract":{"transition":{"cue":" two daughter duplexes held "}},
             "states":[{"state_id":"s1", "start":0, "end":4, "condition_label":condition}]}
    layout = measure_layout(scene)
    assert [(row["text"], row["start"], row["end"]) for row in layout["elements"]
            if row["zone"] == "condition"] == [(expected, 0, 4)]


def test_managed_leader_checks_the_requested_half_and_keeps_explicit_anchor():
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((870, 445, 900, 453), fill="#F19942")
    draw.rectangle((880, 251, 910, 263), fill="#8472BE")
    event = {"box":[1000, 284, 1100, 320], "center":[1050, 302]}
    obj = {"leader_side":"right", "leader":[978, 302, 940, 290]}
    assert _managed_leader_line(image, event, obj) == [998, 302, 914, 257]
    anchored = obj | {"leader":[978, 302, 908, 257]}
    assert _managed_leader_line(image, event, anchored) == anchored["leader"]


def test_named_label_waits_for_its_own_painted_color(tmp_path):
    layout = allocate_label_slots([{"id":"upper", "text":"Mark", "side":"left", "target":[355, 290]}])
    objects = [{"id":"upper", "role":"track"} | layout["upper"]]
    ir = {"archetype":"fixture", "label_events":[{"target_id":"upper", "text":"  MARK  ", "start_frac":0}]}
    scene = {"duration":1, "entity_style_guide":[{"entity":"Mark", "color":"#D2691E"}]}

    def frame(draw, registry, t):
        draw.rectangle((380, 253, 900, 263), fill="#2E5EAA")
        if t:
            draw.rectangle((380, 280, 392, 285), fill="#D2691E")

    renderer = compile_scene(ir, scene, tmp_path, SimpleNamespace(relative=str), {"objects":objects}, frame)
    assert renderer.registry["events"][0]["target_color"] == "#D2691E"
    assert renderer.image(0).info["aligned_managed_leaders"]["upper"] is None
    assert renderer.image(.25).info["aligned_managed_leaders"]["upper"][-2:] == [376, 282]


def test_frozen_renderer_aligns_label_tips_on_decoded_frames(tmp_path, separation_registry):
    plugin = separation_registry.plugins["paired_rung_separation_docking_growth"]
    ir = plugin.example_specs["default"] | {
        "separation":[0, 1], "separation_window":[0, .8],
        "attachment":[0, 0], "attachment_window":[0, 1],
        "growth":[0, 0], "growth_window":[0, 1],
        "label_events":[{"target_id":key, "text":f"{key.title()} track", "start_frac":0}
                        for key in ("upper", "lower")],
    }
    scene = dict(archetype=plugin.name, title="Tracks separate", duration=3, captions=[],
                 flow_layout=True, measured_diagram=True)
    compiled = plugin.compile(ir, scene, tmp_path, SimpleNamespace(relative=str))
    raw = compiled.render(tmp_path)
    samples = Samples(raw)
    try:
        tips = []
        for at in (.25, .95):
            image = samples.frame(at)
            index = round(at * (samples.count - 1))
            roi = build_stage_roi_mask(image.shape, compiled.registry, index)
            leader = mask(image, "#AABBCB", tolerance=27)
            reference = mask(image, ir["colors"]["reference"], tolerance=27)
            current = []
            for section in (slice(238, 360), slice(360, 480)):
                _, xs = np.nonzero(leader[section, 300:380])
                tip_x = 300 + int(xs.max())
                tip_y = np.flatnonzero(leader[section, tip_x]).mean() + section.start
                track_y = np.flatnonzero(reference[section, 380]).mean() + section.start
                assert 374 <= tip_x <= 378
                assert abs(tip_y - track_y) <= 12
                assert not leader[section, 380:390].any()
                assert not roi[round(tip_y), tip_x]
                assert roi[round(track_y), 380]
                current.append(tip_y)
            tips.append(current)
        assert tips[0][0] - tips[1][0] > 30
        assert tips[1][1] - tips[0][1] > 30
    finally:
        samples.cap.release()
    movie, layout = OverlayComposer().compose(scene, raw, scene["duration"], tmp_path)
    report = l0_check(movie, raw, scene["duration"], layout, registered_audit=plugin.audit_l0)
    assert report["passed"], report
    assert report["overlap_count"] == report["out_of_bounds_count"] == 0
