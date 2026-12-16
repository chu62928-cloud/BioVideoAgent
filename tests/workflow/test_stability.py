import json as json_codec
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import requests

from biology_expert.planning import validation as plan_validation
from biology_expert.workflows import lesson as lesson_module
from biology_expert.agents import planner as scene_plan
from biology_expert.state import digest
from biology_expert.models.gateway import CallLedger
from biology_expert.workflows.artifacts import load, save
from biology_expert.renderers.wan_visual_engine import (
    WanVisualEngine, compact_wan_negative_prompt, compact_wan_prompt,
)


def test_stitch_validates_against_frozen_storyboard_duration_not_cli_upper_bound(tmp_path, monkeypatch):
    run = lesson_module.LessonRun(tmp_path, {"duration": 24, "duration_range": [18, 24], "budget": 30})
    scenes = [{"scene_id": f"scene_{i+1:02}", "start": i * 5, "duration": 5,
               "title": "Renal tubule transport"} for i in range(4)]
    board = tmp_path / "storyboard.json"
    save(board, {"scenes": scenes, "total_duration": 20})
    monkeypatch.setattr(run, "missing_scene_card", lambda _: tmp_path / "clip.mp4")
    monkeypatch.setattr("biology_expert.workflows.assembly.ffmpeg", lambda *args: args[-1].write_bytes(b"video"))
    monkeypatch.setattr("biology_expert.workflows.assembly.contact_sheet", lambda *args, **kwargs: None)
    media = {"width": 1280, "height": 720, "fps": "30/1", "duration": 20}
    monkeypatch.setattr("biology_expert.workflows.assembly.probe", lambda _: media)
    assert run.stitch(scenes)[1]["duration"] == 20
    media["duration"] = 18
    with pytest.raises(ValueError, match="differ from the plan"):
        run.stitch(scenes)
    save(board, {"scenes": scenes, "total_duration": 24})
    with pytest.raises(ValueError, match="Frozen storyboard total_duration"):
        run.stitch(scenes)


def test_wan_prompt_compaction_deduplicates_enforces_length_caps_and_logs_400_body(tmp_path, monkeypatch):
    action = "The synaptic vesicle glides to the inner boundary and settles at the docking site"
    morphology = ", ".join(f"rounded synaptic vesicle outline with visible interface segment {i}" for i in range(35))
    exclusions = [f"stray decorative texture on outline segment {i}" for i in range(30)]
    camera = "Pure dark clean background. Pure dark scientific studio background. Orthographic 2D flat vector."
    assert len(morphology) > 1400 and len(", ".join(exclusions)) > 650
    condensed = compact_wan_prompt(camera + action + ". " + morphology)
    assert action in condensed and len(condensed) <= 750
    assert condensed.lower().count("background") == 1
    assert compact_wan_prompt("Orthographic 2D flat vector. orthographic 2d flat vector") == "Orthographic 2D flat vector"
    assert compact_wan_negative_prompt("Blur, blur, glare") == "Blur, glare"

    spec = {"entity_morphology": morphology, "single_motion_action": action, "camera_and_lighting": camera,
            "negative_constraints": exclusions, "no_text_constraint": True}
    scene = {"scene_id": "scene_01", "modality_route": scene_plan.GENERATIVE, "duration": 5,
             "visual_scale": scene_plan.MICRO, "title": "Synaptic vesicle docking"}
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-test")
    monkeypatch.setenv("WAN_WORKSPACE_ID", "offline-test")
    ledger = CallLedger(tmp_path)
    run = lesson_module.LessonRun(tmp_path, {"budget": 30}, SimpleNamespace(ledger=ledger))
    key = tmp_path / "approved.png"
    key.write_bytes(b"offline fixture")
    approval = {"passed": True, "spatial_topology_pass": True, "keyframe_sha256": digest(key)}
    monkeypatch.setattr(run, "approved_keyframe", lambda _: (key, approval))
    monkeypatch.setattr(run.compiler, "compile", lambda *args: spec)
    monkeypatch.setattr(run, "fallback", lambda *args, **kwargs: ("DEGRADED_STATIC", key))

    body = {"code": "InvalidParameter", "message": "Prompt length exceeded: " + "detail " * 100,
            "request_id": "offline-request"}
    payloads = []

    def reject(_url, *, json, **_kwargs):
        payloads.append(json)
        response = requests.Response()
        response.status_code = 400
        response._content = json_codec.dumps(body).encode()
        return response

    monkeypatch.setattr(run.wan.session, "post", reject)
    image = run.wan.image_request(scene, spec)
    assert len(image["input"]["messages"][0]["content"][0]["text"]) <= 750
    assert len(image["parameters"]["negative_prompt"]) <= 450
    folder = tmp_path / "initial"
    run.generate_visual(scene, {}, folder, None)
    assert len(payloads) == 2
    for index, cap in enumerate((750, 550), 1):
        prompt = payloads[index-1]["input"]["prompt"]
        assert action in prompt and len(prompt) <= cap and prompt.lower().count("background") == 1
        evidence = load(folder / f"i2v_{index}/rejected.json")
        row = ledger.rows[index-1]
        for record in (evidence, row):
            assert record["provider_code"] == body["code"]
            assert record["provider_message"] == body["message"]
            assert record["provider_request_id"] == body["request_id"]
            assert record["prompt_chars"] == len(prompt)
            assert record["http_status"] == 400
        assert row["negative_prompt_chars"] == 0


def test_palette_contrast_guard_rejects_black_on_dark_and_low_contrast_adjacent_layers():
    scene = {"title": "Synaptic vesicle coat and vesicle membrane and interior matrix"}
    styles = [{"entity": "vesicle coat", "geometry": "curved shell", "layer_order": 1, "color": "#000000"},
              {"entity": "vesicle membrane", "geometry": "rounded inner edge", "layer_order": 2, "color": "#1F7A1F"},
              {"entity": "interior matrix", "geometry": "inner disk", "layer_order": 3, "color": "#2A852A"}]
    original = {"entity_style_guide": styles, "scenes": [scene]}
    normalized, changes = scene_plan._normalize_plan(original)
    palette = [item["color"] for item in normalized["entity_style_guide"]]
    assert {item["reason"] for item in changes} == {"dark_background_luminance", "adjacent_layer_contrast"}
    assert all(plan_validation._color_metrics(color)[0] >= .14 for color in palette)
    assert all(plan_validation._layer_contrast(a, b) for a, b in zip(palette, palette[1:]))
    assert original["entity_style_guide"][0]["color"] == "#000000"
    assert scene_plan._normalize_plan(normalized) == (normalized, [])


def test_macro_prompt_sanitizer_removes_camera_and_macro_triggers(tmp_path):
    spec = {"entity_morphology": "A DSLR tripod near a whole salamander",
            "single_motion_action": "The salamander slowly extends its forelimb",
            "camera_and_lighting": "A fixed macro studio camera frames it with zoomed in close-up lighting and lens",
            "negative_constraints": []}
    scene = {"visual_scale": scene_plan.MACRO, "title": "Whole salamander"}
    engine = WanVisualEngine(CallLedger(tmp_path))
    key = tmp_path / "first.png"
    key.write_bytes(b"offline fixture")
    image = engine.image_request(scene, spec)
    for prompt in (image["input"]["messages"][0]["content"][0]["text"],
                   engine.video_request(scene, spec, key)["input"]["prompt"]):
        assert not re.search(r"\b(?:camera|macro|dslr|tripod|lens|zoomed in|close-up)\b", prompt, re.I)
        assert "top apex and bottom base" in prompt and "all four sides" in prompt
    assert "camera, tripod, photography equipment, cropped base, cut off bottom, tight close-up" in (
        image["parameters"]["negative_prompt"])


def test_diagram_followup_receives_prior_runtime_error_pitfalls_after_rollback(tmp_path, monkeypatch):
    run = lesson_module.LessonRun(tmp_path, {"budget": 30})
    scene = {"scene_id": "scene_01", "modality_route": scene_plan.DIAGRAM, "title": "Ion movement in a nephron"}
    base = tmp_path / "scenes/scene_01/preflight_repair"
    base.mkdir(parents=True)
    (base / "lesson.py").write_text("verified code")
    failure = base.parent / "l1_repair"
    save(failure / "evaluation.json", {"defect_category": "CODE", "actionable_fix": "IndexError: list index out of range"})
    (failure / "probe.log").write_text("│ ❱ 94 │   │   movers.remove(movers[i])  │\n"
                                       "IndexError: list index out of range\n", encoding="utf-8")
    captured = {}
    monkeypatch.setattr("biology_expert.workflows.scene_review.scene_context", lambda *_: {})

    def repair(prompt, inputs, prior, *_):
        captured.update(prompt=prompt, inputs=inputs, prior=prior)
        raise ValueError("offline fixture stops before rendering")

    monkeypatch.setattr(run, "generate_distinct_repair", repair)
    folder = base.parent / "diagram_followup"
    run.evaluate(scene, {}, folder, {"attempt": run.relative(base), "actionable_fix": "Show net transport"}, "manim")
    errors = captured["inputs"]["prior_repair_errors"]
    assert errors == load(folder / "prior_repair_errors.json")
    assert errors[0]["exception"] == "IndexError: list index out of range"
    assert "movers.remove(movers[i])" in errors[0]["source_line"]
    assert captured["prior"] == "verified code"
    assert "prior_repair_errors" in captured["prompt"] and ".animate.move_to" in captured["prompt"]


def test_no_topic_hardcoding_in_prompts_and_code():
    root = Path(__file__).resolve().parents[2]
    sources = [root / "generate_biology_video.py", *(root / "src/biology_expert").rglob("*.py")]
    banned = re.compile(r"\b(?:plant cells?|vacuoles?|plasmolysis|turgor|wilting|potted plants?|"
                        r"flowerpots?|synaptic vesicles?|salamanders?|nephrons?)\b|"
                        r"植物细胞|液泡|质壁分离|膨压|萎蔫|盆栽|花盆", re.I)
    assert not [path for path in sources if banned.search(path.read_text(encoding="utf-8"))]
