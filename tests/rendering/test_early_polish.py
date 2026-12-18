import argparse
import subprocess
import sys
from types import SimpleNamespace

import pytest

from biovideoagent.rendering.diagram_renderer import diagram_prompt, validate_manim
from biovideoagent.agents.reviewer import critic
from biovideoagent.models.gateway import CallLedger, add_limit_arguments, limit_overrides
from biovideoagent.planning.visual_spec import VisualSpecCompiler
from biovideoagent.rendering.plugins.wan_visual_engine import WanVisualEngine

VESSEL = {"scene_id": "scene_03", "modality_route": "GENERATIVE_VISUAL",
          "observable_contract": {"claim_ids": ["C1"], "initial_state": "A red cell inside a vessel"}}
FACTS = {"claims": [{"id": "C1", "statement": "The red cell changes shape."}]}
SPEC = {"entity_morphology": "A red cell", "single_motion_action": "A stretch",
        "camera_and_lighting": "Locked camera", "no_text_constraint": True,
        "negative_constraints": ["no jagged cyan fragments"]}


def test_wan_parameters_physically_separate(tmp_path):
    engine = WanVisualEngine(CallLedger(tmp_path))
    key = tmp_path / "keyframe.png"
    key.write_bytes(b"fixture")
    image = engine.image_request(VESSEL, SPEC)
    positive = image["input"]["messages"][0]["content"][0]["text"]
    assert SPEC["entity_morphology"] in positive
    assert "jagged cyan" not in positive
    assert "text, labels" in image["parameters"]["negative_prompt"]
    assert "jagged cyan" in image["parameters"]["negative_prompt"]
    image_generic = engine.image_request({}, SPEC)
    assert image_generic["input"]["messages"][0]["content"][0]["text"].count(
        "Show only the required initial state.") == 0
    video = engine.video_request(VESSEL, SPEC, key)
    assert "negative_prompt" not in video["input"] and "negative_prompt" not in video["parameters"]
    assert "jagged cyan" not in video["input"]["prompt"]
    assert SPEC["single_motion_action"] in video["input"]["prompt"] and "detached" not in video["input"]["prompt"]


def test_duplicate_preflight_stops_before_second_review(tmp_path):
    calls = []
    def ask(purpose, instruction, context):
        calls.append(purpose)
        if purpose == "visual_spec":
            return SPEC | {"entity_morphology": " A   RED CELL " if "previous_attempt" in context else "A red cell"}
        assert context["phase"] == "initial"
        assert "Ignore motion, final state and duration" in instruction
        assert "final second" not in context["actual_positive_prompt"]
        return {"decision": "REVISE", "actionable_fix": "Recheck composition"}
    spec = VisualSpecCompiler(ask).compile(tmp_path, VESSEL, FACTS, phase="initial")
    assert spec["no_text_constraint"]
    assert calls == ["visual_spec", "visual_preflight", "visual_spec"]
    assert (tmp_path / "preflight_initial_limit.json").exists()


def test_manim_label_container_and_numpy_are_bounded():
    code = """from manim import *
import numpy as np
class Lesson(Scene):
    def construct(self):
        values = list()
        values.append(0)
        for index, value in enumerate(values):
            self.add(Dot(point=np.array([index, value, 0])))
        self.add(Text("Sphere"))
"""
    assert validate_manim(code, labels=["Sphere"]) == "Lesson"
    assert "numpy may be imported as np" in diagram_prompt()
    with pytest.raises(ValueError, match="label"):
        validate_manim(code)
    with pytest.raises(ValueError, match="Unsupported Manim"):
        validate_manim(code.replace("np.array", "np.load"), labels=["Sphere"])
    with pytest.raises(ValueError, match="Only allowed"):
        validate_manim(code.replace("import numpy as np", "import os"), labels=["Sphere"])


@pytest.mark.parametrize("clarity", [True, False, None])
def test_diagram_clarity_is_required_but_labels_are_allowed(tmp_path, clarity):
    image = tmp_path / "sheet.jpg"
    image.write_bytes(b"fixture")
    scene = VESSEL | {"modality_route": "PROGRAMMATIC_DIAGRAM", "diagram_labels": ["Sphere", "O₂"]}
    def vision(_purpose, prompt, *_args, system_prompt, diagram):
        assert "labels and a small legend are allowed and required" in system_prompt
        assert "opening tile around 0.15s" in system_prompt
        return {"verdict": "PASS", "morphology_pass": True, "mechanism_pass": True,
                "visual_clarity_pass": clarity}
    reviewed = critic(SimpleNamespace(vision=vision), scene, FACTS, image, image)
    assert (reviewed["verdict"] == "PASS") is (clarity is True)


def test_cli_and_ledger_accept_configuration_overrides(tmp_path):
    parser = argparse.ArgumentParser()
    add_limit_arguments(parser)
    overrides = limit_overrides(parser.parse_args(
        "--keyframe-review-limit 4 --video-review-limit 3 --wan-t2i-limit 7 --wan-i2v-limit 5 --qwen-limit 14".split()))
    ledger = CallLedger(tmp_path, overrides=overrides)
    assert ledger.remaining("qwen", "scene_03", "keyframe_review") == 4
    assert ledger.remaining("qwen", "scene_03", "l1_review") == 3
    assert ledger.remaining("wan_t2i") == 7 and ledger.remaining("wan_i2v") == 5
    from json import loads
    output = subprocess.check_output([sys.executable, "-m", "biovideoagent",
        "--request", "diagram", "--output", str(tmp_path), "--dry-run", "--keyframe-review-limit", "5"],
        text=True)
    assert loads(output)["budget_overrides"] == {"keyframe_review_limit": 5}
