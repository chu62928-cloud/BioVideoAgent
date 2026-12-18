from types import SimpleNamespace

import pytest

from biovideoagent.models.clients.client import resolve_api_config
from biovideoagent.rendering.diagram_renderer import diagram_prompt, validate_manim
from biovideoagent.workflows.lesson import LessonRun, repair_route
from biovideoagent.planning.guidance import GENERATIVE
from biovideoagent.state import digest
from biovideoagent.models.gateway import BudgetExhausted, CallLedger
from biovideoagent.rendering.plugins.wan_visual_engine import review_keyframe


def test_api_config_precedence_and_checked_paths(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    nested = root / "Code2Video/src/api_config.json"
    nested.parent.mkdir(parents=True)
    shared = tmp_path / "shared/api_config.json"
    shared.parent.mkdir()
    monkeypatch.delenv("BIOVIDEO_API_CONFIG", raising=False)
    with pytest.raises(FileNotFoundError) as failure:
        resolve_api_config(root)
    assert str(nested) in str(failure.value) and str(shared) in str(failure.value)
    shared.write_text("{}")
    assert resolve_api_config(root) == shared
    nested.write_text("{}")
    assert resolve_api_config(root) == nested
    direct = root / "api_config.json"
    direct.write_text("{}")
    assert resolve_api_config(root) == direct
    outside = tmp_path / "chosen.json"
    outside.write_text("{}")
    monkeypatch.setenv("BIOVIDEO_API_CONFIG", str(outside))
    assert resolve_api_config(root) == outside


SKELETON = """from manim import *
from math import sqrt
class Demo(Scene):
    def construct(self):
        values = [sqrt(i) if i % 2 else 0 for i in range(4)]
        values.append(4)
        for value in values:
            self.add(Dot(point=[value, 0, 0]))
"""


def test_manim_accepts_safe_expressions_and_prompt_agrees():
    assert validate_manim(SKELETON) == "Demo"
    prompt = diagram_prompt()
    assert all(token in prompt for token in ("IfExp", "ListComp", "While", "background_color",
                                              "open", "from manim import *"))
    for act in (
        "self.camera.background_color = '#101820'", "open('data')",
        "eval('1+1')", "exec('x = 1')", "os.getcwd()", "subprocess.run([])",
        "while True:\n            pass", "Polygon().get_area()",
    ):
        with pytest.raises(ValueError, match="Unsupported Manim"):
            validate_manim(SKELETON + "        " + act)


def test_qwen_limits_are_independent_and_count_failed_calls(tmp_path):
    budget = CallLedger(tmp_path, overrides={"keyframe_review_limit": 2, "qwen_limit": 10,"video_review_limit":2})
    send = lambda _: ({}, None, {})
    scene_id = "scene_03"
    for _ in range(2):
        budget.call("qwen", "keyframe_review", scene_id, {}, send)
    assert budget.remaining("qwen", scene_id, "keyframe_review") == 0
    assert budget.remaining("qwen", scene_id, "l1_review") == 2
    budget.call("qwen", "l1_review", scene_id, {}, send)
    def error(_):
        raise RuntimeError("fixture")
    with pytest.raises(RuntimeError):
        budget.call("qwen", "l1_review", scene_id, {}, error)
    with pytest.raises(BudgetExhausted):
        budget.call("qwen", "l1_review", scene_id, {}, send)
    assert budget.remaining("qwen") == 6
    budget.record_reuse("scene_01", {"video_sha256": "digest"}, "scene_01")
    assert CallLedger(tmp_path, overrides={"keyframe_review_limit": 2, "qwen_limit": 10,"video_review_limit":2}).remaining("qwen") == 6


def test_wan_repair_uses_feedback_before_static_fallback(tmp_path, monkeypatch):
    scene = {"scene_id": "scene_03", "modality_route": GENERATIVE, "duration": 6}
    before = {"actionable_fix": "Hold the restored dimple", "attempt": "old"}
    key = tmp_path / "first.png"
    key.write_bytes(b"fixture")
    result = tmp_path / "repaired.mp4"
    result.write_bytes(b"fixture")
    ledger = CallLedger(tmp_path)
    run = LessonRun(tmp_path, {"budget": 30}, SimpleNamespace(ledger=ledger))
    review = {"passed": True, "spatial_topology_pass": True, "keyframe_sha256": digest(key)}
    monkeypatch.setattr(run, "approved_keyframe",
                        lambda path: (key, review) if path.name == "old" else (None, None))
    monkeypatch.setattr(run.compiler, "compile", lambda _path, _scene, _facts, feedback: {"feedback": feedback})
    monkeypatch.setattr(run, "fallback", lambda *args: pytest.fail("Premature downgrade"))
    calls = []
    def generated(_scene, spec, actual, approval, _folder):
        calls.append((spec["feedback"], actual, approval))
        return result
    monkeypatch.setattr(run.wan, "motion", generated)
    monkeypatch.setattr("biovideoagent.workflows.visuals.probe", lambda _: {"duration": 5})
    monkeypatch.setattr("biovideoagent.agents.reviewer.media_metrics",
                        lambda _: {"motion_score": .2, "jump_times": []})
    assert repair_route("MORPHOLOGY", scene) == "visual_spec"
    assert run.generate_visual(scene, {}, tmp_path / "repair", before, repair=True) == ("WAN_I2V", result)
    assert calls == [("Hold the restored dimple", key, review)]
    assert run.needs_topology_revision({"actionable_fix": "Cell outside the vessel"})


@pytest.mark.parametrize("flag", [False, None, "true"])
def test_keyframe_topology_must_be_boolean_true(tmp_path, flag):
    image = tmp_path / "keyframe.png"
    image.write_bytes(b"image")
    scene = {"scene_id": "scene_03", "observable_contract": {
        "initial_state": "Red blood cell inside capillary lumen", "forbidden_errors": []}}
    def vision(stage, prompt, *_, context):
        assert stage == "keyframe_review"
        assert "For a stated containment or connection" in prompt
        return {"morphology_pass": True, "no_embedded_text_pass": True, "spatial_topology_pass": flag}
    models = SimpleNamespace(vision=vision)
    assert not review_keyframe(models, scene, {"entity_morphology": "red cell"}, image)["passed"]


def test_static_fallback_refuses_available_i2v(tmp_path):
    budget = CallLedger(tmp_path)
    run = LessonRun(tmp_path, {"budget": 30}, SimpleNamespace(ledger=budget))
    with pytest.raises(ValueError, match="exhausted I2V"):
        run.fallback("scene_03", {"duration": 6}, tmp_path / "static", tmp_path / "key.png", "failure")
