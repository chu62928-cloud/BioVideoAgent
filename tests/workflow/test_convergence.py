import json
import subprocess
import sys
from pathlib import Path

import pytest

from biology_expert.canvas_geometry import frame_sample_times, implausible_duration, needs_timeline_padding
from biology_expert.rendering.diagram_renderer import STANDARD_IMPORTS, validate_manim
from biology_expert.agents.reviewer import critic
from biology_expert.models.gateway import CallLedger, decode_diagram_response
from biology_expert.planning.visual_spec import VisualSpecCompiler

ROOT = Path(__file__).resolve().parents[2]
SCENE = {"scene_id": "scene_01", "duration": 6,
         "modality_route": "GENERATIVE_VISUAL", "observable_contract": {"claim_ids": ["a"]}}
FACTS = {"claims": [{"id": "a", "statement": "A target moves."}]}
CODE = """from manim import *
def _width(angle):
    return cos(angle)
class Lesson(Scene):
    def _point(self, angle):
        return np.array([cos(angle), sin(angle), 0])
    def construct(self):
        point = self._point(pi)
        self.add(Dot(point * _width(pi)))
"""


def test_timing_clamps_samples_and_keeps_extreme_duration_blocking():
    assert needs_timeline_padding(5.7, 6)
    assert not needs_timeline_padding(5.98, 6)
    assert frame_sample_times([-1, 0, 2, 5.9, 6], 5.8) == [0.0, 2, 5.75]
    assert all(not implausible_duration(actual, 6) for actual in (5.7, 5.9, 6.5, 6.8))
    assert implausible_duration(2.99, 6)
    assert implausible_duration(9.61, 6)


def test_wrapper_skips_zero_wait_and_pads_a_short_scene():
    pytest.importorskip("manim")
    from types import SimpleNamespace

    from biology_expert.rendering.canvas_probe import CanvasAuditMixin

    class ModelScene:
        renderer = SimpleNamespace(time=0.0)

        def construct(self):
            self.wait(0)
            self.wait(-0.1)
            self.wait(5.7)

        def wait(self, duration):
            assert duration > 0
            self.renderer.time += duration

    class AuditedScene(CanvasAuditMixin, ModelScene):
        _audit_duration = 6
        _audit_skipped_waits = 0

    scene = AuditedScene()
    scene.construct()
    assert scene._audit_skipped_waits == 2
    assert scene._audit_authored_duration == 5.7
    assert scene.renderer.time == pytest.approx(6.0)


def test_extracts_json_and_fenced_python_with_prose():
    obj = json.dumps({"code": CODE})
    assert decode_diagram_response("Here is the revision:\n" + obj + "\nDone.")["code"] == CODE
    fence = chr(96) * 3
    for language in ("python", ""):
        raw = "Safe candidate\n" + fence + language + "\n" + CODE + fence + "\nFinished."
        assert decode_diagram_response(raw)["code"] == CODE
    marker = "<｜end▁of▁thinking｜>"
    assert decode_diagram_response('{"code":"draft"}\n' + marker + obj)["code"] == CODE
    with pytest.raises(ValueError, match="multiple code objects"):
        decode_diagram_response(obj + "\n" + obj)


def test_pure_private_manim_helper_and_runtime_math():
    assert validate_manim(CODE) == "Lesson"
    pytest.importorskip("manim")
    namespace = {}
    exec(STANDARD_IMPORTS + CODE, namespace)
    assert namespace["Lesson"]._point(None, namespace["pi"]).tolist() == pytest.approx([-1, 0, 0])
    with pytest.raises(ValueError, match="Pure helper"):
        validate_manim(CODE.replace("cos(angle), sin(angle)", 'self.wait(1), sin(angle)'))
    with pytest.raises(ValueError):
        validate_manim(CODE.replace("self._point(pi)", "self._setup(pi)"))


@pytest.mark.parametrize("fields", [{}, {"single_motion_action": ""}])
def test_static_visual_spec_accepts_omitted_or_empty_motion(tmp_path, fields):
    static = {"entity_morphology": "One specimen", "camera_and_lighting": "Fixed side lighting",
              "negative_constraints": ["no watermark"], "no_text_constraint": True, **fields}

    def ask(name, prompt, context):
        return static if name == "visual_spec" else {"decision": "PASS"}

    compiler = VisualSpecCompiler(ask)
    assert compiler.compile(tmp_path, SCENE, FACTS, phase="initial")["single_motion_action"] == ""
    with pytest.raises(ValueError, match="No valid structured"):
        compiler.compile(tmp_path / "motion", SCENE, FACTS, phase="motion")


@pytest.mark.parametrize("purpose", ["l1_review", "l2_review"])
def test_review_alias_recovery_keeps_explicit_failures(tmp_path, purpose):
    class Models:
        def vision(self, requested, prompt, sheet, scene_id):
            assert requested == purpose
            assert "no_embedded_text_pass:bool" in prompt and "Return no_embedded_text_pass" not in prompt
            return reply

    video = tmp_path / "candidate.mp4"
    video.write_bytes(b"artifact")
    sheet = tmp_path / "contact.jpg"
    reply = {"verdict": "PASS", "morphology_pass": True, "mechanism_pass": True,
             "return_no_embedded_text_pass": True}
    report = critic(Models(), SCENE, FACTS, sheet, video, purpose)
    assert report["verdict"] == "PASS"
    assert report["checks"]["no_embedded_text_pass"] is True
    assert report["review_key_normalization"]["aliases"] == {
        "return_no_embedded_text_pass": "no_embedded_text_pass"
    }
    reply["return_no_embedded_text_pass"] = False
    assert critic(Models(), SCENE, FACTS, sheet, video, purpose)["verdict"] == "REVISE"
    reply["no_embedded_text_pass"] = True
    conflict = critic(Models(), SCENE, FACTS, sheet, video, purpose)
    assert conflict["verdict"] == "UNCERTAIN" and conflict["review_key_normalization"]["conflicts"]


def test_no_topic_specific_anatomy_in_common_prompts():
    for path in (ROOT / "src" / "biology_expert").rglob("*.py"):
        body = path.read_text().casefold()
        assert all(word not in body for word in ("anucleate", "nucleus-like inner ring", "anucleated")), path


def test_automatic_preview_omits_internal_version(tmp_path):
    command = [sys.executable, str(ROOT / "generate_biology_video.py")]
    assert "v6" not in subprocess.check_output(command + ["--help"], text=True).casefold()
    preview = json.loads(subprocess.check_output(command + [
        "--request", "Show energy transfer.", "--budget", "75", "--duration", "15",
        "--output", str(tmp_path), "--dry-run"], text=True))
    assert "engine" not in preview and preview["external_video_submission"] is False
    assert preview["budget"] == 75 and preview["render_strategy"] == "auto"
    assert not (tmp_path / "task.json").exists()


def test_resume_inherits_configuration_and_preserves_budgets(tmp_path):
    task = {"request": "Explain one general mechanism.", "duration": 24, "audience": "novice",
            "language": "en", "backend": "auto", "workflow": "agent", "budget": 35,
            "engine": "v6", "require_mixed": False, "scene_max_duration": 6,
            "budget_overrides": {"wan_t2i_limit": 6, "wan_i2v_limit": 4, "qwen_limit": 12}}
    (tmp_path / "task.json").write_text(json.dumps(task))
    command = [sys.executable, str(ROOT / "generate_biology_video.py"), "--dry-run", "--resume",
               "--output", str(tmp_path)]
    resumed = subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads(resumed.stdout) == task | {"external_video_submission": False}
    changed = subprocess.run(command + ["--duration", "30"], capture_output=True, text=True)
    assert changed.returncode != 0 and "differs from task.json in: duration" in changed.stderr
    ledger = CallLedger(tmp_path, task["budget"], task["budget_overrides"])
    assert ledger.caps == {"deepseek": 35, "wan_t2i": 6, "wan_i2v": 4, "qwen": 12}
    assert ledger.remaining("qwen", "scene_01", "keyframe_review") == 3
    assert ledger.remaining("qwen", "scene_01", "l1_review") == 4


def test_missing_scene_never_qualifies_for_release(tmp_path, monkeypatch):
    import biology_expert.workflows.lesson as product

    candidate = tmp_path / "accepted.mp4"
    candidate.write_bytes(b"accepted scene")
    draft_card = tmp_path / "missing-card.mp4"
    draft_card.write_bytes(b"status card")
    run = product.LessonRun(tmp_path, {"budget": 35, "duration": 12})
    run.state.data["scenes"] = {"scene_01": {
        "video": candidate.name, "video_sha256": product.digest(candidate),
        "passed": True, "l0": {"passed": True}, "l1": {"verdict": "PASS"},
    }}
    monkeypatch.setattr(run, "missing_scene_card", lambda scene: draft_card)
    monkeypatch.setattr("biology_expert.workflows.assembly.ffmpeg", lambda *args: args[-1].write_bytes(b"composed draft"))
    monkeypatch.setattr("biology_expert.workflows.assembly.probe", lambda path: {
        "width": 1280, "height": 720, "fps": "30/1", "duration": 12,
    })
    monkeypatch.setattr("biology_expert.workflows.assembly.contact_sheet", lambda *args, **kwargs: None)
    scenes = [{"scene_id": "scene_01", "start": 0, "duration": 6},
              {"scene_id": "scene_02", "start": 6, "duration": 6}]
    video, _ = run.stitch(scenes)
    assert video.name == "UNVERIFIED_DRAFT.mp4"
    assert json.loads((tmp_path / "draft_assembly.json").read_text())["placeholder_scenes"] == ["scene_02"]
