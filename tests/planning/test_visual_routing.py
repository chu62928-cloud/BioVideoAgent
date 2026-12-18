import json

import pytest

from biovideoagent.workflows import lesson as product
from biovideoagent.workflows.lesson import LessonRun
from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
from biovideoagent.state import digest
from biovideoagent.workflows.artifacts import save


@pytest.mark.parametrize("measured", [False, True])
def test_real_frame_route_recommends_generation_independently_of_measurement_capability(tmp_path, monkeypatch, measured):
    scene = {"scene_id": "s", "modality_route": DIAGRAM, "duration": 5, "design": "A folded sheet",
             "observable_contract": {"relations": [{"kind": "contact"}] if measured else []}}
    board = {"scenes": [scene], "max_generative_scenes": 1}
    folder = tmp_path / "scenes/s/initial"
    folder.mkdir(parents=True)
    video = folder / "scene.mp4"
    video.write_bytes(b"verified clip")
    (folder / "model_lesson.py").write_text("folded_outline")
    ref = tmp_path / "reference.jpg"
    ref.write_bytes(b"matching reference")
    before = {"attempt": "scenes/s/initial", "video": "scenes/s/initial/scene.mp4",
              "video_sha256": digest(video), "render_mode": "MANIM", "passed": False, "actionable_fix": "overlap",
              "l0": {"in_canvas": {"issues": [{"type": "structure_occlusion"}]}}}
    save(folder / "evaluation.json", before)
    run = LessonRun(tmp_path, {"duration": 5, "backend": "auto", "budget": 15})
    run.state.commit("s", before)
    monkeypatch.setattr("biovideoagent.workflows.routing.scoped_references", lambda *args: [ref])

    def sample(movie, scene, target):
        assert movie == video
        target.write_bytes(b"sampled actual frames")
        return target

    def inspect(purpose, prompt, image, sid, *, context, references):
        assert image.read_bytes() == b"sampled actual frames" and references == [ref]
        assert context["drawing_script"] == "folded_outline"
        assert "structure_occlusion" in json.dumps(context["attempts"])
        assert "folded_outline" not in prompt and "structure_occlusion" not in prompt
        return {"decision": "TRY_WAN", "reason": "shape", "physical_action": "folds",
                "failed_attempt": before["attempt"]}

    monkeypatch.setattr("biovideoagent.workflows.routing.sample_sheet", sample)
    monkeypatch.setattr(run.models, "vision", inspect)
    monkeypatch.setattr("biovideoagent.workflows.routing.validate_plan", lambda board, *args, **kw: board)
    monkeypatch.setattr(run, "ask", lambda *args: {"decision": "PASS", "blocker_issues": []})
    rendered = []

    def evaluate(candidate, *args):
        rendered.append(candidate["modality_route"])
        return {"render_mode": "WAN_I2V", "passed": True, "l0": {"passed": True}, "l1": {"verdict": "PASS"}}

    monkeypatch.setattr(run, "evaluate", evaluate)
    run.try_generated_replacements(board, {"claims": []}, [])
    assert rendered == ([] if measured else [GENERATIVE])
    saved = next((folder.parent).glob("renderer_switch_*/*ability.json"), None)
    if measured:
        saved = next(folder.parent.glob("renderer_switch_*/manim_only.json"))
        assert "WAN_UNAVAILABLE" in (tmp_path / "trajectory.jsonl").read_text()
    choice = json.loads(saved.read_text())
    assert choice["frames_sha256"] == digest(saved.parent / "route_frames.jpg")
    assert choice["video_sha256"] == digest(video) and choice["reference_sha256"] == [digest(ref)]


def test_planning_blocks_a_relation_that_freeform_and_generated_cannot_measure():
    from biovideoagent.planning.audit import renderer_measurement_conflicts
    contract = {"relations": [{"id": "boundary1", "kind": "separation"}], "presentation": {"renderer": "freeform"}}
    scene = {"scene_id": "s", "modality_route": DIAGRAM, "observable_contract": contract}
    for route in (DIAGRAM, GENERATIVE):
        assert "boundary1" in renderer_measurement_conflicts({"scenes": [scene | {"modality_route": route}]})[0]
    contract["presentation"]["renderer"] = "compiled"
    assert renderer_measurement_conflicts({"scenes": [scene]}) == []


def test_reference_scale_blocks_mislabeled_organ_diagram_even_after_text_approval(tmp_path, monkeypatch):
    run = LessonRun(tmp_path, {"budget": 15})
    run.morphology_report = {"visual_morphology_reference": ["reference"]}
    scene = {"scene_id": "s", "visual_scale": "micro_cellular"}
    context = {"current_proposal": {"scenes": [scene]}}
    evidence = {"scenes": [{"scene_id": "s", "depicted_scale": "organ_or_organism"}]}
    monkeypatch.setattr(run, "plan_renderer_evidence", lambda payload: payload | {"renderer_evidence": evidence})
    monkeypatch.setattr(run.models, "ask", lambda *args: {"decision": "PASS", "blocker_issues": []})
    assert run.ask("scene_plan_review", "review", context)["decision"] == "REVISE"
    scene.pop("visual_scale")
    assert run.ask("scene_plan_review", "review", context)["decision"] == "PASS"
