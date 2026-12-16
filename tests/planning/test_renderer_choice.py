from copy import deepcopy
from types import SimpleNamespace

import pytest

from biology_expert.rendering.diagram_ir import diagram_presentation
from biology_expert.workflows.lesson import LessonRun
from biology_expert.planning.guidance import DIAGRAM, GENERATIVE
from biology_expert.state import digest
from biology_expert.workflows.artifacts import save
from biology_expert.planning.renderer_choice import generation_available, proposed_scene


def test_shared_branching_shape_uses_freeform_before_compilation():
    sc = {"observable_contract": {"presentation": {"renderer": "compiled"}},
          "entity_style_guide": [{"entity": "port", "geometry": "branching tube"}]}
    spec, problem = diagram_presentation(sc)
    assert not problem and spec["renderer"] == "freeform" and "branched_path" in spec["required_geometry"]
    sc["observable_contract"]["entity_states"] = {"port": {"visible": False}}
    assert diagram_presentation(sc)[0]["renderer"] == "compiled"


def test_paid_choice_requires_auditable_attempt_and_preserves_contract():
    scene = {"scene_id": "s", "modality_route": DIAGRAM, "duration": 5, "design": "Opening",
             "observable_contract": {"claim_ids": ["c"]}}
    ledger = SimpleNamespace(remaining=lambda *args: 10)
    board = {"scenes": [scene], "max_generative_scenes": 1}
    choice = {"decision": "TRY_WAN", "reason": "Nonrigid surface", "physical_action": "deforms",
              "failed_attempt": "a"}
    assert generation_available(scene, board, {}, ledger)
    assert not generation_available(scene, board, {"backend": "manim"}, ledger)
    assert not generation_available(scene, board, {}, SimpleNamespace(remaining=lambda *args: 0))
    assert proposed_scene(scene, choice, []) is None
    proposed = proposed_scene(scene, choice, [{"attempt": "a"}])
    assert proposed["modality_route"] == GENERATIVE and proposed["observable_contract"] == scene["observable_contract"]


@pytest.mark.parametrize("approve", [True, False])
def test_paid_attempt_after_two_distinct_failures_only_commits_a_double_pass(tmp_path, monkeypatch, approve):
    import biology_expert.workflows.lesson as product
    sc = {"scene_id": "s", "duration": 5, "design": "Flexible body", "modality_route": DIAGRAM,
          "observable_contract": {"claim_ids": ["c"]}, "entity_style_guide": []}
    board = {"scenes": [sc], "max_generative_scenes": 1}
    run = LessonRun(tmp_path, {"backend": "auto", "duration": 18, "budget": 15})
    for i in range(2):
        folder = tmp_path / "scenes/s" / str(i)
        folder.mkdir(parents=True)
        video = folder / "scene.mp4"
        video.write_bytes(bytes([i]))
        row = {"attempt": str(folder.relative_to(tmp_path)), "render_mode": "MANIM", "passed": False,
               "l1": {"verdict": "REVISE"}, "defect_category": "MORPHOLOGY", "actionable_fix": "surface",
               "video": str(video.relative_to(tmp_path)), "video_sha256": digest(video)}
        save(folder / "evaluation.json", row)
    run.state.commit("s", row)
    monkeypatch.setattr("biology_expert.workflows.routing.validate_plan", lambda candidate,*a,**kw: deepcopy(candidate))
    monkeypatch.setattr(run, "ask", lambda purpose,*a: {"decision": "PASS", "blocker_issues": []}
                        if purpose == "scene_plan_review" else {"decision":"TRY_WAN","reason":"curvature",
                        "physical_action":"bending","failed_attempt":"scenes/s/0"})
    monkeypatch.setattr(run, "evaluate", lambda *a: {"passed": approve, "render_mode":"WAN_I2V",
                        "l0":{"passed":True},"l1":{"verdict":"PASS" if approve else "REVISE"}})
    new = run.try_generated_replacements(board, {}, [])
    assert (new["scenes"][0]["modality_route"] == GENERATIVE) == approve
    assert run.active_storyboard(board) == new


@pytest.mark.parametrize("approve", [True, False])
def test_mechanism_switch_requires_rendered_width_and_independent_pass(tmp_path, monkeypatch, approve):
    run = LessonRun(tmp_path, {"backend": "auto", "duration": 5, "budget": 10})
    rule = {"subject": "opening", "reference": "rim"}
    scene = {"scene_id":"s", "title":"Opening", "modality_route":GENERATIVE,
             "observable_contract":{"relative_width":rule}}
    board = {"scenes":[scene]}
    for i in range(2):
        folder = tmp_path / "scenes/s" / str(i)
        folder.mkdir(parents=True)
        raw = folder / "raw.mp4"
        raw.write_bytes(bytes([i]))
        row = {"attempt":str(folder.relative_to(tmp_path)), "raw":str(raw.relative_to(tmp_path)),
               "render_mode":"WAN_I2V", "relative_width":{"raw_sha256":digest(raw),"status":"REVISE","requirement":rule},
               "passed":False,"actionable_fix":"Correct reversal"}
        save(folder / "evaluation.json",row)
    run.state.commit("s", row)
    monkeypatch.setattr(run, "ask", lambda purpose,*args: {"decision":"TRY_DIAGRAM","reason":"mechanism",
        "design":"Fixed rim","labels":["rim","opening"]} if purpose=="renderer_suitability" else
        {"decision":"PASS","blocker_issues":[]})
    monkeypatch.setattr(run,"evaluate",lambda *args: {"render_mode":"MANIM","passed":approve,
        "relative_width":{"status":"PASS"},"l0":{"passed":True},"l1":{"verdict":"PASS" if approve else "REVISE"}})
    updated=run.try_diagram_replacements(board,{"claims":[]},[])
    assert (updated["scenes"][0]["modality_route"]==DIAGRAM)==approve
    assert run.active_storyboard(board)==updated


def test_named_visible_pair_requires_independent_bodies():
    scene = {"observable_contract": {}, "entity_style_guide":[
        {"entity":"left lobe", "geometry":"curved contour"}, {"entity":"right_lobe", "geometry":"curved contour"}]}
    assert diagram_presentation(scene)[0]["required_geometry"] == ["paired_bodies"]
    scene["observable_contract"]["entity_states"] = {"right_lobe":{"visible":False}}
    assert diagram_presentation(scene)[0]["renderer"] == "compiled"
