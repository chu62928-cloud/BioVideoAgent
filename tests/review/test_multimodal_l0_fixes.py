import io
from types import SimpleNamespace

import pytest
from PIL import Image

from biology_expert.canvas_geometry import inspect_frame
from biology_expert.rendering.diagram_renderer import sanitize_python_code, validate_manim
from biology_expert.agents.reviewer import l0_feedback
from biology_expert.retrieval.textbook_figures import build_morphology_reference, rank_figures
from biology_expert.models.gateway import PhaseModels
from biology_expert.workflows.artifacts import save
from biology_expert.planning.visual_spec import VisualSpecCompiler


def textbook_fixture(root):
    source = root / "chapter.txt"
    source.with_suffix(".html").write_text(
        '<figure><img src="/example.png"><figcaption>Photoreceptor cells and their anatomy</figcaption></figure>')
    save(root / "evidence.json", [{"url": "https://openstax.org/example", "evidence_id": "E", "saved_text": str(source)}])
    save(root / "research_rounds.json", [{"filters": [{"accepted": True, "evidence_id": "E"}]}])
    image = io.BytesIO()
    Image.new("RGBA", (32, 32), (140, 0, 0, 0)).save(image, "PNG")
    retriever = SimpleNamespace(get=lambda *args, **kwargs: SimpleNamespace(content=image.getvalue()))
    return retriever, {"request": "Photoreceptor cells in an organ"}, {"claims": [{"statement": "A sensory organ contains photoreceptor cells."}]}


def test_textbook_figure_rgba_white_background_and_multiscale_selection(tmp_path):
    retriever, task, facts = textbook_fixture(tmp_path)
    figures = [{"caption": caption, "alt_text": ""} for caption in (
        "Experimental apparatus with photoreceptor cells and a sensory organ", "Photoreceptor cell cross section",
        "Visible shape of the whole sensory organ", "Anatomy of photoreceptor cells")]
    assert {figures.index(row) for row in rank_figures(figures, task["request"], facts)[:2]} & {2}
    assert figures.index(rank_figures(figures, task["request"], facts)[0]) in {1, 3}
    model = SimpleNamespace(vision=lambda *a, **k: {"entities": [{"entity": "photoreceptor", "geometry": "elongated", "figure_index": 1}]})
    report = build_morphology_reference(tmp_path, task, facts, model, lambda *_: None, retriever)
    with Image.open(tmp_path / report["downloaded_figures"][0]["path"]) as output:
        assert output.getpixel((0, 0)) == (255, 255, 255)


def test_visual_morphology_reference_compact_schema_and_budget(tmp_path, monkeypatch):
    retriever, task, facts = textbook_fixture(tmp_path)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        assert kwargs["max_completion_tokens"] >= 3072
        assert "25 words" in kwargs["messages"][0]["content"][0]["text"]
        raw = 'incomplete' if len(calls) == 1 else 'Here is the result: {"entities":[{"entity":"photoreceptor","geometry":"Elongated contour","figure_index":1}]}'
        choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=raw))
        return SimpleNamespace(choices=[choice], usage=None, model="mock", model_dump_json=lambda **_: "{}")

    for key in ("DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL"):
        monkeypatch.setenv(key, "mock")
    monkeypatch.setattr("openai.OpenAI", lambda **_: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    report = build_morphology_reference(tmp_path, task, facts, PhaseModels(tmp_path, 8), lambda *_: None, retriever)
    assert len(calls) == 2
    assert report["visual_morphology_reference"][0]["geometry"] == "Elongated contour"


def test_visual_spec_forbids_hidden_structures_in_positive_prompt(tmp_path):
    scene = {"scene_id": "scene_01", "observable_contract": {"claim_ids": ["C"]}}
    spec = {"entity_morphology": "A smooth visible surface", "single_motion_action": "",
            "camera_and_lighting": "Side view", "negative_constraints": ["exposed supports"], "no_text_constraint": True}

    def ask(stage, prompt, context):
        assert "never name" in prompt and "hidden" in prompt and "negative_constraints" in prompt
        if stage == "visual_spec":
            assert "delete every mention" in prompt and context["repair_feedback"]
            return spec
        return {"decision": "PASS"}

    assert VisualSpecCompiler(ask).compile(tmp_path, scene, {"claims": [{"id": "C"}]},
                                          "A hidden support is exposed.", phase="initial") == spec


def test_l0_calibrated_padding_and_coordinate_aware_fix_message():
    def label(name, left):
        return {"name": name, "kind": "text", "box": [left, 0, left+1, 1], "colors": [[1, 1, 1]]}

    bounds = [-7, -4, 7, 4]
    assert not inspect_frame([label("A", 0), label("B", 1.16)], bounds, 1)
    issues = inspect_frame([label("A", 0), label("B", 1.04)], bounds, 1)
    assert issues[0]["padding"] == (.06, .04)
    feedback = l0_feedback({"checks": {"in_canvas_layout": False}, "in_canvas": {"issues": issues}, "metrics": {}})
    assert "[0.00, 0.00, 1.00, 1.00]" in feedback and "[1.04, 0.00, 2.04, 1.00]" in feedback
    assert "left" in feedback and "right" in feedback

    code = "from manim import Scene\nclass Lesson(Scene):\n    def construct(self):\n        self.wait(1)\n"
    assert validate_manim(sanitize_python_code(code + "}")) == "Lesson"
    with pytest.raises(SyntaxError):
        validate_manim(sanitize_python_code(code + "        self.wait(}\n"))
