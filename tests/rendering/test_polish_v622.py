import io
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from biovideoagent.rendering.diagram_renderer import validate_manim
from biovideoagent.planning.validation import validate_plan
from biovideoagent.retrieval.textbook_figures import build_morphology_reference
from biovideoagent.workflows.artifacts import save
from biovideoagent.planning.visual_spec import VisualSpecCompiler, visual_prompt
from biovideoagent.rendering.plugins.wan_visual_engine import review_keyframe


def test_manim_label_validator_allows_declared_chemical_formulas_blocks_measurements():
    def code(label):
        return f"from manim import *\nclass Lesson(Scene):\n    def construct(self):\n        self.add(Text({label!r}))\n"
    for label in ("H2O", "CO2", "Na+", "ATP", "Ca²⁺", "H₂O", "NADPH"):
        assert validate_manim(code(label), ("H2O", "CO2", "Na+", "ATP")) == "Lesson"
    for label in ("0.5 MPa", "150 mM", "30 psi", "25%", "100 mV", "Xx2"):
        with pytest.raises(ValueError, match="Unsupported Manim label"):
            validate_manim(code(label), (label,) if label != "Xx2" else ())


def test_wan_prompt_assembly_preserves_approved_morphology_sentences():
    morphology = ("The inner face stays flush with the outer boundary at first. "
                  "The inner boundary pulls away without changing the enclosing contour. "
                  "A visible gap opens beside the lumen.")
    spec = {"entity_morphology": morphology, "single_motion_action": "The inner boundary retracts",
            "camera_and_lighting": "Side view", "negative_constraints": []}
    for moving in (False, True):
        assert morphology in visual_prompt(spec, moving)


def test_continuity_allows_earlier_non_adjacent_generative_scene():
    guide = [{"entity": "Capsule", "geometry": "Round outer contour with an inner rim", "color": "#BBDDEE"}]
    facts = {"claims": [{"id": "C1"}]}
    def scene(route):
        return {"archetype": "unsupported" if route == diagram else None, "unsupported_reason": "Capsule bending", "modality_route": route, "title": "Capsule", "design": "An intact capsule changes shape.",
                "duration": 5, "observable_contract": {"claim_ids": ["C1"], "initial_state": "Rounded capsule",
                "visible_action": "Capsule bends", "end_state": "Bent capsule", "forbidden_errors": ["Gap disappears"]},
                "states": [{"state_id": "s", "start": 0, "end": 5, "visual_state": "Rounded capsule",
                            "condition_label": "Initial"}], "captions": [{"text": "The contour bends."}]}
    diagram, generated = "PROGRAMMATIC_DIAGRAM", "GENERATIVE_VISUAL"
    scenes = [scene(diagram), scene(generated), scene(diagram), scene(generated)]
    proposal = {"entity_style_guide": guide, "scenes": scenes}
    scenes[3]["continuity_from_scene_id"] = "scene_02"
    assert validate_plan(proposal, facts, 20)["scenes"][3]["continuity_from_scene_id"] == "scene_02"
    for invalid in ("scene_03", "scene_04", "scene_05"):
        scenes[3]["continuity_from_scene_id"] = invalid
        with pytest.raises(ValueError, match="continuity_from_scene_id"):
            validate_plan(proposal, facts, 20)


def test_macro_keyframe_prompt_and_review_enforce_unclipped_full_framing(tmp_path):
    scene = {"title": "Whole organism changes posture", "modality_route": "GENERATIVE_VISUAL",
             "observable_contract": {"claim_ids": ["C"], "initial_state": "Upright", "forbidden_errors": []}}
    spec = {"entity_morphology": "A complete visible subject", "single_motion_action": "",
            "camera_and_lighting": "Wide view", "negative_constraints": [], "no_text_constraint": True}
    def check(prompt):
        assert "full subject" in prompt and "all four sides" in prompt and "tip" in prompt
    def ask(stage, prompt, context):
        check(prompt)
        return spec if stage == "visual_spec" else {"decision": "PASS"}
    VisualSpecCompiler(ask).compile(tmp_path, scene, {"claims": [{"id": "C"}]}, phase="initial")
    key = tmp_path / "key.png"
    key.write_bytes(b"image")
    scene["scene_id"] = "scene_01"
    def vision(stage, prompt, *args, **kwargs):
        check(prompt)
        assert "spatial_topology_pass = false" in prompt
        return {"morphology_pass": True, "no_embedded_text_pass": True, "spatial_topology_pass": False}
    assert not review_keyframe(SimpleNamespace(vision=vision), scene, spec, key)["passed"]


def test_openstax_figure_selection_deduplicates_cross_book_near_duplicates(tmp_path):
    sources = []
    for index, figures in enumerate([
        [("a", "Cell anatomy contour"), ("b", "Cell anatomy contour")],
        [("c", "Microscopic cell section"), ("d", "Whole organ shape")],
    ]):
        path = tmp_path / f"book{index}.txt"
        path.with_suffix(".html").write_text("".join(
            f'<figure><img src="/{key}.png"><figcaption>{caption}</figcaption></figure>' for key, caption in figures
        ))
        sources.append({"url": f"https://openstax.org/book{index}", "evidence_id": str(index), "saved_text": str(path)})
    save(tmp_path / "evidence.json", sources)
    save(tmp_path / "research_rounds.json", [{"filters": [{"accepted": True, "evidence_id": x["evidence_id"]} for x in sources]}])
    downloads = []
    def get(url, **kwargs):
        downloads.append(url)
        im = Image.new("RGB", (64, 64), "white")
        pen = ImageDraw.Draw(im)
        pen.rectangle((2, 0, 32, 63) if url.endswith("d.png") else (32, 0, 62, 63),
                      fill="black" if not url.endswith("c.png") else (4, 4, 4))
        data = io.BytesIO()
        im.save(data, format="PNG")
        return SimpleNamespace(content=data.getvalue())
    event = []
    report = build_morphology_reference(tmp_path, {"request": "Cell anatomy contour and whole organ shape"},
        {"claims": [{"statement": "The cell contour changes in the organ."}]},
        SimpleNamespace(vision=lambda *a, **k: {"entities": [{"entity": "Cell", "geometry": "Oval", "figure_index": 1}]}),
        lambda *args: event.append(args), SimpleNamespace(get=get))
    assert {row["image_url"].rsplit("/", 1)[-1] for row in report["downloaded_figures"]} == {"a.png", "d.png"}
    assert not any(url.endswith("b.png") for url in downloads)
    assert len({row["dhash"] for row in report["downloaded_figures"]}) == 2
