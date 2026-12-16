from pathlib import Path
import re

import pytest

from biology_expert.rendering.diagram_renderer import validate_manim
from biology_expert.planning.style import scene_context, scope_entity_style_guide
from biology_expert.models.gateway import decode_diagram_response
from biology_expert.retrieval.sources import TEXTBOOK, prioritize_textbook_gap, textbook_partial_gap_candidates
from biology_expert.planning.visual_spec import visual_prompt


def test_scope_entity_style_guide_filters_per_scene_across_unseen_topics():
    for macro, micro, misc in [("upper limbs", "synaptic vesicles", "force arrow"),
                                ("digestive organs", "enzyme complexes", "catalytic pocket")]:
        guide = [{"entity": name, "geometry": "distinct", "color": "#FFFFFF"}
                 for name in (macro, micro, misc)]
        abstract = {"design": f"Diagram of {micro.upper()}", "observable_contract": {"claim_ids": []},
                    "entity_style_guide": guide}
        macro_scene = {"states": [{"visual_state": macro[:-1].upper()}]}
        assert scope_entity_style_guide(macro_scene, guide) == [guide[0]]
        ctx = scene_context(abstract, {"claims": []})
        assert ctx["entity_style_guide"] == ctx["scene"]["entity_style_guide"] == [guide[1]]
        assert abstract["entity_style_guide"] == guide
        assert scope_entity_style_guide({"title": "Other subject"}, guide) == []
        assert scope_entity_style_guide({"diagram_labels": [macro.split()[-1]]}, guide) == [guide[0]]
    root = Path(__file__).resolve().parents[2]
    forbidden = re.compile(r"\b(?:plasmolysis|plant cells?|red blood cells?|wilting|turgor|semipermeable membrane)\b", re.I)
    assert not [p for p in (root / "src/biology_expert").rglob("*.py") if forbidden.search(p.read_text())]


def test_wan_prompt_wrapper_no_meta_instruction_and_consistent_background():
    for backdrop in ["Soft, neutral background", "Pure dark studio background",
                     "Locked camera against a soft neutral background"]:
        spec = {"entity_morphology": "An oval", "camera_and_lighting": f"Fixed view. {backdrop}",
                "single_motion_action": "Moves left"}
        actual = visual_prompt(spec, False)
        assert "Show only the required initial state." not in actual
        assert "neutral" not in actual.lower()
        assert actual.lower().count("background") == 1
        assert "Moves left" not in actual
        assert "Fixed view" in actual
        if backdrop.startswith("Locked"):
            assert "Locked camera" in actual


CODE = """from manim import *
class Lesson(Scene):
    def construct(self):
        shape = Square()
        for index in range(3):
            if index == 0:
                continue
            if index == 2:
                break
            copy = shape.copy().move_to(shape.get_corner(UR))
            copy.become(Circle())
            self.add(VGroup(shape, copy).arrange())
"""


def test_manim_ast_allows_continue_break_and_geometry_methods():
    assert validate_manim(CODE) == "Lesson"
    for statement in ("always_redraw(shape)", "shape.add_updater(shape)", "open('file')"):
        with pytest.raises(ValueError):
            validate_manim(CODE + "        " + statement + "\n")


def test_diagram_response_extractor_recovers_fenced_python_without_json():
    fence = chr(96) * 3
    for response in (CODE, f"Candidate:\n{fence}python\n{CODE}{fence}\n"):
        assert validate_manim(decode_diagram_response(response)["code"]) == "Lesson"
    with pytest.raises(ValueError):
        validate_manim(decode_diagram_response(CODE + "        open('file')\n")["code"])
    with pytest.raises(ValueError):
        decode_diagram_response('{"code":"truncated')


def test_research_replan_prefers_textbook_rewrite_before_europe_pmc_on_partial_gap():
    class Retriever:
        def textbook_candidates(self, queries, *, excluded):
            assert queries == ["missing mechanism"]
            return ([{"canonical_url": "attempted"}, {"canonical_url": "untried"}], [])
    history = [{"source_route": TEXTBOOK, "filters": [{"accepted": True}]}]
    gap = {"missing_mechanisms": ["missing mechanism"]}
    candidates = textbook_partial_gap_candidates(Retriever(), history, gap, {"attempted"})
    assert candidates == [{"canonical_url": "untried"}]
    proposed_switch = {"action": "switch_source_tier", "source_route": "EUROPE_PMC"}
    assert prioritize_textbook_gap(proposed_switch, candidates, gap) == {
        "action": "rewrite_query", "source_route": TEXTBOOK, "search_queries": ["missing mechanism"],
    }
    assert prioritize_textbook_gap(proposed_switch, [], gap) == proposed_switch
    assert textbook_partial_gap_candidates(Retriever(), history, gap, {"attempted", "untried"}) == []
    assert textbook_partial_gap_candidates(Retriever(), history * 2, gap, set()) == []
