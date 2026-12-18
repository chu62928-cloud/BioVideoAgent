from pathlib import Path
from textwrap import indent
import re

import pytest

from biovideoagent.rendering.diagram_renderer import diagram_prompt, validate_manim
from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
from biovideoagent.planning.style import MACRO, MICRO
from biovideoagent.agents.planner import plan


def test_ast_label_validator_resolves_constant_loops_and_lists():
    labels = ("Resting", "Depolarized", "Repolarized")

    def validate(body):
        return validate_manim("from manim import *\nclass Lesson(Scene):\n    def construct(self):\n"
                              + indent(body, "        "), labels=labels)

    for code in (
        'label = "Resting"\nself.add(Text(label))',
        'for lbl in ["Resting", "Depolarized", "Repolarized"]:\n    self.add(Text(lbl))',
        'for lbl, x in [("Resting", -3), ("Depolarized", 0)]:\n    self.add(MarkupText(lbl).shift(x * RIGHT))',
        'labels = ("Resting", "Repolarized")\nself.add(Text(labels[0]))',
        'labels = ["Resting", "Depolarized", "Repolarized"]\nfor i in range(3):\n    self.add(Text(labels[i]))',
        'labels = ("Resting", "Repolarized")\nfor i, lbl in enumerate(labels):\n    self.add(Text(lbl))',
    ):
        assert validate(code) == "Lesson"

    for code, message in (
        ('for lbl in ["Resting", "Unrelated caption"]:\n    self.add(Text(lbl))', r"line 5: 'Unrelated caption' from lbl"),
        ('lbl = "Rest" + "ing"\nself.add(Text(lbl))', r"line 5: lbl"),
        ('labels = ["Resting"]\nalias = labels\nalias.append("Unrelated")\nself.add(Text(labels[0]))', r"line 7: labels\[0\]"),
        ('labels = [["Resting"]]\nfor row in labels:\n    row.append("Unrelated caption")\nself.add(Text(labels[0][1]))',
         r"line 7: labels\[0\]\[1\]"),
        ('labels = ["Resting"]\nlabels[0] = "Unrelated caption"\nself.add(Text(labels[0]))', r"line 6: labels\[0\]"),
    ):
        with pytest.raises(ValueError, match=message) as error:
            validate(code)
        assert "Pass literal strings or iterate over a constant list/tuple" in str(error.value)


def test_diagram_prompt_enforces_causal_order_external_labels_and_orthogonal_arrows():
    prompt = diagram_prompt(["Synaptic cleft"])
    for words in ("starts before the downstream contour response", "first 0.4–0.8 seconds",
                  "must equal expected_duration", "±0.05 seconds", "External label rail",
                  "Never put structural labels inside", "or move text with the mechanism",
                  "orthogonal to the local", "length 0.7–1.4", "max_tip_length_to_length_ratio=0.22",
                  "set_points_smoothly(start_pts)", "Transform(outline, target)"):
        assert words in prompt
    example = prompt.split("Pure geometry pattern", 1)[1].split("\n", 1)[1].split("\nMatch corresponding points", 1)[0]
    assert validate_manim("from manim import *\nclass Lesson(Scene):\n    def construct(self):\n"
                          + indent(example, "    ")) == "Lesson"


def test_plan_prompts_enforce_contiguous_micro_before_macro_and_causal_phases():
    facts = {"claims": [{"id": "C1", "statement": "A signal reaches the contractile fibers."}]}
    def scene(title, route, scale):
        return {"title": title, "design": "The depicted action is shown in two causal phases.",
                "duration": 6, "archetype": ("flow_chain" if route == DIAGRAM else "natural_motion"), "modality_route": route, "visual_scale": scale,
                "observable_contract": {"claim_ids": ["C1"], "initial_state": "Subject at rest",
                                        **({"transition": {"kind": "view_change", "allowed_change": "Change scale", "cue": "Switch the view"}} if route == GENERATIVE else {}),
                                        "visible_action": "0–2s: signal begins; 2–6s: the subject responds",
                                        "end_state": "Subject responds", "forbidden_errors": ["Response precedes signal"]},
                "states": [{"state_id": "driver", "start": 0, "end": 2,
                            "condition_label": "Signal", "visual_state": "Subject and signal source"},
                           {"state_id": "response", "start": 2, "end": 6,
                            "condition_label": "Response", "visual_state": "Subject begins to respond"}],
                "captions": [{"text": "The subject responds.", "state_id": "response"}]}
    stages = []

    def ask(stage, prompt, _context):
        stages.append(stage)
        requirements = (("connected microscopic mechanism chain", "dependent macro outcome",
                         "driver must start before or alongside") if stage == "scene_plan_review"
                        else ("connected microscopic mechanism shots", "before the dependent macro outcome",
                              "Phase 1 starts the", "Phase 2 visibly shows", "observable_contract.visible_action"))
        for requirement in requirements:
            assert requirement in prompt
        if stage == "scene_plan_review":
            assert "Reject reversed cause and response" in prompt
            return {"decision": "PASS", "blocker_issues": []}
        return {"entity_style_guide": [{"entity": "Fiber", "geometry": "Parallel bands", "color": "#6FC3D1"}],
                "scenes": [scene("Signal reaches the junction", DIAGRAM, MICRO),
                           scene("Fibers slide visibly", DIAGRAM, MICRO),
                           scene("The whole forelimb bends", GENERATIVE, MACRO)]}

    board = plan({"request": "Explain how synaptic signaling precedes whole limb flexion.",
                  "duration": 18, "backend": "auto", "require_mixed": True}, facts, ask)
    assert stages == ["scene_plan", "scene_plan_review"]
    assert [entry["modality_route"] for entry in board["scenes"]] == [DIAGRAM, DIAGRAM, GENERATIVE]


def test_no_topic_hardcoding_in_prompts_and_code():
    sources = Path(__file__).resolve().parents[2] / "src" / "biovideoagent"
    banned = re.compile(r"\b(?:plant cells?|vacuoles?|cell walls?|turgor|plasmolysis|wilting|potted plants?|"
                        r"synaptic cleft|forelimb flexion)\b|植物细胞|质壁分离|萎蔫|液泡|细胞壁|膨压", re.I)
    assert not [p for p in sources.rglob("*.py") if banned.search(p.read_text(encoding="utf-8"))]
