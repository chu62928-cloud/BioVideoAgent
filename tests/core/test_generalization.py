import re
from pathlib import Path

import pytest

from biovideoagent.canvas_geometry import inspect_frame, luminance
from biovideoagent.rendering.diagram_renderer import diagram_prompt, sanitize_python_code, validate_manim
from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
from biovideoagent.agents.planner import plan
from biovideoagent.planning.style import scene_context
from biovideoagent.planning.validation import validate_plan
from biovideoagent.models.gateway import decode_diagram_response

STYLE = [{"entity": "Primary structure", "geometry": "rounded shape", "color": "#E2E8F0"}]
FACTS = {"claims": [{"id": "C", "statement": "Membranes enclose particles in the model."}]}


def scene(route=DIAGRAM, title="Process"):
    return {"title": title, "design": "An observable change", "duration": 6, "archetype": ("unsupported" if (route) == "PROGRAMMATIC_DIAGRAM" else None), "unsupported_reason": "Fixture requires custom geometry", "modality_route": route,
            "route_reason": "Required spatial appearance",
            "states": [
                {"state_id": "a", "start": 0, "end": 3, "condition_label": "Before", "visual_state": "A separate object"},
                {"state_id": "b", "start": 3, "end": 6, "condition_label": "After", "visual_state": "Objects overlap"}],
            "captions": [{"text": "Change", "start": 0, "end": 3, "state_id": "a"}],
            "observable_contract": {"initial_state": "A separate object", "visible_action": "An object approaches",
                                    "end_state": "Objects overlap", "claim_ids": ["C"], "forbidden_errors": ["No motion"]}}


def test_no_topic_hardcoding_in_prompts():
    root = Path(__file__).resolve().parents[2]
    files = [*root.joinpath("src/biovideoagent").rglob("*.py"),
             *root.joinpath("src/biovideoagent").rglob("*.md")]
    banned = re.compile(r"\b(?:erythrocyte|red blood cell|red cell|plasmolysis|plant cells?|"
                        r"biconcave|capillary|turgor|oxygen|o2|o₂|spectrin)\b", re.I)
    hits = [(str(path.relative_to(root)), match.group()) for path in files
            if (match := banned.search(path.read_text(encoding="utf-8")))]
    assert not hits


@pytest.mark.parametrize("topic,route", [
    ("Enzyme-substrate binding mechanisms with a symbolic comparison", DIAGRAM),
    ("Flexible ion-channel aperture changes in a schematic cross-section", DIAGRAM),
    ("Natural flexion of a whole forelimb in a side view", GENERATIVE),
    ("Directional transmission of particles at a neuronal synapse", DIAGRAM),
])
def test_general_modality_routing_across_unseen_topics(topic, route):
    def ask(label, prompt, context):
        if label == "lesson_archetype":
            assert context["request"] == topic
            return {"archetype": "natural_motion" if route == GENERATIVE else None,
                    "explicit_external_macro_observation": route == GENERATIVE}
        if label == "scene_plan_review":
            assert context["current_proposal"]["entity_style_guide"] == STYLE
            assert "premature result" in prompt
            return {"decision": "PASS", "issues": []}
        plugin = "natural_motion" if route == GENERATIVE else "flow_chain"
        assert plugin in context["capability_manifest"]
        assert context["task"]["request"] == topic
        return {"entity_style_guide": STYLE, "scenes": [scene(route, topic) | {"archetype": plugin} for _ in range(3)]}
    result = plan({"request": topic, "duration": 18, "backend": "auto"}, FACTS, ask)
    main = result["scenes"][0]
    assert main["modality_route"] == route
    assert result["entity_style_guide"] == STYLE
    context = scene_context(main, FACTS)
    assert context["entity_style_guide"] == context["scene"]["entity_style_guide"]
    assert scene_context(main, FACTS)["state_time_anchors"][1]["start"] == 3


def test_validate_plan_state_consistency():
    first = scene()
    payload = {"entity_style_guide": STYLE, "scenes": [first, scene(), scene()]}
    assert validate_plan(payload, FACTS, 18)["scenes"][0]["states"][0]["start"] == 0
    first["states"][1]["start"] = 4
    with pytest.raises(ValueError, match="condition state"):
        validate_plan(payload, FACTS, 18)
    first["states"][1]["start"] = 3
    first["states"][0]["visual_state"] = ""
    normalized = validate_plan(payload, FACTS, 18)["scenes"][0]
    assert normalized["states"][0]["visual_state"] == first["observable_contract"]["initial_state"]
    later_pose = first["states"][1]["visual_state"]
    first["states"][1]["visual_state"] = ""
    with pytest.raises(ValueError, match=r"scene_01\.states\[1\]\.visual_state"):
        validate_plan(payload, FACTS, 18)
    first["states"][1]["visual_state"] = later_pose
    del first["states"][0]["visual_state"]
    first["captions"] = [{"text": "Opening caption", "state_id": first["states"][0]["state_id"]}]
    corrected = validate_plan(payload, FACTS, 18)["scenes"][0]
    assert corrected["states"][0]["visual_state"] == first["observable_contract"]["initial_state"]
    assert (corrected["captions"][0]["start"], corrected["captions"][0]["end"]) == (0, 3)
    first["captions"][0].update(start=0, end=4)
    with pytest.raises(ValueError, match="Caption extends"):
        validate_plan(payload, FACTS, 18)


def test_manim_code_sanitizer_and_schema_error():
    body = "from manim import *\nclass Example(Scene):\n    def construct(self):\n        self.wait(1)\n"
    fences = chr(96)*3
    assert sanitize_python_code("Here is the animation.\n" + fences + "python\n" + body +
                                fences + "\nThis is the file.") == body
    assert sanitize_python_code("Here is the animation.\n" + body + "This is the file.") == body
    with pytest.raises(ValueError, match="missing required string field 'code'"):
        decode_diagram_response('{"notes":"No code"}')


def test_manim_sandbox_numpy_and_fact_grounded_labels():
    body = """from manim import *
import math
import numpy as np
def position(radius):
    return np.array([radius*math.cos(0), 0, 0])
class Example(Scene):
    def construct(self):
        self.add(Dot(point=position(1)))
        self.add(Text("MEMBRANE"))
        self.wait(1)
"""
    assert validate_manim(body, facts=FACTS) == "Example"
    assert "three numeric coordinates" in diagram_prompt()
    with pytest.raises(ValueError, match="Unsupported Manim label"):
        validate_manim(body.replace("MEMBRANE", "Pressure 10 kPa"), ["Pressure 10 kPa"], FACTS)
    with pytest.raises(ValueError, match="Pure helper"):
        validate_manim(body.replace("np.array", "np.load"), facts=FACTS)
    with pytest.raises(ValueError, match="numerical axis"):
        validate_manim(body.replace("Dot(point=position(1))", "Axes(axis_config={\"include_numbers\": True})"), facts=FACTS)


def test_in_canvas_l0_overlap_bounds_and_contrast():
    objects = [{"name": "Dim", "kind": "text", "box": [-1,-.5,1,.5], "colors": [[.2,.2,.2]]},
               {"name": "Bright", "kind": "text", "box": [.4,-.3,1.5,.4], "colors": [[1,1,1]]},
               {"name": "Clipped", "kind": "shape", "box": [-9,-1,-6,1]},
               {"name": "Arrow", "kind": "arrow", "box": [-2,-.1,2,.1],
                "start": [-2,0], "end": [2,0]}]
    issues = inspect_frame(objects, [-6,-3.5,6,3.5], 3.2)
    assert {item["type"] for item in issues} == {
        "text_overlap", "out_of_bounds", "low_luminance", "arrow_through_text"}
    assert all(item["time_s"] == 3.2 for item in issues)
    assert luminance([1,1,1]) == pytest.approx(1.)
    assert inspect_frame([objects[1]], [-6,-3.5,6,3.5], 0) == []


def test_source_relevance_matches_original_evidence_id():
    from biovideoagent.retrieval.sources import _source_index

    source = {"evidence_id": "E_a12b", "url": "https://example.edu/chapter",
              "title": "Cell structure", "evidence_level": "TEXTBOOK",
              "content_sha256": "sha", "source_type": "html",
              "passages": [{"location": "paragraph 1", "text":
                  "The lipid bilayer forms a membrane separating the inside of a cell "
                  "from surrounding fluid and selective movement keeps each environment distinct."}]}
    positive = {"id": "E_a12b", "accepted": True, "reason": "Relevant mechanism"}
    accepted, skipped = _source_index([source], "membrane", None,
                                       lambda *_: {"sources": [positive]})
    assert accepted[0][1]["accepted"] is True and not skipped
    accepted, skipped = _source_index([source], "membrane", None,
        lambda *_: {"sources": [positive, {"id": "1", "accepted": False}]})
    assert not accepted and skipped[0]["reason"] == "Ambiguous independent relevance verdict"


def test_l1_schema_recheck_does_not_override_visual_failure():
    from biovideoagent.workflows.lesson import l1_schema_needs_recheck

    generated = {"modality_route": "GENERATIVE_VISUAL"}
    review = {"verdict": "UNCERTAIN", "checks": {"morphology_pass": True, "mechanism_pass": True}}
    candidate = {"l0": {"passed": True}, "l1": review}
    assert l1_schema_needs_recheck(candidate, generated)
    review["checks"]["no_embedded_text_pass"] = False
    assert not l1_schema_needs_recheck(candidate, generated)
    candidate["l0"]["passed"] = False
    del review["checks"]["no_embedded_text_pass"]
    assert not l1_schema_needs_recheck(candidate, generated)
