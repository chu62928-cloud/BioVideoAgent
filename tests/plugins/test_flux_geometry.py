from pathlib import Path
import re

from biovideoagent.rendering.diagram_renderer import diagram_prompt
from biovideoagent.planning.guidance import DIAGRAM
from biovideoagent.agents.planner import plan


def test_plan_prompts_enforce_compartment_localization_solute_contrast_and_geometry_lock():
    observed = []
    facts = {"claims": [{"id": "C1", "statement": "Fluid enters the contractile vesicle."}]}
    opening = "Fluid is visible in the surrounding region; tracer density is greater in the reservoir."
    guide = [{"entity": "Contractile vesicle", "geometry": "Ellipse, 4 by 2, centered", "color": "#65C7E1"}]
    scene = {
        "title": "Contractile vesicle", "design": "Show fluid crossing the outlined interface.", "duration": 6,
        "archetype": "spatial_gradient", "modality_route": DIAGRAM, "observable_contract": {
            "claim_ids": ["C1"], "initial_state": opening, "visible_action": "Fluid flows into the reservoir.",
            "end_state": "The reservoir contains more fluid.", "forbidden_errors": ["Empty source compartment"],
        },
        "states": [{"state_id": "start", "start": 0, "end": 6, "condition_label": "Influx", "visual_state": opening}],
        "captions": [{"text": "The reservoir takes up fluid."}],
    }

    def ask(stage, prompt, context):
        if stage == "lesson_archetype":
            return {"archetype": "spatial_gradient"}
        observed.append(stage)
        flattened = " ".join(prompt.split())
        phrases = (("source and destination compartments, gradient and net flow", "preserve shared geometry",
                    "matching inherited opening pose is never a premature state",
                    "For PROGRAMMATIC_DIAGRAM keep continuity_from_scene_id null") if stage == "scene_plan_review"
                   else ("in states and observable_contract", "higher concentration of impermeant solute",
                       "solvent source compartment, path through the boundary, and destination compartment",
                       "stationary baseline particles remaining on the source side",
                       "share of interior space", "outer geometry primitive and baseline aspect ratio",
                       "previous end-state attachment and containment into the next initial_state",
                       "For PROGRAMMATIC_DIAGRAM keep continuity_from_scene_id null",
                       "without requiring the new shot to replay the transition already shown"))
        for phrase in phrases:
            assert phrase in flattened
        if stage == "scene_plan":
            return {"scenes": [scene] * 3, "entity_style_guide": guide}
        assert context["current_proposal"]["scenes"][1]["entity_style_guide"] == guide
        assert all(shot["continuity_from_scene_id"] is None for shot in context["current_proposal"]["scenes"])
        return {"decision": "PASS", "blocker_issues": []}

    plan({"request": "Explain fluid uptake in a contractile vesicle.", "duration": 18, "backend": "auto"},
         facts, ask)
    assert observed == ["scene_plan", "scene_plan_review"]


def test_diagram_prompts_enforce_internal_arrows_stroke_clearance_and_ast_hygiene():
    for labels in (None, ["Contractile vesicle", "Tracer"]):
        prompt = " ".join(diagram_prompt(labels).split())
        for phrase in ("higher and lower impermeant solute concentrations in their declared compartments",
                       "distinct shapes and high-contrast colors", "higher solute density from the opening frame",
                       "stationary anchor particle",
                       "keep each shaft and tip entirely inside the rigid outline",
                       "stroke clearance >= 0.28", "Check initial, deformed and final outlines as well as every landing point",
                       "Only particles actively crossing may briefly intersect",
                       "must equal expected_duration", "±0.05 seconds", "do not call ManimColor",
                       "ordinary positional parameters only, without defaults or decorators"):
            assert phrase in prompt


def test_no_topic_hardcoding_in_prompts_and_code():
    root = Path(__file__).resolve().parents[2]
    sources = list((root / "src/biovideoagent").rglob("*.py"))
    banned = re.compile(r"\b(?:plant cells?|vacuoles?|cell walls?|turgor|plasmolysis|wilting|"
                        r"cell nucleus|contractile vesicles?)\b"
                        r"|植物细胞|质壁分离|萎蔫|液泡|细胞壁|膨压|细胞核", re.I)
    assert not [path for path in sources if banned.search(path.read_text(encoding="utf-8"))]
