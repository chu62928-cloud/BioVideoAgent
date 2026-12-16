"""Shared repair routing and review criteria."""
from ..planning.guidance import GENERATIVE

NO_APPROVED_KEYFRAME = "No morphology and topology approved Wan keyframe:"


ROUTING = {"LAYOUT": "overlay", "CODE": "manim", "MORPHOLOGY": "visual_spec",
           "MOTION": "visual_spec", "EVIDENCE": "research"}


def repair_route(category, scene):
    if category in {"MORPHOLOGY", "MOTION", "LAYOUT"} and scene["modality_route"] != GENERATIVE:
        return "manim"
    return ROUTING.get(category)


def _repaired_check(category, before):
    if before["checks"].get("relative_width") is False:
        return "relative_width"
    if before["checks"].get("visible_relations") is False:
        return "visible_relations"
    if before["checks"].get("rendered_relations") is False:
        return "rendered_relations"
    return {"LAYOUT": "in_canvas_layout" if before["checks"].get("in_canvas_layout") is False else
                      "visual_clarity_pass" if before["checks"].get("visual_clarity_pass") is False else
                      "no_embedded_text_pass" if before["checks"].get("no_embedded_text_pass") is False else
                      "layout" if before["checks"].get("layout") is False else "visual_layout",
            "CODE": "decode_and_duration", "MORPHOLOGY": "morphology_pass",
            "MOTION": "motion" if before["checks"].get("motion") is False else
                      "continuity" if before["checks"].get("continuity") is False else "mechanism_pass",
            "EVIDENCE": "evidence"}.get(category)


def l1_schema_needs_recheck(candidate, scene):
    review = candidate.get("l1", {})
    checks = review.get("checks", {})
    visual_flag = "no_embedded_text_pass" if scene["modality_route"] == GENERATIVE else "visual_clarity_pass"
    return (candidate.get("l0", {}).get("passed") is True and review.get("verdict") == "UNCERTAIN"
            and any(type(checks.get(field)) is not bool
                    for field in ("morphology_pass", "mechanism_pass", visual_flag)))


class IdenticalDiagram(ValueError):
    """The audited compiler inputs resolve to the same animation."""
