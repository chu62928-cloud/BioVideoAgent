"""Audit the selected teaching route and detect measurement conflicts."""
from ..rendering.diagram_ir import diagram_presentation
from .constraints import PlanStructureError
from .guidance import DIAGRAM, GENERATIVE, SCENE_COUNTS


def renderer_measurement_conflicts(board, *, compiled_names=None):
    blockers = []
    for scene in board["scenes"]:
        contract = scene.get("observable_contract", {})
        required = [r["id"] for r in contract.get("relations", []) if r["kind"] in {"contact", "separation"}]
        if not required:
            continue
        presentation, _ = diagram_presentation(scene, compiled_names=compiled_names)
        if scene["modality_route"] == GENERATIVE or presentation.get("renderer") == "freeform":
            blockers.append(f"{scene['scene_id']}: {', '.join(required)} requires bound painted contours. "
                            "This renderer cannot measure them. Keep required relations on a measurable "
                            "diagram, and depict recognizable form or deformation in a compatible shot. "
                            "Check each relation against the frozen claims before revising the storyboard.")
    return blockers


def _grade_plan_audit(response):
    blocker_field = "blocker_issues" if "blocker_issues" in response else "issues"
    blockers = response.get(blocker_field, [])
    if not isinstance(blockers, list) or any(
        not isinstance(issue, str) or not issue.strip() for issue in blockers
    ):
        blockers = ["Independent reviewer returned invalid blocker issues. Review the current plan again."]
    elif blocker_field == "issues":
        if response.get("decision") == "PASS":
            blockers = []
        elif not blockers:
            blockers = ["Independent review did not approve; address the opening pose, causal timing and modality rules."]
    notes = response.get("minor_notes", [])
    notes = [note for note in notes if isinstance(note, str) and note.strip()] if isinstance(notes, list) else []
    return {"decision": "REVISE" if blockers else "PASS", "blocker_issues": list(blockers),
            "minor_notes": notes}


def validate_teaching_route(shots,primary,mixed_observation):
    routes=[s["modality_route"] for s in shots]
    if mixed_observation:
        valid=(len(shots) in SCENE_COUNTS and len(shots) >= 2 and routes==[GENERATIVE]+[DIAGRAM]*(len(shots)-1)
               and shots[0].get("archetype")=="natural_motion" )
        if valid and not 4<=shots[0]["duration"]<=5:
            raise PlanStructureError([dict(scene_id=shots[0]["scene_id"],field="duration",got=shots[0]["duration"],expected="4-5 seconds for the opening observation")])
        expected="one 4-5 second external observation followed by internal diagrams within the shot limit"
    else:
        route=GENERATIVE if primary=="natural_motion" else DIAGRAM
        valid=all(value==route for value in routes)
        expected=f"all shots use {route} for the selected teaching goal"
    if not valid:
        raise PlanStructureError([dict(scene_id=shots[0]["scene_id"],field="modality_route",got=routes,expected=expected)])
