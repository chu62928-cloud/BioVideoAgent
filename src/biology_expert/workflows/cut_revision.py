"""Constrain an evidence-driven edit to one incoming scene, then independently audit the plan."""
from copy import deepcopy

from ..rendering.diagram_ir import DIAGRAM_CAPABILITIES
from ..planning.guidance import GENERATIVE, PLAN_AUDIT
from ..planning.audit import _grade_plan_audit
from ..planning.validation import validate_plan


def revise_cut_plan(board, scene_id, feedback, facts, task, ask):
    index = next(i for i, scene in enumerate(board["scenes"]) if scene["scene_id"] == scene_id)
    scene = board["scenes"][index]
    editable = {"transition", "initial_state", "visible_action", "end_state", "entity_states"}
    instruction = """Repair only the incoming scene against the supplied evidence and frozen claims.
Return {contract_edits:{},states?:array,captions?:array,design?:string}. Omit unchanged fields.
A cut to a new view is view_change; a restaged earlier phase is replay; establishing a new external
condition is condition_change. Give a short visible cue (max 60 chars) with a specific temporal or
scale anchor. Preserve the distribution and appearance of unaffected visible entities. Do not invent
a change simply to excuse a rendering defect. Align condition labels, captions, timed entity events
and visuals. In a new condition distinguish the established environment from its later consequences.
Use the existing field shapes, state IDs, durations and frozen claim IDs. Return JSON."""
    edits = ask("cut_plan_revision", instruction, {"outgoing": board["scenes"][index-1] if index else None,
                "incoming": scene, "feedback": feedback, "frozen_facts": facts})
    contract = edits.get("contract_edits", {})
    if not isinstance(contract, dict) or set(contract) - editable or set(edits) - {"contract_edits", "states", "captions", "design"}:
        raise ValueError("Cut revision exceeded its scene scope")
    proposal = deepcopy(board)
    candidate = proposal["scenes"][index]
    candidate["observable_contract"].update(contract)
    candidate.update({key: value for key, value in edits.items() if key != "contract_edits"})
    if candidate == scene:
        raise ValueError("Cut revision produced no planning change")
    normalized = validate_plan(proposal, facts, task["duration"], task.get("backend","auto"),
                               task.get("scene_max_duration",10), budget_config=task.get("budget_overrides"),
                               duration_range=board.get("duration_range"),
                               reviewed_fallbacks={s["scene_id"] for s in board["scenes"] if s.get("renderer_fallback")})
    # Scope normalization to the edited scene. Historical normalizations elsewhere do not constitute edits.
    if normalized["scenes"][index]["scene_id"] != scene_id:
        raise ValueError("Cut revision changed scene order")
    proposal["scenes"][index] = normalized["scenes"][index]
    if scene.get("verified_events"):
        proposal["scenes"][index]["verified_events"] = scene["verified_events"]
    if scene.get("renderer_fallback"):
        proposal["scenes"][index]["renderer_fallback"] = scene["renderer_fallback"]
    proposal.pop("review", None)
    count = sum(s["modality_route"] == GENERATIVE for s in proposal["scenes"])
    maximum = proposal["max_generative_scenes"]
    audit = _grade_plan_audit(ask("scene_plan_review", PLAN_AUDIT + "\n" + DIAGRAM_CAPABILITIES,
                             {"task": task, "fact_sheet": facts, "current_proposal": proposal,
                              "current_generative_scenes": count, "max_generative_scenes": maximum,
                              "remaining_generative_slots": maximum-count}))
    return proposal | {"review": audit}
