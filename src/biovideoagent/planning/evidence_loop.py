"""Bounded evidence recovery for a sequenced plan; never edit the frozen inputs."""
from copy import deepcopy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..models.structured import OutputError, ask_checked, model_issues, problem
from ..review.evidence_review import EvidenceHold, require_checklists, verify
from ..state import digest
from .validation import MIN_DESIGN_LENGTH, needs_design_fallback


class Edit(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    unit_id: str
    field: Literal["visual_state", "condition_label", "caption", "visible_action", "design", "title"]
    value: str = Field(pattern=r"\S")


class Repair(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    edits: list[Edit] = Field(min_length=1, max_length=32)


INSTRUCTION = """Fix the scientific objections only in affected scenes. Return JSON matching schema.
Use full replacement text, not editing instructions. Use scene_id/state_id for unit_id.
Only replace existing captions. For a shot-wide field specify any unit in that shot once.
Preserve verified mechanisms, teaching objective, route, direction and observable motion.
Remove ungrounded embellishments, not the required phenomenon. Do not invent evidence.
Align affected poses, captions and actions. A continuous opening inherits the preceding
end pose. Describe illustration choices as demonstrations, not general biological claims."""


def _patch(board, issues, reply, feedback=None):
    errors = model_issues(Repair, reply)
    if errors:
        raise OutputError(errors)
    proposal = deepcopy(board)
    scope = {issue["unit_id"].split("/")[0] for issue in issues}
    targets = {}
    for scene in proposal["scenes"]:
        if scene["scene_id"] not in scope:
            continue
        for state in scene["states"]:
            uid = scene["scene_id"] + "/" + state["state_id"]
            targets[uid] = scene, state
    seen = set()
    for i, edit in enumerate(Repair.model_validate(reply).edits):
        def reject(message):
            raise OutputError([problem(("edits", i), message)])
        if edit.unit_id not in targets:
            reject("Use an existing state in the flagged scenes")
        shot, state = targets[edit.unit_id]
        key = edit.field
        if key == "design" and needs_design_fallback(edit.value):
            reject(f"Give a concrete design with at least {MIN_DESIGN_LENGTH} characters")
        if key == "caption":
            captions = [c for c in shot["captions"] if c["state_id"] == state["state_id"]]
            if len(captions) != 1:
                reject("Target a state with one existing caption")
            target, key = captions[0], "text"
        elif key == "visible_action":
            target = shot["observable_contract"]
        elif key in ("design", "title"):
            target = shot
        else:
            target = state
        if (id(target), key) in seen:
            reject("Replace each field only once")
        seen.add((id(target), key))
        target[key] = edit.value

    last = None
    for old, scene in zip(board["scenes"], proposal["scenes"], strict=True):
        contract = scene["observable_contract"]
        first, end = scene["states"][0], scene["states"][-1]
        if last is not None and not contract.get("transition"):
            for field in ("visual_state", "condition_label"):
                if first[field] not in (old["states"][0][field], last[field]):
                    raise OutputError([problem((scene["scene_id"], field), "Preserve inherited opening")])
                first[field] = last[field]
        contract.update(initial_state=first["visual_state"], end_state=end["visual_state"])
        last = end
        scene.pop("evidence_checklist", None)
    if all(s == {k: v for k, v in old.items() if k != "evidence_checklist"}
           for s, old in zip(proposal["scenes"], board["scenes"], strict=True)):
        raise OutputError([problem(("edits",), "The proposed changes are a no-op")])
    return {k: proposal[k] for k in ("entity_style_guide", "scenes")}


def review_storyboard(root, task, facts, board, ask, event):
    """Use the same bindings, temporal checks and cache before and after dispatch."""
    require_checklists(board, facts)
    return verify(root, task["request"], facts, board, ask, event, phase="storyboard")


def review_or_repair(root, task, facts, board, ask, event, *, allow_repair):
    """Only a substantive objection tied to a visible state can trigger editing."""
    try:
        review_storyboard(root, task, facts, board, ask, event)
        return None
    except EvidenceHold as error:
        report = error.report
        issues = [{k: i[k] for k in ("unit_id", "reason")}
                  for i in report["issues"] if "unit_id" in i]
        if (not allow_repair or report["status"] != "EVIDENCE_REVIEW_REQUIRED"
                or not issues or len(issues) != len(report["issues"])):
            raise

    proposal = ask_checked(
        ask, "scene_plan_local_repair", INSTRUCTION,
        {"request": task["request"], "facts": facts, "scenes": board["scenes"],
         "issues": issues, "schema": Repair.model_json_schema()},
        lambda reply, feedback: _patch(board, issues, reply, feedback))
    if event:
        event("evidence_repair", "PATCHED", {"before": digest(board), "after": digest(proposal)})
    return proposal
