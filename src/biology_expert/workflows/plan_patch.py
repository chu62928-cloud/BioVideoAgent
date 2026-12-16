"""Apply reviewer-scoped replacements to a structurally valid storyboard."""
from copy import deepcopy

FIELDS = {"archetype", "unsupported_reason", "continuity_from_scene_id", "design", "captions", "states", "diagram_labels", "events", "route_reason", "modality_route", "visual_scale", "view_mode"}
CONTRACT = {"causal_links", "claim_ids", "initial_state", "visible_action", "end_state", "forbidden_errors", "allowed_simplifications", "relations",
            "entity_states", "transition", "presentation", "required_geometry", "visible_relations", "relative_width", "time_jump"}


def include_scene_dependencies(scope):
    expanded = set(scope)
    for sid, field in scope:
        if field == "observable_contract.causal_links":
            expanded.add((sid, "observable_contract.entity_states"))
        if field == "observable_contract.presentation":
            expanded.update((sid, related) for related in (
                "design", "states", "captions", "observable_contract.initial_state",
                "observable_contract.visible_action", "observable_contract.end_state"))
    return sorted(expanded)


def repair_scope(review, board):
    """Require every blocker to be covered before switching to a local edit."""
    targets = review.get("repair_targets")
    issues = review.get("blocker_issues")
    if not isinstance(targets, list) or not isinstance(issues, list) or not issues:
        return []
    shots = {s["scene_id"] for s in board["scenes"]}
    scope, covered = set(), set()
    for t in targets:
        if not isinstance(t, dict):
            return []
        sid, field, issue = (t.get(k) for k in ("scene_id", "field", "issue"))
        if (not isinstance(sid, str) or sid not in shots or not isinstance(field, str)
                or field not in FIELDS and field not in {"observable_contract." + k for k in CONTRACT}
                or type(issue) is not int or not 1 <= issue <= len(issues)):
            return []
        covered.add(issue)
        scope.add((sid, field))
    return include_scene_dependencies(scope) if covered == set(range(1, len(issues)+1)) else []


def structure_scope(errors, proposal):
    """Map every localized validation finding to its replaceable field."""
    scenes = proposal.get("scenes") if isinstance(proposal, dict) else None
    if not isinstance(scenes, list) or not all(isinstance(scene, dict) for scene in scenes):
        return []
    shots = {f"scene_{index:02}": scene for index, scene in enumerate(scenes, 1)}
    allowed = FIELDS | {"duration"} | {"observable_contract." + name for name in CONTRACT}
    scope = set()
    for error in errors:
        sid = error.get("scene_id")
        path = error.get("field", "").split("[", 1)[0].split(".")
        field = ".".join(path[:2]) if path[0] == "observable_contract" else path[0]
        if sid not in shots or field not in allowed:
            return []
        if field.startswith("observable_contract.") and not isinstance(shots[sid].get("observable_contract"), dict):
            return []
        scope.add((sid, field))
        if field in ("archetype","modality_route"):
            scope.update((sid,key) for key in ("archetype","modality_route","view_mode"))
        if field=="duration":
            scope.update((shot_id,key) for shot_id in shots for key in ("duration","states","captions"))
        scope.update((sid, related) for related in error.get("related_fields", ()) if related in allowed)
    return include_scene_dependencies(scope)


def apply_plan_patch(proposal, board, scope, response):
    edits = response.get("edits") if isinstance(response, dict) else None
    if not isinstance(edits, list) or not edits:
        raise ValueError("Expected nonempty edits")
    updated = deepcopy(proposal)
    shots = {s["scene_id"]: raw for s, raw in zip(board["scenes"], updated["scenes"], strict=True)}
    seen = set()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"scene_id", "field", "value"}:
            raise ValueError("Invalid scene field edit")
        sid, field = edit["scene_id"], edit["field"]
        if not isinstance(sid, str) or not isinstance(field, str) or (sid, field) not in scope or (sid, field) in seen:
            raise ValueError("Unauthorized or repeated scene field")
        seen.add((sid, field))
        if field.startswith("observable_contract."):
            shots[sid]["observable_contract"][field.split(".")[1]] = edit["value"]
        else:
            shots[sid][field] = edit["value"]
    if updated == proposal:
        raise ValueError("No change to proposal")
    return updated

def causal_state_scope(errors):
    """Scope a coupled state-inheritance and causal-link correction."""
    scope = set()
    for row in errors:
        field = row["field"]
        if field.startswith("observable_contract.entity_states.") and row.get("entity_id"):
            field = "observable_contract.entity_states"
        elif field == "observable_contract.causal_links":
            scope.update((row["scene_id"], field_name) for field_name in (
                "observable_contract.entity_states", "observable_contract.initial_state",
                "observable_contract.visible_action", "observable_contract.end_state",
                "observable_contract.transition", "states", "captions", "design"))
        else:
            return []
        scope.add((row["scene_id"], field))
    if not any(field.endswith(".causal_links") for _, field in scope):
        return []
    return sorted(scope)
