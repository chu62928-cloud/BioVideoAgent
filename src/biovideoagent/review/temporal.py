"""Project a storyboard onto shot-level claims and ordered state observations."""

GUIDANCE = """
Read shots as full intervals. The overall_action describes a change across the shot.
Check it and the design once against the shot's sources and assign any issue to
the relevant unit. Do not require the whole action at the opening or at every pose.
Follow previous_unit links to check change across consecutive observations. A new shot
may inherit an earlier outcome. Do not mistake a held pose for another causal change.
Distinguish (1) factual assertions including implied direction, magnitude, change in
rate, mechanism or timing, (2) a chosen demonstration pose or viewpoint, (3) visual
encoding like color, labels or camera placement. Only (1) needs direct source support.
Record harmless (2) and (3) in simplification. A display choice that conveys a scientific
claim still needs evidence. Never ignore captions or unsupported shot-level claims.
The overall_action must be consistent with the sequence as a whole. Use each unit's
allowed_sources and cite evidence even for an illustrative opening or final pose.
"""


def review_context(content, units):
    shots = []
    by_id = {unit["unit_id"]: unit for unit in units}
    observations = []
    previous = None
    for shot in content["scenes"]:
        contract = shot["observable_contract"]
        if contract.get("transition"):
            previous = None
        ids = []
        for state in shot["states"]:
            uid = shot["scene_id"] + "/" + state["state_id"]
            ids.append(uid)
            unit = by_id[uid]
            observations.append({
                "unit_id": uid, "allowed_sources": unit["allowed_sources"],
                "previous_unit": previous, "condition": state["condition_label"],
                "pose": state["visual_state"], "captions": unit["captions"],
                "start": unit["start"], "end": unit["end"],
            })
            previous = uid
        shots.append({"scene_id": shot["scene_id"], "title": shot["title"],
                      "design": shot.get("design", ""),
                      "overall_action": contract["visible_action"], "unit_ids": ids,
                      "labels": shot.get("diagram_labels", []), "cut": contract.get("transition")})
    return {"shots": shots, "units": observations}
