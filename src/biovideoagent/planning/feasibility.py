"""Role-specific projections of the same registered capability contract."""
REVIEW = """
Check the design and every visible pose against plugin_contracts and planning_checks.
A check covers only declared fields. Reject contradictions, unsupported motions, missing material
identities and unrepresentable timing even if declared fields pass. Do not require producer_fields
at planning time. The producer supplies numeric counts, geometry, label events, and exact windows.
Do not reject a supported native auxiliary dot as an extra sprite. Activation is a white outline,
not a change of fill brightness. The label budget is an upper bound; avoid treating an exact fit
as overflow. Retain all science, continuity and claim coverage requirements.
"""


def inspect_board(board, contracts):
    results = []
    for shot in board["scenes"]:
        plugin = contracts.get(shot["archetype"])
        if plugin is None:
            continue
        issues = plugin.check(shot["observable_contract"].get("render_intent"),
                              shot.get("diagram_labels", []), len(shot["states"]))
        results.append({"scene_id": shot["scene_id"], "issues": issues})
    return results
