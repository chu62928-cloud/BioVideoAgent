"""Build producer observations, timing anchors and cross-scene handoffs."""

import math

SCHEMA_ANCHOR_RULE = (
    "Use ONLY these exact keys and value types; do not invent extra keys. "
    "Submit them inside update_scene_spec.spec. The host binds archetype. "
    "Read state_windows and event_windows as tool feedback. Put timing values in the schema's own fields. "
)


HANDOFF_RULES = (
    "For a same-primitive cut use previous_scene_handoff. Start each carried state at its prior terminal value. "
    "To hold it, write [end, end] and use a full-span window [0.0, 1.0]. Continue new changes from end. "
    "Replay an earlier state only when this scene explicitly declares a reset or replay. "
    "Prefer reusing colors of visible carried roles and compatible scalar settings. "
    "Use the current storyboard palette when a previously disabled role becomes visible. "
    "Never copy *_window or label_events.start_frac from the previous scene; "
    "recompute all fractions using THIS scene's duration. "
)


TIME_ANCHOR_RULE = (
    "Use state_time_anchors as the timeline for this shot. Example specs demonstrate field types, not action timing. "
    "For an action that starts in a later state, set its *_window[0] to that state's start_frac. "
    "Use the intended completion boundary for *_window[1] and retain the initial pose until onset. "
    "Use label_time_anchors for declared label onsets. For another timed label, use a current state or action onset. "
)


def _finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def state_time_anchors(contract):
    duration = contract.get("duration")
    if not _finite_number(duration) or duration <= 0:
        return []
    anchors = []
    for row in contract.get("states") or contract.get("state_time_anchors") or []:
        if not isinstance(row, dict) or not isinstance(row.get("state_id"), str):
            continue
        start = row.get("start", row.get("start_s"))
        end = row.get("end", row.get("end_s"))
        if _finite_number(start) and _finite_number(end) and 0 <= start < end <= duration:
            anchors.append(
                {
                    "state_id": row["state_id"],
                    "start_s": start,
                    "end_s": end,
                    "start_frac": round(start / duration, 6),
                    "end_frac": round(end / duration, 6),
                }
            )
    return anchors


def label_time_anchors(contract, states):
    if not states:
        return []
    duration = contract["duration"]
    starts = {state["state_id"]: state["start_s"] for state in states}
    labels = contract.get("diagram_labels") or []
    texts = (row.get("text") if isinstance(row, dict) else row for row in labels)
    declared = {text.strip().casefold(): text for text in texts if isinstance(text, str)}
    events = [row for row in labels if isinstance(row, dict)]
    events.extend(
        row
        for row in (contract.get("events") or [])
        if isinstance(row, dict) and row.get("kind", "label") == "label"
    )
    anchors = {}
    for event in events:
        text = event.get("text", event.get("label"))
        if not isinstance(text, str) or (key := text.strip().casefold()) not in declared:
            continue
        state_id = event.get("state_id")
        start = event.get("start_s", starts.get(state_id) if isinstance(state_id, str) else None)
        if _finite_number(start) and 0 <= start < duration:
            anchors[key] = {"text": declared[key], "start_s": start, "start_frac": start / duration}
    return list(anchors.values())


def scene_timing_context(contract):
    states = state_time_anchors(contract)
    return {"state_time_anchors": states, "label_time_anchors": label_time_anchors(contract, states)}


def _numeric_pair(value):
    return isinstance(value, list) and len(value) == 2 and all(map(_finite_number, value))


def _carry_field(key):
    return key != "label_events" and not key.endswith("_window")


def producer_scene_view(state, compiled_plugins):
    previous = state.get("previous_scene_closing_state")
    if not previous or state["contract"].get("archetype") not in compiled_plugins:
        return state
    return state | {
        "previous_scene_closing_state": previous
        | {
            group: {key: value for key, value in previous.get(group, {}).items() if _carry_field(key)}
            for group in ("approved_spec", "visible")
        }
    }


def previous_scene_handoff(state, compiled_plugins):
    previous = state.get("previous_scene_closing_state")
    archetype = state["contract"].get("archetype")
    if not previous or previous["archetype"] != archetype or archetype not in compiled_plugins:
        return {}
    spec = previous["approved_spec"]
    return {
        "previous_scene_handoff": {
            "scene_id": previous["scene_id"],
            "archetype": archetype,
            "colors": spec.get("colors", {}),
            "terminal_values": {
                key: value[1] for key, value in spec.items() if _carry_field(key) and _numeric_pair(value)
            },
            "scalar_controls": {
                key: value
                for key, value in spec.items()
                if key != "archetype" and _carry_field(key) and type(value) in (str, int, float, bool)
            },
        }
    }
