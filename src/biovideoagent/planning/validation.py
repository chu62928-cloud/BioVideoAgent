"""Normalize, validate and bind scene contracts before rendering."""
import re
from colorsys import hls_to_rgb, rgb_to_hls
from copy import deepcopy

from ..canvas_geometry import luminance
from ..models.gateway import CAPS
from ..rendering.diagram_ir import diagram_presentation, plugin_presentation
from ..rendering.overlay_composer import condition_label_fits
from ..review.causal_order import expand_event_causes, separate_tied_beats
from ..review.relative_width import contract_error as width_error
from ..review.scene_relations import validate_scene_relations
from ..review.visible_relations import contract_error as visible_relation_error
from ..state import digest
from ..workflows.video_continuity import transition_problem
from .constraints import PlanStructureError, _count, _length, _number, _reporter, _text
from .guidance import DIAGRAM, GENERATIVE, MIN_SCENE_DURATION, ROUTES, SCENE_COUNTS
from .output import draft_errors
from .style import (
    MACRO,
    MICRO,
    _check_style_guide,
    entity_key,
    infer_visual_scale,
    scope_entity_style_guide,
)


MIN_DESIGN_LENGTH = 15


def needs_design_fallback(design):
    return design is None or (isinstance(design, str) and (
        len(design.strip()) < MIN_DESIGN_LENGTH or design.strip() in ROUTES
    ))


def _normalize_scene(scene, scene_id, *, compiled_names=None):
    if not isinstance(scene, dict):
        return scene, []
    scene = dict(scene)
    changes = []

    def record(field, action):
        changes.append({"scene_id": scene_id, "field": field, "action": action})

    contract = scene.get("observable_contract")
    if isinstance(contract, dict):
        if "transition" in contract:
            transition = contract["transition"]
            if transition is None or transition == {}:
                contract = dict(contract)
                contract.pop("transition")
                scene["observable_contract"] = contract
                record("observable_contract.transition", "removed_empty_transition")
            elif isinstance(transition, dict):
                cue = transition.get("cue")
                if _text(cue) and 60 < len(cue) <= 90:
                    boundary = max((m.end() for m in re.finditer(r"\S+(?=\s|$)", cue) if m.end() <= 60), default=0)
                    shortened = cue[:boundary].rstrip(" \t\r\n.,;:!?—–-…")
                    if shortened:
                        contract = contract | {"transition": transition | {"cue": shortened}}
                        scene["observable_contract"] = contract
                        record("observable_contract.transition.cue", "shortened_at_word_boundary")
        opening, action = contract.get("initial_state"), contract.get("visible_action")
        states = scene.get("states")
        if isinstance(states, list) and states and isinstance(states[0], dict) and _text(opening):
            pose = states[0].get("visual_state")
            if pose is None or (isinstance(pose, str) and not pose.strip()):
                scene["states"] = [states[0] | {"visual_state": opening.strip()}, *states[1:]]
                record("states[0].visual_state", "backfilled_from_initial_state")
        design = scene.get("design")
        if needs_design_fallback(design):
            if _text(opening) and _text(action):
                scene["design"] = f"Opening: {opening.strip()}\nVisible action: {action.strip()}"
                record("design", "filled_from_observable_contract")
    scale = scene.get("visual_scale")
    if isinstance(scale, str):
        canonical = re.sub(r"[-\s]+", "_", scale.strip().casefold())
        if canonical in (MICRO, MACRO) and scale != canonical:
            scene["visual_scale"] = canonical
            record("visual_scale", "canonicalized")
    if (scene.get("archetype")=="natural_motion" and scene.get("visual_scale")!=MICRO
            and scene.get("modality_route") in (None,GENERATIVE)
            and (scene.get("modality_route"),scene.get("view_mode"))!=(GENERATIVE,"natural")):
        scene.update(modality_route=GENERATIVE,view_mode="natural")
        record("modality_route","bound_to_natural_motion_plugin")
    presentation = plugin_presentation(scene, compiled_names=compiled_names)
    if presentation and isinstance(contract,dict):
        if contract.get("presentation")!=presentation or "required_geometry" in contract:
            canonical=dict(contract,presentation=presentation)
            canonical.pop("required_geometry",None)
            scene["observable_contract"]=canonical
            record("observable_contract.presentation","canonical_plugin_presentation")
    if scene.get("modality_route") == GENERATIVE:
        labels = scene.get("diagram_labels", [])
        if isinstance(labels, list) and labels:
            scene["diagram_labels"] = []
            record("diagram_labels", "cleared_for_generative_visual")
    return scene, changes


def _duration_range(task):
    maximum = task["duration"]
    bounds = task.get("duration_range")
    if bounds is None:
        match = re.search(r"\b(\d+)\s*(?:[-–—]|to)\s*(\d+)\s*(?:seconds?|secs?|s)\b",
                          task.get("request", ""), re.IGNORECASE)
        bounds = tuple(map(int, match.groups())) if match else None
    if bounds is None:
        return None
    if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
        or any(type(value) is not int for value in bounds) or not 0 < bounds[0] <= bounds[1]):
        raise ValueError("duration_range requires two ordered positive integer bounds")
    return min(bounds[0], maximum), maximum


def _balance_durations(scenes, bounds, ceiling):
    if not scenes or any(not isinstance(scene, dict)
                         or not isinstance(scene.get("modality_route"), str)
                         or scene["modality_route"] not in ROUTES
                         or type(scene.get("duration")) is not int
                         or scene["duration"] <= 0 for scene in scenes):
        return []
    floors = [MIN_SCENE_DURATION[scene["modality_route"]] for scene in scenes]
    minimum, maximum = bounds
    if max(floors) > ceiling or sum(floors) > maximum or len(scenes) * ceiling < minimum:
        return []
    durations = [max(floor, min(scene["duration"], ceiling)) for scene, floor in zip(scenes, floors)]
    delta = min(max(sum(durations), minimum), maximum) - sum(durations)
    step = 1 if delta > 0 else -1
    while delta:
        for index, floor in enumerate(floors):
            if floor <= durations[index] + step <= ceiling:
                durations[index] += step
                delta -= step
                if not delta:
                    break

    changes = []
    for index, (scene, duration) in enumerate(zip(scenes, durations), 1):
        old = scene["duration"]
        if old == duration:
            continue
        scene["duration"] = duration
        sid = f"scene_{index:02}"
        changes.append({"scene_id": sid, "field": "duration", "action": "balanced",
                        "from": old, "to": duration})
        for field in ("states", "captions"):
            if not isinstance(scene.get(field), list):
                continue
            scaled = []
            for row in scene[field]:
                if not isinstance(row, dict):
                    scaled.append(row)
                    continue
                scaled.append(row | {key: (duration if row[key] == old else row[key] / old * duration)
                                     for key in ("start", "end") if _number(row.get(key))})
            if scaled != scene[field]:
                scene[field] = scaled
                changes.append({"scene_id": sid, "field": field, "action": "rescaled_time_windows",
                                "from_duration": old, "to_duration": duration})
    return changes


MIN_DARK_CANVAS_LUMINANCE = .06


LIFTED_DARK_COLOR_LUMINANCE = .14


def _hex_rgb(color):
    return tuple(int(color[index:index+2], 16) / 255 for index in (1, 3, 5))


def _color_metrics(color):
    rgb = _hex_rgb(color)
    hue, _, saturation = rgb_to_hls(*rgb)
    return luminance(rgb), hue, saturation


def _layer_contrast(first, second):
    brightness, hue, saturation = _color_metrics(first)
    other_brightness, other_hue, other_saturation = _color_metrics(second)
    hue_gap = abs(hue - other_hue)
    return (abs(brightness - other_brightness) >= .12 or
            (min(saturation, other_saturation) >= .20 and min(hue_gap, 1 - hue_gap) >= .13))


def _adjust_layer_lightness(color, neighbors, minimum):
    hue, lightness, saturation = rgb_to_hls(*_hex_rgb(color))
    for step in sorted(range(256), key=lambda step: (abs(step / 255 - lightness), -step)):
        rgb = hls_to_rgb(hue, step / 255, saturation)
        candidate = "#" + "".join(f"{round(value * 255):02X}" for value in rgb)
        if luminance(_hex_rgb(candidate)) >= minimum and all(
                _layer_contrast(candidate, other) for other in neighbors):
            return candidate
    return None


def _normalize_palette(guide, scenes):
    if not isinstance(guide, list):
        return guide, []
    items = [dict(item) if isinstance(item, dict) else item for item in guide]
    valid = {i for i, item in enumerate(items) if isinstance(item, dict) and
             re.fullmatch(r"#[0-9a-fA-F]{6}", str(item.get("color")))}
    named = [item for item in items if isinstance(item, dict) and _text(item.get("entity"))]
    groups = [scope_entity_style_guide(scene, named) for scene in scenes
              if isinstance(scene, dict) and isinstance(scene.get("observable_contract", {}), dict)
              and isinstance(scene.get("diagram_labels", []), list)
              and isinstance(scene.get("states", []), list)
              and all(isinstance(state, dict) for state in scene.get("states", []))]
    records = []
    for i in sorted(valid):
        row = items[i]
        old = row["color"]
        order = row.get("layer_order")
        neighbors = [items[j]["color"] for j in sorted(valid - {i}) if
                     type(order) is int and type(items[j].get("layer_order")) is int and
                     abs(order - items[j]["layer_order"]) == 1 and
                     any(row in group and items[j] in group for group in groups)]
        dark = _color_metrics(old)[0] < MIN_DARK_CANVAS_LUMINANCE
        if not dark and all(_layer_contrast(old, other) for other in neighbors):
            continue
        minimum = LIFTED_DARK_COLOR_LUMINANCE if dark else MIN_DARK_CANVAS_LUMINANCE
        color = _adjust_layer_lightness(old, neighbors, minimum)
        if dark and color is None:
            color = _adjust_layer_lightness(old, (), minimum)
        if color is None:
            continue
        row["color"] = color
        records.append({"scene_id": "storyboard", "field": f"entity_style_guide[{i}].color",
                        "before": old, "after": color,
                        "reason": "dark_background_luminance" if dark else "adjacent_layer_contrast"})
    return items, records


def _label_repair_targets(proposal, errors):
    if not isinstance(proposal, dict) or not errors:
        return []
    targets = []
    for error in errors:
        match = re.fullmatch(r"scene_(\d+)", error["scene_id"])
        field = re.fullmatch(r"states\[(\d+)\]\.condition_label", error["field"])
        if not match or not field:
            return []
        scene_index, state_index = int(match[1]) - 1, int(field[1])
        states = proposal["scenes"][scene_index].get("states", [])
        label = states[state_index].get("condition_label")
        if not isinstance(label, str) or len(label) <= 48:
            return []
        targets.append({"scene_index": scene_index, "state_index": state_index, "current": label,
                        "max_chars": 48})
    return targets


def _apply_label_repairs(proposal, targets, reply):
    labels = reply.get("labels") if isinstance(reply, dict) else None
    if not isinstance(labels, list) or len(labels) != len(targets):
        return proposal
    updated = deepcopy(proposal)
    for target, label in zip(targets, labels):
        if isinstance(label, str) and len(label.strip()) > 48:
            # A model-authored heading can stand alone; retain the full state in visual_state.
            heading, separator, detail = label.partition(": ")
            if separator and detail.strip() and 1 <= len(heading.strip()) <= 48:
                label = heading
        if isinstance(label, str) and 0 < len(label.strip()) <= 48:
            state = updated["scenes"][target["scene_index"]]["states"][target["state_index"]]
            state["condition_label"] = label.strip()
    return updated


def _normalize_plan(value, bounds=None, ceiling=10, *, compiled_names=None):
    if not isinstance(value, dict) or not isinstance(value.get("scenes"), list):
        return value, []
    scenes, changes = [], []
    for index, scene in enumerate(value["scenes"], 1):
        normalized, records = _normalize_scene(scene, f"scene_{index:02}", compiled_names=compiled_names)
        if (isinstance(normalized, dict) and normalized.get("modality_route") == DIAGRAM
                and normalized.get("continuity_from_scene_id") is not None):
            records.append({"scene_id": f"scene_{index:02}", "field": "continuity_from_scene_id",
                            "before": normalized["continuity_from_scene_id"], "after": None,
                            "reason": "diagram_does_not_consume_generated_reference_frame"})
            normalized = normalized | {"continuity_from_scene_id": None}
        contract = normalized.get("observable_contract") if isinstance(normalized, dict) else None
        if isinstance(contract, dict):
            states = contract.get("entity_states")
            updates = {}
            if isinstance(states, list) and all(isinstance(row, dict) for row in states):
                names = [row.get("entity_id", row.get("entity", row.get("id"))) for row in states]
                if all(isinstance(name, str) and entity_key(name) for name in names):
                    keys = [name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name)
                            else entity_key(name) for name in names]
                    if len(set(keys)) == len(keys):
                        updates["entity_states"] = {key: {k: v for k, v in row.items() if k not in ("entity_id", "entity", "id")}
                                                    for key, row in zip(keys, states)}
            state_map = updates.get("entity_states", states)
            beats = normalized.get("beats", [])
            references = []
            if isinstance(beats,list):
                references.extend(b.get("claim_id") for b in beats if isinstance(b,dict))
            if isinstance(state_map, dict):
                derived = {}
                for key,row in state_map.items():
                    if not isinstance(row,dict) or not isinstance(row.get("events",[]),list):
                        derived[key] = row
                        continue
                    events = row.get("events",[])
                    references.extend(e.get("claim_id") for e in events if isinstance(e,dict))
                    end = events[-1].get("to_state") if events and isinstance(events[-1],dict) else row.get("opening")
                    derived[key] = row | {"end":end}
                updates["entity_states"] = derived
            refs = [ref for ref in references if isinstance(ref,str)]
            if refs and ("beats" in normalized or not contract.get("claim_ids")):
                updates["claim_ids"] = list(dict.fromkeys(refs))
            relations = contract.get("relations")
            if isinstance(relations, list):
                rows = []
                for row in relations:
                    entities = row.get("entities") if isinstance(row, dict) else None
                    if isinstance(entities, list) and all(isinstance(name, str) for name in entities):
                        keys = [name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name)
                                else entity_key(name) for name in entities]
                        if len(set(keys)) == len(keys):
                            row = row | {"entities": keys}
                    rows.append(row)
                if rows != relations:
                    updates["relations"] = rows
            if updates:
                normalized = normalized | {"observable_contract": contract | updates}
                records.append({"scene_id": f"scene_{index:02}", "field": "observable_contract",
                                "reason": "canonical_entity_references", "fields": list(updates)})
        if isinstance(normalized.get("observable_contract"), dict):
            contract = expand_event_causes(normalized["observable_contract"])
            normalized = normalized | {"observable_contract": contract}
            adjusted, shifts = separate_tied_beats(contract)
            if shifts:
                normalized = normalized | {"observable_contract": adjusted}
                records.append({"scene_id": f"scene_{index:02}", "reason": "separate_tied_causal_beats",
                                "field": "observable_contract.entity_states", "shifts": shifts})
        scenes.append(normalized)
        changes.extend(records)
    if bounds is not None:
        changes.extend(_balance_durations(scenes, bounds, ceiling))
    guide = value.get("entity_style_guide")
    if isinstance(guide,list):
        guide = [row | {"geometry":row["role"],"color":row["color_hint"]}
                 if isinstance(row,dict) and "role" in row and "color_hint" in row else row for row in guide]
    if isinstance(guide, list) and any(isinstance(item, dict) and type(item.get("layer_order")) is int
                                       and item["layer_order"] == 0 for item in guide):
        guide = list(guide)
        for index, item in enumerate(guide):
            order = item.get("layer_order") if isinstance(item, dict) else None
            if type(order) is int and order >= 0:
                guide[index] = item | {"layer_order": order + 1}
                changes.append({"scene_id": "storyboard", "field": f"entity_style_guide[{index}].layer_order",
                                "before": order, "after": order + 1, "reason": "zero_based_layer_order"})
    guide, palette_changes = _normalize_palette(guide, scenes)
    return value | {"scenes": scenes, "entity_style_guide": guide}, changes + palette_changes


def _check_states(scene, duration, report):
    states = scene.get("states")
    if not isinstance(states, list) or not 1 <= len(states) <= 4:
        report("states", _count(states), "1–4 condition states")
    contract = scene.get("observable_contract")
    if isinstance(contract, dict):
        opening = contract.get("initial_state")
        if not _text(opening):
            report("observable_contract.initial_state", _length(opening), "a nonempty pose description")
    if not isinstance(states, list):
        return {}
    seen, ranges = set(), {}
    previous = 0
    for index, state in enumerate(states):
        path = f"states[{index}]"
        if not isinstance(state, dict):
            report(path, state, "an object")
            previous = None
            continue
        name, start, end, label, pose = (state.get(key) for key in
                                         ("state_id", "start", "end", "condition_label", "visual_state"))
        valid_id = _text(name) and name not in seen
        if not valid_id:
            report(f"{path}.state_id", name, "a nonempty unique ID")
        else:
            seen.add(name)
        if not _text(label) or (len(label.strip()) > 48 and not condition_label_fits(label)):
            report(f"{path}.condition_label", _length(label), "nonempty label fitting the condition overlay")
        if not _text(pose):
            report(f"{path}.visual_state", _length(pose), "a nonempty pose description")
        start_in_range = _number(start) and start >= 0 and (duration is None or start < duration)
        if not start_in_range or (previous is not None and start != previous):
            expected = f"condition state start={previous}" if previous is not None else (
                f"a finite start in [0, {duration})" if duration is not None else "a nonnegative finite start"
            )
            report(f"{path}.start", start, expected)
        end_in_range = _number(end) and end > 0 and (duration is None or end <= duration)
        if not end_in_range or (start_in_range and end <= start):
            expected = f"{start} < end <= {duration}" if start_in_range and duration is not None else "a finite end within the scene, after start"
            report(f"{path}.end", end, expected)
        elif index == len(states) - 1 and duration is not None and end != duration:
            report(f"{path}.end", end, f"end={duration}")
        if valid_id and start_in_range and end_in_range and start < end:
            ranges[name] = state
        previous = end if end_in_range else None
    return ranges


def validate_states(scene, duration, scene_id=None):
    scene_id = scene_id or scene.get("scene_id") or "scene_01"
    scene, changes = _normalize_scene(scene, scene_id)
    errors = []
    report = _reporter(errors, scene_id)
    if not isinstance(scene.get("observable_contract"), dict):
        report("observable_contract.initial_state", None, "a nonempty pose description")
    _check_states(scene, duration, report)
    if errors:
        raise PlanStructureError(errors)
    return scene["states"]


def _check_label_events(events, labels, states, duration, report):
    if not isinstance(events, list):
        report("events", _count(events), "a list of timed diagram label declarations")
        return
    known = {label for label in labels if isinstance(label, str)} if isinstance(labels, list) else set()
    seen = set()
    for index, event in enumerate(events):
        path = f"events[{index}]"
        if (not isinstance(event, dict) or event.get("kind") != "label"
                or event.keys() not in ({"kind","text","state_id"}, {"kind","text","start_s"})):
            report(path, event, "kind=label, text, and exactly one of state_id and start_s")
            continue
        text = event["text"]
        if not isinstance(text, str) or text not in known or text in seen:
            report(f"{path}.text", text, "an exact diagram_labels entry with at most one timed declaration")
        else:
            seen.add(text)
        if "state_id" in event:
            state_id = event["state_id"]
            if not isinstance(state_id, str) or state_id not in states:
                report(f"{path}.state_id", state_id, "an existing scene state_id")
        else:
            time = event["start_s"]
            if not _number(time) or time < 0 or (duration is not None and time >= duration):
                report(f"{path}.start_s", time, "a finite onset in seconds inside the scene")


def _split_shared_caption_windows(cues, states, duration):
    groups = {}
    for index, cue in enumerate(cues):
        groups.setdefault(cue.get("state_id"), []).append(index)
    for state_id, indices in groups.items():
        windows = {(cues[index]["start"], cues[index]["end"]) for index in indices}
        if len(indices) < 2 or len(windows) != 1:
            continue
        state = states.get(state_id)
        start, end = (state["start"], state["end"]) if state else (0, duration)
        boundaries = [start + (end - start) * step / len(indices) for step in range(len(indices))]
        boundaries.append(end)
        for step, index in enumerate(indices):
            cues[index] = cues[index] | {"start": boundaries[step], "end": boundaries[step + 1]}


def _check_captions(cues, ranges, states, duration, report):
    if not isinstance(cues, list) or not 1 <= len(cues) <= 3:
        report("captions", _count(cues), "one to three timed captions")
    if not isinstance(cues, list):
        return []
    state_ids = {row.get("state_id") for row in states if isinstance(row, dict)
                 and isinstance(row.get("state_id"), str)} if isinstance(states, list) else set()
    timed = []
    for index, cue in enumerate(cues):
        path = f"captions[{index}]"
        if not isinstance(cue, dict):
            report(path, cue, "an object with nonempty caption text")
            continue
        if not _text(cue.get("text")):
            report(f"{path}.text", cue.get("text"), "nonempty caption text")
        state_id = cue.get("state_id")
        if state_id is not None and (not isinstance(state_id, str) or state_id not in state_ids):
            report(f"{path}.state_id", state_id, f"an existing state ID from {sorted(state_ids)}")
        state = ranges.get(state_id) if isinstance(state_id, str) else None
        if state_id is None:
            lo, hi = 0, duration
        elif state is not None:
            lo, hi = state["start"], state["end"]
        else:
            lo, hi = 0, None
        if "start" not in cue and "end" not in cue:
            if hi is not None:
                timed.append(cue | {"start": lo, "end": hi})
            continue
        left, right = cue.get("start"), cue.get("end")
        start_ok = _number(left) and lo <= left and (hi is None or left < hi)
        if not start_ok:
            report(f"{path}.start", left, f"finite start in [{lo}, {hi})" if hi is not None else "a finite nonnegative start")
        end_ok = _number(right) and (hi is None or right <= hi) and (not start_ok or left < right)
        if not end_ok:
            rule = f"end in ({left if start_ok else lo}, {hi}]" if hi is not None else "a finite end greater than start"
            report(f"{path}.end", right, f"{rule} (Caption extends beyond its declared state or has an invalid end)")
        if start_ok and end_ok and hi is not None:
            timed.append(cue)
    _split_shared_caption_windows(timed, ranges, duration)
    return timed


def _wan_limits(budget_config):
    return {key + "_limit": (budget_config or {}).get(key + "_limit", CAPS[key])
            for key in ("wan_t2i", "wan_i2v")}


def compute_max_generative_scenes(budget_config, total_scenes):
    limits = _wan_limits(budget_config)
    return max(0, min(2, total_scenes - 1, limits["wan_t2i_limit"] // 2,
                      limits["wan_i2v_limit"] - 1))


def validate_plan(value, facts, total_duration, backend="auto", scene_max_duration=None, *,
                  budget_config=None, duration_range=None, reviewed_fallbacks=(), registry=None):
    if scene_max_duration is None:
        shots=value.get("scenes") if isinstance(value,dict) else None
        mixed=(isinstance(shots,list) and len(shots) in SCENE_COUNTS and len(shots) >= 2 and all(isinstance(s,dict) for s in shots)
               and shots[0].get("archetype")=="natural_motion" and all(s.get("modality_route")==DIAGRAM for s in shots[1:]))
        scene_max_duration=11 if mixed else 10
    from ..harness.archetypes import ArchetypeRegistry
    registry = registry or ArchetypeRegistry()
    normalized, normalizations = _normalize_plan(value, duration_range, scene_max_duration,
                                                   compiled_names=registry.compiled_plugins())
    return _validate_normalized_plan(normalized, normalizations, facts, total_duration, backend, scene_max_duration,
                                     budget_config=budget_config, duration_range=duration_range,
                                     reviewed_fallbacks=reviewed_fallbacks, registry=registry)


def _validate_normalized_plan(value, normalizations, facts, total_duration, backend, ceiling,
                              require_mixed=False, *, registry, budget_config=None,
                              duration_range=None, reviewed_fallbacks=()):
    errors = []
    report_board = _reporter(errors, "storyboard")
    if not isinstance(value, dict):
        report_board("proposal", value, "a storyboard object")
        raise PlanStructureError(errors)
    scenes = value.get("scenes")
    if not isinstance(scenes, list) or len(scenes) not in SCENE_COUNTS:
        report_board("scenes", _count(scenes), "one to five scenes covering the requested lesson")
    styles = value.get("entity_style_guide")
    style_error_start = len(errors)
    _check_style_guide(styles, report_board)
    style_valid = len(errors) == style_error_start
    if not isinstance(scenes, list):
        raise PlanStructureError(errors)
    limits = _wan_limits(budget_config)
    cap = 0 if backend == "manim" else compute_max_generative_scenes(limits, len(scenes))
    generated_count = sum(isinstance(scene, dict) and scene.get("modality_route") == GENERATIVE
                          for scene in scenes)
    if (backend != "manim" and generated_count == len(scenes)
            and all(isinstance(s, dict) and s.get("archetype") == "natural_motion" for s in scenes)):
        cap=min(len(scenes),limits["wan_i2v_limit"]-1,limits["wan_t2i_limit"])
    if generated_count > cap:
        basis = ", ".join(f"{name}={value}" for name, value in limits.items())
        report_board("max_generative_scenes", generated_count,
                     f"<= {cap} for {len(scenes)} scenes ({basis}, backend={backend}); move excess shots to {DIAGRAM}")
    minimum, maximum = duration_range or (total_duration, total_duration)
    total_rule = (f"between {minimum} and {maximum} seconds inclusive" if minimum != maximum
                  else f"exactly {maximum} seconds")
    if duration_range is not None:
        max_possible = ceiling * len(scenes)
        min_possible = sum(MIN_SCENE_DURATION.get(scene["modality_route"], 0)
                           for scene in scenes if isinstance(scene, dict)
                           and isinstance(scene.get("modality_route"), str))
        if max_possible < minimum or min_possible > maximum:
            report_board("duration_capacity", len(scenes),
                         f"at least {min_possible} and at most {max_possible} seconds with these scenes, "
                         f"which must intersect the requested [{minimum}, {maximum}] seconds")
    compiled_names = registry.compiled_plugins()
    # Report static failures together with duration, evidence and plugin issues.
    # Keep precise domain diagnostics when both checks address the same field.
    static = {}
    for issue in draft_errors(value):
        static.setdefault(issue["scene_id"], []).append(issue)
    registered = registry.plugin_names()
    known = {claim["id"] for claim in facts["claims"]}
    covered, routes, timeline = set(), set(), []
    durations = []
    start = 0
    for index, scene in enumerate(scenes, 1):
        sid = f"scene_{index:02}"
        report = _reporter(errors, sid)
        previous_errors = len(errors)
        if not isinstance(scene, dict):
            report("scene", scene, "an object")
            continue
        route = scene.get("modality_route")
        archetype = scene.get("archetype")
        if archetype=="natural_motion" and scene.get("visual_scale")==MICRO:
            report("archetype",archetype,f"microscopic mechanism needs a compiled plugin: {sorted(compiled_names)}")
        if route == DIAGRAM:
            if not isinstance(archetype,str) or archetype not in compiled_names | {"unsupported"}:
                report("archetype", archetype, f"one of {sorted(compiled_names)} or unsupported with unsupported_reason")
            elif archetype == "unsupported" and not _text(scene.get("unsupported_reason")):
                report("unsupported_reason", scene.get("unsupported_reason"), "required missing rendering capability")
        elif route == GENERATIVE and archetype not in (None,"natural_motion"):
            report("archetype", archetype, "natural_motion on natural video")
        valid_route = isinstance(route, str) and route in ROUTES
        if not valid_route:
            report("modality_route", route, f"one of {sorted(ROUTES)}")
        else:
            routes.add(route)
            if backend == "manim" and route != DIAGRAM:
                report("modality_route", route, f"{DIAGRAM} for the Manim backend")
        scale = scene.get("visual_scale")
        if scale is not None and scale not in (MICRO, MACRO):
            report("visual_scale", scale, f"{MICRO} or {MACRO}")
        view = scene.get("view_mode", "schematic" if route == DIAGRAM else "natural")
        if view not in ("schematic", "natural"):
            report("view_mode", view, "schematic or natural")
        duration = scene.get("duration")
        floor = MIN_SCENE_DURATION[route] if valid_route else min(MIN_SCENE_DURATION.values())
        if type(duration) is not int or not floor <= duration <= ceiling:
            report("duration", duration, f"integer in [{floor}, {ceiling}] for {route!r} (plan total {total_rule})")
        if type(duration) is int:
            durations.append(duration)

        contract = scene.get("observable_contract")
        if not isinstance(contract, dict):
            report("observable_contract", contract, "an object")
        else:
            if "transition" in contract and (problem := transition_problem(contract["transition"])):
                report("observable_contract.transition", contract["transition"], problem)
            ids = contract.get("claim_ids")
            string_ids = [item for item in ids if isinstance(item, str)] if isinstance(ids, list) else []
            covered.update(set(string_ids) & known)
            if not isinstance(ids, list) or not ids or len(ids) != len(set(string_ids)) or set(string_ids) - known:
                report("observable_contract.claim_ids", ids, f"nonempty distinct IDs from {sorted(known)} (no unknown claims)")
            simplifications = contract.get("allowed_simplifications", [])
            if not isinstance(simplifications, list) or any(not _text(item) for item in simplifications):
                report("observable_contract.allowed_simplifications", simplifications, "a list of nonempty strings")

        span = duration if _number(duration) and duration > 0 else None
        ranges = _check_states(scene, span, report)
        timed = _check_captions(scene.get("captions"), ranges, scene.get("states"), span, report)
        labels = scene.get("diagram_labels", [])
        plugin = registry.plugins.get(archetype) if isinstance(archetype, str) else None
        label_limit = plugin.visual_limits["max_managed_labels"] if plugin else 5
        if not isinstance(labels, list) or len(labels) > label_limit:
            report("diagram_labels", _count(labels),
                   f"at most {label_limit} labels under visual_limits; combine compatible labels without dropping identity")
        if isinstance(labels, list):
            for label_index, label in enumerate(labels):
                if not _text(label) or len(label.strip()) > 35:
                    report(f"diagram_labels[{label_index}]", _length(label), "1–35 characters")
        if "events" in scene:
            if route == DIAGRAM:
                _check_label_events(scene["events"], labels, ranges, span, report)
            elif scene["events"]:
                report("events", scene["events"], "timed diagram labels only on compiled diagrams")
        if isinstance(contract, dict) and "subject_ids" in contract:
            subjects = contract["subject_ids"]
            known_subjects = {item["entity"] for item in styles} if style_valid else set()
            if (not isinstance(subjects, list) or not all(isinstance(key, str) and key in known_subjects
                    for key in subjects) or len(set(subjects)) != len(subjects)):
                report("observable_contract.subject_ids", subjects, "unique exact entity names from the style guide")
        for issue in static.get(sid, ()):
            if not any(e["field"] == issue["field"] for e in errors[previous_errors:]):
                errors.append(issue)
        scoped_guide = (scope_entity_style_guide(scene, styles)
                        if style_valid and len(errors) == previous_errors else [])
        if isinstance(contract, dict) and "relative_width" in contract:
            problem = width_error(contract["relative_width"], span)
            if problem:
                report("observable_contract.relative_width", contract["relative_width"], problem)
        if isinstance(contract, dict) and "visible_relations" in contract:
            problem = visible_relation_error(contract["visible_relations"], scoped_guide, span)
            if problem or (contract["visible_relations"] and route != DIAGRAM):
                report("observable_contract.visible_relations", contract["visible_relations"],
                       problem or "palette-bound programmatic diagram")
        if isinstance(contract, dict) and "allowed_projection" in contract:
            permitted = contract["allowed_projection"]
            names = {row["entity"] for row in scoped_guide}
            if not isinstance(permitted, list) or any(
                not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k] in names for k in ("front", "back"))
                or row["front"] == row["back"] or not _text(row.get("reason"))
                or not all(_number(row.get(k)) for k in ("start", "end")) or not _number(duration)
                or not 0 <= row["start"] < row["end"] <= duration for row in permitted
            ):
                report("allowed_projection", permitted, "distinct scoped foreground and background entities, reason and valid scene seconds")
        if route == DIAGRAM and isinstance(contract, dict):
            if isinstance(archetype,str) and archetype in registered:
                authored = contract.get("presentation", {})
                canonical = {"simultaneous_panels":1, "renderer":"compiled", "spanning_entities":[]}
                if not isinstance(authored,dict) or any(authored.get(k,v)!=v for k,v in canonical.items()):
                    report("observable_contract.presentation", authored, "one compiled panel with no spanning entities")
                contract = contract | {"presentation":canonical}
                scene = scene | {"observable_contract":contract}
            presentation, problem = diagram_presentation(scene, scoped_guide, compiled_names=compiled_names)
            if problem:
                report("observable_contract.presentation", contract.get("presentation"), problem)
            elif presentation["simultaneous_panels"] > 1 or "presentation" in contract or presentation.get("required_geometry"):
                scene = scene | {"observable_contract": contract | {"presentation": presentation}}
        visual_scale = (infer_visual_scale(scene, scoped_guide) if route == GENERATIVE
                        and len(errors) == previous_errors else scale if route == DIAGRAM else None)
        if route == GENERATIVE and visual_scale == MICRO and sid not in reviewed_fallbacks:
            report("modality_route", route, "PROGRAMMATIC_DIAGRAM for microscopic mechanisms")
        if route == DIAGRAM and view == "natural":
            report("modality_route", route, "GENERATIVE_VISUAL for natural whole-organism or whole-organ views")
        continuity = scene.get("continuity_from_scene_id")
        if continuity is not None and style_valid and len(errors) == previous_errors:
            prior = next((entry for entry in timeline if entry["scene_id"] == continuity), None)
            current_keys = {entity_key(item["entity"]) for item in scoped_guide}
            if (route != GENERATIVE or not prior or prior["modality_route"] != GENERATIVE
                or prior["visual_scale"] != visual_scale
                or not current_keys.intersection(entity_key(item["entity"]) for item in prior["entity_style_guide"])):
                report("continuity_from_scene_id", continuity,
                       "earlier generated scene ID sharing the subject's style entities at the same visual scale, or null")
        if len(errors) != previous_errors:
            continue
        timeline.append({
            **({"unsupported_reason":scene["unsupported_reason"]} if archetype=="unsupported" else {}),
            **({"archetype":scene["archetype"]} if isinstance(scene.get("archetype"),str) else {}),
            **{key: scene[key] for key in ("title", "design", "modality_route", "duration", "observable_contract")},
            **({"diagram_labels": labels} if "diagram_labels" in scene else {}),
            **({"events":scene["events"]} if scene.get("events") else {}),
            "view_mode": view,
            **({"visual_scale": visual_scale} if visual_scale else {}),
            "states": scene["states"], "captions": timed, "route_reason": scene.get("route_reason", ""),
            "entity_style_guide": scoped_guide, "continuity_from_scene_id": continuity,
            "scene_id": sid, "start": start, "end": start + duration,
        })
        start += duration
    generated = [entry for entry in timeline if entry["modality_route"] == GENERATIVE]
    scoped = {entry["scene_id"]: scope_entity_style_guide(entry, styles) for entry in generated} if not errors else {}
    for entry in generated:
        scene_id = entry["scene_id"]
        if scene_id in scoped:
            shared = [item for item in scoped[scene_id]
                      if any(item in guide for key, guide in scoped.items() if key != scene_id)]
            if shared:
                entry["shared_appearance_lock"] = shared
    if covered != known:
        report_board("scenes[*].observable_contract.claim_ids", sorted(covered), f"coverage of all frozen IDs {sorted(known)}")
    if len(durations) == len(scenes) and not minimum <= sum(durations) <= maximum:
        report_board("scenes[*].duration", sum(durations), total_rule)
    if DIAGRAM not in routes and (require_mixed or not all(isinstance(s,dict) and s.get("archetype")=="natural_motion" for s in scenes)):
        report_board("scenes[*].modality_route", sorted(routes), f"at least one {DIAGRAM}")
    if require_mixed and GENERATIVE not in routes:
        report_board("scenes[*].modality_route", sorted(routes), f"at least one {GENERATIVE} for mixed evaluation")
    for issue in static.get("storyboard", ()):
        if not any(e["scene_id"] == "storyboard" and e["field"] == issue["field"] for e in errors):
            errors.append(issue)
    if not errors:
        errors.extend(validate_scene_relations(timeline, known))
    if errors:
        raise PlanStructureError(errors)
    return {"fact_sheet_sha256": digest(facts), "entity_style_guide": styles, "scenes": timeline,
            "normalizations": normalizations, "max_generative_scenes": cap,
            **({"duration_range": [minimum, maximum], "total_duration": start} if duration_range else {})}
