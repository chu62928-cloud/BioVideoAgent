"""Frozen scene relationships, entity state transitions and repair evidence."""
from .causal_order import causal_findings

import re
from math import isfinite

from .visible_relations import KINDS as PIXEL_RELATIONS

RELATION_TYPES = {"leader", "contact", "separation", "state"}
SPECIMEN_GUIDANCE = """For comparisons of different physical samples, give each sample its own stable
specimen_id on its entity_states rows and use separate entity IDs for its parts. Keep these IDs
through camera changes and returns to that sample. At a cut to a fresh sample, identify the
sample and condition in the visible cue or caption and establish its opening state. Review
that each panel shows the declared sample, initial condition and outcome. Use the same
identity when the lesson follows one sample under a changed condition."""
RELATION_PROMPT = """
Use stable ASCII machine IDs for the same physical entities throughout the storyboard.
Machine IDs match [A-Za-z][A-Za-z0-9_-]{0,63}. Put localized text in captions and labels. Add
observable_contract.entity_states keyed by entity ID when a mechanism depends on
persistent state. Each row has opening and end (short canonical state tokens),
visible (boolean, default true), and events (ordered objects with at_frac,
to_state and claim_id). An opening can be omitted to inherit the preceding end.
Each changed state needs an observable event with a frozen claim ID. Keep an
offscreen entity's state, and set visible=false. For discrete gate states use
open/closed when those are supported, otherwise keep the supported end state.
Set time_jump=true only for
an intentional elapsed-time jump already expressed in the scene. A camera or
scale change keeps identity and state.
For a narrated causal sequence, attach caused_by:[entity_id,state_token] to the effect event.
The compiler materializes the causal_links array from these immediate dependencies. Reference actual
visible entity_states events. For a separately narrated stimulus, driver and response,
use two links with a shared middle event. Stage the driver visibly before its outcome.
Times are instructional beats, never an assertion of a measured biological delay.
For simultaneous relations or descriptions of appearance omit the sequence.
For machine-checkable visual requirements, add observable_contract.relations:
[{id,kind,entities,start_frac,end_frac,claim_id,side,mode}]. Use diagram IDs for
entities and reuse these IDs when compiling. For contact/separation put the inner
entity first, outer second; side is left/right/top/bottom/all, mode point/edge.
Use contact/separation only for directly nested outlines. A distinct structure
crossing a divider belongs in presentation.spanning_entities with its exact label.
Give its observable changes a state record and depict its opening or motion on the timeline.
Link physical relations to a frozen claim. Declare the times when the relation
must hold, rather than the whole approach. Other visual requirements remain in
the observable contract. For a leader, put the annotated drawing ID in entities
and optionally give allow_crossing (IDs of intentionally crossed structures).
"""


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", value)


def _fraction(value):
    return type(value) in (float, int) and isfinite(value) and 0 <= value <= 1


def _state(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 80


def validate_scene_relations(timeline, known):
    """Resolve implicit openings and return structured findings for scoped planning repair."""
    last = {}
    specimens = {}
    errors = []
    for scene in timeline:
        sid = scene["scene_id"]
        contract = scene["observable_contract"]
        claims = set(contract.get("claim_ids", ())) & known

        def issue(field, observed, expected, **details):
            errors.append({"scene_id": sid, "field": f"observable_contract.{field}",
                           "got": observed, "expected": expected, **details})

        relations = contract.get("relations", [])
        if not isinstance(relations, list) or len(relations) > 16:
            issue("relations", relations, "at most 16 relationship records")
            relations = []
        ids = set()
        for row in relations:
            if not isinstance(row, dict):
                issue("relations", row, "a relationship object")
                continue
            key, kind, entities = (row.get(field) for field in ("id", "kind", "entities"))
            start, end = row.get("start_frac"), row.get("end_frac")
            provenance = row.get("claim_id")
            crossing = row.get("allow_crossing", [])
            if row.get("kind", row.get("type")) in PIXEL_RELATIONS:
                issue("relations", row, "Pixel relations belong in visible_relations with id, kind, source, target, "
                      "targets and start/end in seconds. For a transient moving object crossing a region, "
                      "express the motion in the entity timeline and visible_action for visual review.",
                      related_fields=["observable_contract.visible_relations", "observable_contract.entity_states",
                                      "observable_contract.visible_action"])
                continue
            if isinstance(kind, str) and kind not in RELATION_TYPES:
                issue("relations", row, f"supported geometry relations: {sorted(RELATION_TYPES)}; "
                      "describe other mechanisms in visible_action, scene states and captions for independent review")
                continue
            if isinstance(kind, str) and kind in RELATION_TYPES - {"leader"} and isinstance(provenance, str) and provenance not in claims:
                issue("relations", row, f"relation {key} cites {provenance}; its scene claim_ids are {sorted(claims)}. "
                      "Bind to a supported scene claim or explicitly include the relevant frozen claim in this scene.")
                continue
            if isinstance(entities, list) and any(not _identifier(item) for item in entities):
                issue("relations", row, "entities must be stable ASCII machine IDs matching [A-Za-z][A-Za-z0-9_-]{0,63}. "
                      "Use the same IDs in entity_states, keep localized display names in labels.")
                continue
            if (not _identifier(key) or key in ids or not isinstance(kind, str) or kind not in RELATION_TYPES
                    or not isinstance(entities, list) or len(entities) != (2 if kind in ("contact", "separation") else 1)
                    or not all(_identifier(item) for item in entities) or len(set(entities)) != len(entities)
                    or not _fraction(start) or not _fraction(end) or start >= end
                    or (kind != "leader" and (not isinstance(provenance, str) or provenance not in claims))
                    or (kind in ("contact", "separation") and (row.get("side") not in
                        ("left", "right", "top", "bottom", "all") or row.get("mode") not in ("point", "edge")))
                    or not isinstance(crossing, list) or any(not _identifier(item) for item in crossing)):
                issue("relations", row, "unique IDs, valid entities and time window, with scene claim and geometry options where required")
                continue
            ids.add(key)
        rows = contract.get("entity_states", {})
        if isinstance(rows, list) and all(isinstance(row, dict) and _identifier(row.get("entity_id"))
                                          for row in rows):
            by_id = {row["entity_id"]: {k: v for k, v in row.items() if k != "entity_id"} for row in rows}
            if len(by_id) == len(rows):
                rows = by_id
        jump = contract.get("time_jump", False)
        if type(jump) is not bool:
            issue("time_jump", jump, "a boolean")
        if jump is True:
            last.clear()
        if not isinstance(rows, dict) or len(rows) > 24:
            issue("entity_states", rows, "object keyed by at most 24 stable entity IDs")
            continue
        normalized = {}
        for key, row in rows.items():
            field = f"entity_states.{key}"
            if not _identifier(key) or not isinstance(row, dict):
                issue("entity_states", {key: row}, "key must be a stable ASCII identifier matching [A-Za-z][A-Za-z0-9_-]{0,63}, and value must be a state object")
                continue
            specimen = row.get("specimen_id", specimens.get(key))
            if "specimen_id" in row and not _identifier(specimen):
                issue(field + ".specimen_id", specimen, "a stable ASCII specimen identifier")
                continue
            if key in specimens and specimen != specimens[key]:
                issue(field + ".specimen_id", specimen,
                      f"entity {key} belongs to {specimens[key]}; give the new sample a distinct entity ID")
                continue
            if specimen is not None:
                specimens[key] = specimen
                row = row | {"specimen_id": specimen}
            previous = last.get(key)
            opening = row.get("opening", previous["end"] if previous else None)
            end = row.get("end")
            events = row.get("events", [])
            visible = row.get("visible", True)
            if not _state(opening) or not _state(end) or type(visible) is not bool or not isinstance(events, list) or len(events) > 8:
                issue(field, row, "opening, end, visibility, and up to eight state events")
                continue
            if previous and previous["end"] != opening:
                issue(field + ".opening", opening, previous["end"], entity_id=key,
                      prior_scene_id=previous["scene_id"], prior_end=previous["end"],
                      current_events=events, claim_ids=sorted(claims))
            state, at = opening, 0.
            transitions = []
            for event in events:
                if (not isinstance(event, dict) or not _fraction(event.get("at_frac"))
                        or event["at_frac"] <= at or not _state(event.get("to_state"))
                        or not isinstance(event.get("claim_id"), str)
                        or event["claim_id"] not in claims):
                    issue(field + ".events", event, "ordered observable changes after the inherited opening with a scene claim",
                          entity_id=key, current_events=events, claim_ids=sorted(claims))
                    continue
                at = event["at_frac"]
                if event["to_state"] != state:
                    transitions.append(event)
                    state = event["to_state"]
            if state != end:
                issue(field + ".end", end, state, entity_id=key, current_events=events, claim_ids=sorted(claims))
            normalized[key] = row | {"opening": opening, "visible": visible, "events": transitions}
            last[key] = {"end": end, "scene_id": sid}
        if "entity_states" in contract or last:
            inherited = {key: {"opening": row["end"], "end": row["end"], "visible": False, "events": []}
                         for key, row in last.items() if key not in normalized}
            for key in inherited.keys() & specimens.keys():
                inherited[key]["specimen_id"] = specimens[key]
            scene["observable_contract"] = contract | {"entity_states": normalized | inherited}
        for finding in causal_findings(scene["observable_contract"], claims):
            issue("causal_links", contract.get("causal_links"), finding)
    return errors


def relation_targets(errors, proposal):
    if not isinstance(proposal, dict) or not errors:
        return []
    ids = {}
    for row in errors:
        key = row.get("entity_id")
        if not key:
            return []
        ids.setdefault((row["scene_id"], key), []).append(row)
    scenes = {f"scene_{index:02}": scene for index, scene in enumerate(proposal["scenes"], 1)}
    return [{"scene_id": sid, "entity_id": key, "findings": findings,
             "current_state": scenes[sid]["observable_contract"]["entity_states"][key]}
            for (sid, key), findings in ids.items()]


def apply_relation_repair(proposal, targets, reply):
    allowed = {(row["scene_id"], row["entity_id"]): row for row in targets}
    if not isinstance(reply, dict) or not isinstance(reply.get("repairs"), list):
        raise ValueError("Expected repairs array")
    updated = list(proposal["scenes"])
    seen = set()
    shared_edits = {}
    for row in reply["repairs"]:
        if not isinstance(row, dict):
            raise ValueError("Expected a repair object")
        sid, key = row.get("scene_id"), row.get("entity_id")
        if (not isinstance(sid, str) or not isinstance(key, str) or (sid, key) not in allowed
                or (sid, key) in seen):
            raise ValueError("Expected each target scene_id and entity_id exactly once")
        target = allowed[sid, key]
        state = row.get("state")
        fields = {f["field"].rsplit(".", 1)[-1] for f in target["findings"]}
        if isinstance(state, str) and len(fields) == 1 and fields <= {"opening", "end"}:
            field = next(iter(fields))
            state = target["current_state"] | {field: state}
        if not isinstance(state, dict):
            raise ValueError(f"{sid}.{key}.state requires a state object with opening, events and end")
        original = target["current_state"]
        if "specimen_id" in original and "specimen_id" not in fields:
            if state.get("specimen_id", original["specimen_id"]) != original["specimen_id"]:
                raise ValueError(f"{sid}.{key}: a state repair cannot reassign the specimen")
            state = state | {"specimen_id": original["specimen_id"]}
        scene_fields = ("initial_state", "visible_action", "end_state", "time_jump")
        for field in scene_fields:
            if field in state:
                if field in row and row[field] != state[field]:
                    raise ValueError(f"Conflicting {field} in transition repair")
                row = row | {field: state[field]}
                state = {k: v for k, v in state.items() if k != field}
        seen.add((sid, key))
        index = int(sid.removeprefix("scene_")) - 1
        scene = updated[index]
        contract = scene["observable_contract"]
        state_rows = contract["entity_states"] | {key: state}
        changes = {field: row[field] for field in ("states", "captions", "design") if field in row}
        text = {field: row[field] for field in (*scene_fields, "causal_links") if field in row}
        for field, value in (changes | text).items():
            if (sid, field) in shared_edits and shared_edits[sid, field] != value:
                raise ValueError(f"Conflicting edits to {sid}.{field}")
            shared_edits[sid, field] = value
        updated[index] = scene | changes | {"observable_contract": contract | text | {"entity_states": state_rows}}
    if seen != set(allowed):
        raise ValueError("Missing repair for a requested entity")
    return proposal | {"scenes": updated}


def comparison(before, after):
    old = {row["id"]: row for row in before}
    new = {row["id"]: row for row in after}
    rows = []
    for key, left in old.items():
        right = new.get(key)
        if right is None or right["status"] == "UNMEASURED":
            status = "REGRESSION" if left["status"] == "PASS" else "UNMEASURED"
        elif left["status"] == "PASS":
            status = "UNCHANGED" if right["status"] == "PASS" else "REGRESSION"
        elif right["status"] == "PASS":
            status = "RESOLVED" if left["status"] == "FAIL" else "MEASURED"
        elif right.get("violation", 0) < left.get("violation", 0):
            status = "IMPROVED"
        else:
            status = "UNCHANGED"
        rows.append({"id": key, "status": status, "before": left, "after": right})
    rows.extend({"id": key, "status": "REGRESSION", "before": None, "after": row}
                for key, row in new.items() if key not in old and row["status"] == "FAIL")
    return rows


def align_contour_timing(scene, ir):
    """Apply an explicit hold or arrival time to the matching geometric transition."""
    contract = scene.get("observable_contract", {})
    regions = ir.get("compartments", [])
    parents = {inner["id"]: outer["id"] for outer, inner in zip(regions, regions[1:])}
    events = list(ir.get("events", []))
    regions = list(regions)
    for relation in contract.get("relations", []):
        if relation["kind"] not in ("contact", "separation"):
            continue
        target, parent = relation["entities"]
        state = contract.get("entity_states", {}).get(target, {})
        if parents.get(target) != parent:
            continue
        pose = "flush_to_parent" if relation["kind"] == "contact" else "detached_organic"
        matching = [event for event in events if event.get("target_id") == target
                    and event.get("type") == "compartment_transform" and event.get("to_state") == pose]
        if len(matching) != 1:
            continue
        event = matching[0]
        if state and state["opening"] == state["end"] and not state["events"] and relation["kind"] == "contact":
            if any(other is not event and other.get("type") == "compartment_transform"
                   and other.get("target_id") == target for other in events):
                continue
            regions = [row | {"initial_state": pose} if row["id"] == target else row for row in regions]
            events.remove(event)
        elif relation["start_frac"] > 0:
            stop = relation["start_frac"]
            if stop < event["end_frac"]:
                start = max(0, stop - (event["end_frac"] - event["start_frac"]))
                events[events.index(event)] = event | {"start_frac": start, "end_frac": stop}
    for target, state in contract.get("entity_states", {}).items():
        changes = state.get("events", [])
        indices = [i for i, event in enumerate(events) if event.get("type") == "compartment_transform"
                   and event.get("target_id") == target]
        if len(changes) == len(indices) == 1:
            i = indices[0]
            event = events[i]
            end = changes[0]["at_frac"]
            if end > 0 and event["to_state"] in {"expanded", "shrunk"}:
                events[i] = event | {"start_frac": max(0., end - (event["end_frac"] - event["start_frac"])),
                                     "end_frac": end}
    return ir | {"compartments": regions, "events": events} if ir.get("archetype") == "nested_compartments" else ir


def compiled_relations(scene, ir):
    rows = list(scene.get("observable_contract", {}).get("relations", []))
    entity_ids = {row["id"] for field in ("compartments", "channels", "nodes", "particle_populations", "events")
                  for row in ir.get(field, [])}
    if "barrier" in ir:
        entity_ids.add(ir["barrier"]["id"])
    entity_ids.add("exterior")
    missing = [row["id"] for row in rows if row["kind"] != "state"
               and not set(row["entities"] + row.get("allow_crossing", [])) <= entity_ids]
    if missing:
        raise ValueError("Bind relationship entities to diagram IDs: " + ", ".join(missing))
    explicit_pairs = {tuple(row["entities"]) for row in rows if row["kind"] in ("contact", "separation")}
    if ir.get("archetype") == "nested_compartments":
        layers = ir["compartments"]
        for parent, inner in zip(layers, layers[1:]):
            pair = (inner["id"], parent["id"])
            if pair in explicit_pairs:
                continue
            events = [e for e in ir["events"] if e["type"] == "compartment_transform" and e["target_id"] == pair[0]]
            phases = [(0, inner["initial_state"], "opening")]
            phases.extend((e["end_frac"], e["to_state"], e["id"]) for e in events)
            for index, (start, pose, key) in enumerate(phases):
                stop = events[index]["start_frac"] if index < len(events) else 1
                # A transform ending at scene end is represented by the final available frame.
                if start >= 1:
                    start = 1 - 1 / max(2, round(scene["duration"] * 30))
                if pose in ("flush_to_parent", "detached_organic") and start < stop:
                    rows.append({"id": f"contour:{pair[0]}:{key}", "entities": list(pair),
                                 "kind": "contact" if pose == "flush_to_parent" else "separation",
                                 "side": "all", "mode": "edge", "start_frac": start, "end_frac": stop,
                                 "source": "diagram:" + key})
    states = scene.get("observable_contract", {}).get("entity_states", {})
    for channel in ir.get("channels", []):
        key = channel["id"]
        state = states.get(key)
        if not state or not state["visible"] or state["opening"] not in ("open", "closed"):
            continue
        transitions = [event for event in ir["events"] if event["type"] == "gate_change" and event["channel_id"] == key]
        phases = [(0, state["opening"])] + [(event["end_frac"], event["to_gate"]) for event in transitions]
        for index, (start, pose) in enumerate(phases):
            end = transitions[index]["start_frac"] if index < len(transitions) else 1
            if start < end:
                rows.append({"id": f"state:{key}:{index}", "kind": "state", "entities": [key],
                             "start_frac": start, "end_frac": end, "expected_state": pose,
                             "source": "entity_states", **({"claim_id": state["events"][index-1]["claim_id"]}
                             if index and index <= len(state["events"]) else {})})
    return rows


def observations(scene, canvas, *, video_sha256=None):
    """Summarize the worst observed sample in each relation's verification window."""
    declared = {r["id"]: r for r in scene.get("observable_contract", {}).get("relations", [])}
    groups = {key: [] for key in declared}
    for sample in (canvas or {}).get("relation_samples", []):
        for row in sample["observations"]:
            groups.setdefault(row["id"], []).append(row | {"time_s": sample["time_s"]})
    for issue in (canvas or {}).get("issues", []):
        if not issue["type"].startswith(("leader_line", "dangling_leader")):
            continue
        for key in issue.get("object_ids", []):
            if key in groups and groups[key] and groups[key][0]["kind"] == "leader":
                row = min(groups[key], key=lambda item: abs(item["time_s"] - issue["time_s"]))
                groups[key].append(row | {"status": "FAIL", "violation": max(row.get("violation", 0), 1),
                                          "canvas_issue": issue})
    result = []
    rank = {"PASS": 0, "UNMEASURED": 1, "FAIL": 2}
    for key, samples in groups.items():
        sample = max(samples, key=lambda row: (rank[row["status"]], row.get("violation", 0))) if samples else (
            declared[key] | {"status": "UNMEASURED", "reason": "no bound rendered evidence"})
        result.append(sample | {"sample_count": len(samples), "video_sha256": video_sha256,
                                "owner": "compiler" if sample["kind"] != "state" else "planning",
                                "retest": "same relationship and render time window"})
    return result


def prior_leader_paths(candidate):
    return {row["entities"][0]: row["path"] for row in candidate.get("relation_observations", [])
            if row["kind"] == "leader" and row["status"] == "FAIL" and row.get("path")}


def check_compiled_states(scene, ir):
    """Bind supported state transitions to the compiler's actual timeline."""
    states = scene.get("observable_contract", {}).get("entity_states", {})
    for fields, initial, event_type, target, outcome in (
        ("channels", "initial_gate", "gate_change", "channel_id", "to_gate"),
        ("compartments", "initial_state", "compartment_transform", "target_id", "to_state"),
    ):
        for row in ir.get(fields, []):
            key = row["id"]
            contract = states.get(key)
            if not contract or initial not in row or contract["opening"] not in (
                    {"open", "closed"} if fields == "channels" else
                    {"normal", "expanded", "shrunk", "flush_to_parent", "detached_organic"}):
                continue
            actual = [e for e in ir["events"] if e["type"] == event_type and e[target] == key]
            expected = contract["events"]
            if (row[initial] != contract["opening"] or len(actual) != len(expected)
                    or any(a[outcome] != ("closed" if fields == "channels" and b["to_state"] == "inactivated" else b["to_state"])
                           or abs(a["end_frac"] - b["at_frac"]) > .05
                           for a, b in zip(actual, expected))):
                raise ValueError(f"Diagram state for {key} must match inherited opening and declared event times")
