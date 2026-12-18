"""Resolve causal links against the visible state-change timeline of a shot."""


def causal_findings(contract, claims):
    links = contract.get("causal_links", [])
    if not isinstance(links, list) or len(links) > 24:
        return ["causal_links must be an array of at most 24 visible dependencies"]
    rows = contract.get("entity_states", {})
    findings = []
    for index, link in enumerate(links):
        if not isinstance(link, dict) or not isinstance(link.get("claim_id"), str) or link["claim_id"] not in claims:
            findings.append(f"link {index + 1}: cite a frozen claim assigned to this shot")
            continue
        times = []
        for role in ("cause", "effect"):
            ref = link.get(role)
            if not isinstance(ref, list) or len(ref) != 2 or not all(isinstance(x, str) for x in ref):
                findings.append(f"link {index + 1}: supply {role} as [entity_id, state] in "
                                "{cause:[entity_id,state], effect:[entity_id,state], claim_id:id}. "
                                "The timeline supplies the times.")
                continue
            entity, state = ref
            row = rows.get(entity, {}) if isinstance(rows, dict) else {}
            if not isinstance(row, dict) or row.get("visible", True) is not True:
                break
            if not isinstance(row.get("events", []), list):
                break
            matches = [event.get("at_frac") for event in row.get("events", [])
                       if isinstance(event, dict) and event.get("to_state") == state]
            if role == "cause" and row.get("opening") == state:
                matches.insert(0, 0)
            if len(matches) != 1 or type(matches[0]) not in (int, float) or not 0 <= matches[0] <= 1:
                findings.append(f"link {index + 1}: {role} {ref} matches times {matches}; "
                                f"opening={row.get('opening')!r}, visible transitions={row.get('events', [])!r}. "
                                "A held opening pose may establish a cause; an effect requires a later change.")
                continue
            times.append(matches[0])
        if len(times) != 2:
            findings.append(f"link {index + 1}: both endpoints must identify a unique visible state change; "
                            "a visible opening state can establish the cause")
        elif link["cause"] == link["effect"] or times[0] >= times[1]:
            findings.append(f"link {index + 1}: show the cause {link['cause']} ({times[0]:g}) before "
                            f"the effect {link['effect']} ({times[1]:g}) for a separately narrated sequence")
    return findings


def separate_tied_beats(contract):
    """Disambiguate an explicitly ordered pair at the same teaching beat.

    Only move the uniquely identified effect. Keep it in the free interval before
    the next declared beat. Leave reversals and ambiguous endpoints for review.
    """
    from copy import deepcopy

    links = contract.get("causal_links")
    rows = contract.get("entity_states")
    if not isinstance(rows, dict) or not isinstance(links, list) or not links:
        return contract, []
    updated = deepcopy(contract)
    event_map = {}
    times = {1.0}
    for key, row in updated["entity_states"].items():
        if not isinstance(row, dict) or not isinstance(row.get("events", []), list):
            return contract, []
        for event in row.get("events", []):
            if not isinstance(event, dict):
                return contract, []
            at = event.get("at_frac")
            state = event.get("to_state")
            if type(at) not in (float, int) or not 0 < at <= 1 or not isinstance(state, str):
                return contract, []
            times.add(at)
            if row.get("visible", True) and row.get("opening") != state:
                event_map.setdefault((key, state), []).append(event)
    changes = []
    for link in links:
        if not isinstance(link, dict):
            continue
        pair = [link.get(role) for role in ("cause", "effect")]
        if not all(isinstance(ref, list) and len(ref) == 2 and all(isinstance(x, str) for x in ref) for ref in pair):
            continue
        source, target = [event_map.get(tuple(ref), []) for ref in pair]
        if len(source) != 1 or len(target) != 1 or source[0] is target[0]:
            continue
        at = source[0]["at_frac"]
        if target[0]["at_frac"] != at or at == 1:
            continue
        stop = min(t for t in times if t > at)
        value = round(at + min(0.06, (stop - at) / 2), 6)
        if at < value < stop:
            target[0]["at_frac"] = value
            changes.append({"effect": pair[1], "before": at, "after": value})
    return updated if changes else contract, changes


def expand_event_causes(contract):
    """Materialize dependencies attached to timed effects for downstream consumers."""
    rows = contract.get("entity_states")
    if not isinstance(rows, dict):
        return contract
    links = []
    normalized = {}
    for entity, row in rows.items():
        if not isinstance(row, dict) or not isinstance(row.get("events"), list):
            normalized[entity] = row
            continue
        events = []
        for event in row["events"]:
            if isinstance(event, dict) and "caused_by" in event:
                links.append({"cause": event["caused_by"], "effect": [entity, event.get("to_state")],
                              "claim_id": event.get("claim_id")})
                event = {k: v for k, v in event.items() if k != "caused_by"}
            events.append(event)
        normalized[entity] = row | {"events": events}
    if not links:
        return contract
    existing = contract.get("causal_links", [])
    if not isinstance(existing, list):
        return contract
    return contract | {"entity_states": normalized,
                       "causal_links": existing + [link for link in links if link not in existing]}
