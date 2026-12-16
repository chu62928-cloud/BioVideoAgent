"""Project a verified diagram timeline into the next compatible diagram opening."""
from collections import Counter
from copy import deepcopy


def closing_state(ir):
    if ir.get("archetype") not in {"nested_compartments", "split_membrane"}:
        return {}
    populations = {row["id"]: Counter(row.get("opening_counts", {row["host_id"]: row["count"]}))
                   for row in ir["particle_populations"]}
    gates = {row["id"]: row["initial_gate"] for row in ir.get("channels", [])}
    poses = {row["id"]: row["initial_state"] for row in ir["compartments"] if "initial_state" in row}
    for event in sorted(ir["events"], key=lambda e: e["end_frac"]):
        if event["type"] == "flux":
            counts = populations[event["species_id"]]
            counts[event["from_host"]] -= event["count"]
            counts[event["to_host"]] += event["count"]
        elif event["type"] == "gate_change":
            gates[event["channel_id"]] = event["to_gate"]
        elif event["type"] == "compartment_transform":
            poses[event["target_id"]] = event["to_state"]
    return {"archetype": ir["archetype"], "barrier": ir.get("barrier", {}).get("id"),
            "orientation": ir.get("orientation"), "poses": poses, "gates": gates,
            "population_specs": {row["id"]: deepcopy(row) for row in ir["particle_populations"]},
            "regions": {row["id"]: row["label"] for row in ir["compartments"]},
            "populations": {k: dict(v) for k, v in populations.items()}}


def inherit_opening(ir, previous, contract):
    if not previous or previous["archetype"] != ir.get("archetype"):
        return ir
    transition = contract.get("transition") or {}
    if transition.get("kind") in {"replay", "time_jump"} or contract.get("time_jump"):
        return ir
    split = ir["archetype"] == "split_membrane"
    if split and previous["barrier"] != ir["barrier"]["id"]:
        return ir
    if not split and list(previous["regions"]) != [row["id"] for row in ir["compartments"]]:
        return ir
    result = deepcopy(ir)
    if split:
        # side_a/side_b are camera-relative; match semantic regions before carrying stock.
        regions = {r["id"]: r["label"].casefold().strip() for r in ir["compartments"]}
        if regions != {k: v.casefold().strip() for k, v in previous["regions"].items()}:
            return ir
        if transition.get("kind") != "view_change":
            result["orientation"] = previous["orientation"]
    for row in result.get("channels", []):
        if row["id"] in previous["gates"]:
            row["initial_gate"] = previous["gates"][row["id"]]
    for row in result["compartments"]:
        if row["id"] in previous["poses"]:
            row["initial_state"] = previous["poses"][row["id"]]
    states = contract.get("entity_states", {})
    included = {row["id"] for row in result["particle_populations"]}
    for key, spec in previous.get("population_specs", {}).items():
        if key not in included and (states.get(key, {}).get("visible") is True or
                split and transition.get("kind") != "view_change" and states.get(key, {}).get("visible") is not False):
            result["particle_populations"].append(deepcopy(spec))
    changes = transition.get("changed_population_ids", []) if transition.get("kind") == "condition_change" else []
    for row in result["particle_populations"]:
        counts = previous["populations"].get(row["id"])
        if counts and row["id"] not in changes:
            row["opening_counts"] = {host: n for host, n in counts.items() if n}
            row["count"] = sum(counts.values())
    return result


def observed_positions(sample, expected, ellipses=()):
    """Bind painted marker centers to unique enclosing regions of a split diagram."""
    objects = sample.get("objects", {}).values()
    regions = {obj["id"]: obj["box"] for obj in objects if obj["kind"] == "outline"}
    positions = {}
    for obj in objects:
        if obj["kind"] != "particle" or not obj.get("paint_visible"):
            continue
        x, y, right, top = obj["box"]
        hosts = [key for key, (l, b, r, t) in regions.items() if l <= x <= right <= r and b <= y <= top <= t]
        for key in set(hosts).intersection(ellipses):
            l,b,r,t = regions[key]
            if ((x+right-l-r)/(r-l))**2 + ((y+top-b-t)/(t-b))**2 > 1:
                hosts.remove(key)
        if not hosts:
            host = "exterior"
        else:
            host = min(hosts, key=lambda k: (regions[k][2]-regions[k][0])*(regions[k][3]-regions[k][1]))
        positions.setdefault(obj["id"], {}).setdefault(host, []).append([(x+right)/2, (y+top)/2])
    return {key: stock for key, stock in positions.items()
            if {host: len(points) for host, points in stock.items()} ==
            {host: n for host, n in expected.get(key, {}).items() if n}}
