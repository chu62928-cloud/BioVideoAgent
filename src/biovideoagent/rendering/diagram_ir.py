"""Coordinate-free declarations for audited programmatic diagrams."""
from collections import Counter, defaultdict
from copy import deepcopy
import re

STATES = {"normal", "expanded", "shrunk", "flush_to_parent", "detached_organic"}
SHAPES = {"rounded_rect", "ellipse", "circle", "triangle", "square", "diamond"}
EVENT_FIELDS = {
    "flux": ({"species_id", "from_host", "to_host", "count"}, {"cross_barrier", "through_channel", "waves"}),
    "compartment_transform": ({"target_id", "to_state"}, set()),
    "compartment_tint": ({"target_id", "to_shade"}, set()),
    "gate_change": ({"channel_id", "to_gate"}, set()),
    "boundary_forces": ({"target_id", "placement", "direction", "color"}, {"label"}),
    "interaction_step": ({"actor_id", "target_id", "action"}, set()),
}
DIAGRAM_CAPABILITIES = """A compiled shot has one mechanism panel and optionally one
trace. Two regions of the same divider are one panel. For an optional recap prefer
one mechanism progressing through time. If independent simultaneous panels are
essential, declare their count and use the freeform renderer. Preserve every
required spatial relation, including spanning a divider, throughout the shot.
A stationary closed passage requires neither a transfer nor an opening event.
Use the registered plugin capability manifest first: its supported geometry is compiled directly. A single straight channel with one hinged gate supports visible forward passage or blocked return. More complex channels and multiple independent gates exceed that primitive. For generic diagrams outside the registered capabilities use freeform Manim for branched paths, paired independent bodies, custom hinged or
domed sheets, and transfer along a continuous conduit. A nested stack of contours
does not implement these relationships. Set required_geometry to a list drawn from
branched_path, paired_bodies, shaped_sheet, conduit_flow, particle_trajectories when applicable.
Use particle_trajectories for independent random paths or continuous redistribution within one region.
Show individual tracks and their collective distribution. The compiler supports discrete transfers between hosts. Keep the
same recognizable topology for recurring visible structures across the sequence.
Use contact only where the frozen science requires the specified degree of contact."""

PARTICLE_TRAJECTORIES = re.compile(
    r"\b(?:particles?|dots?|molecules?|tracers?)\b[^.;]*?"
    r"\b(?:random (?:jitter|walks?|motion)|(?:move|wander|jitter) randomly|diffuse outward|Brownian motion)\b", re.I,
)

CUSTOM_GEOMETRY = {
    "branched_path": re.compile(r"\b(?:branch(?:ed|ing)|bifurcat(?:ed|ing|ion))\b", re.I),
    "paired_bodies": re.compile(r"\b(?:paired|bilateral|[\w-]+ pair)\b", re.I),
    "shaped_sheet": re.compile(r"\b(?:domed?|hinged|arched)[ -](?:shaped[ -])?(?:flexible[ -])?(?:sheet|plate|surface|boundary)\b", re.I),
    "conduit_flow": re.compile(r"\b(?:along|through) (?:a |an |the )?(?:curved |branching )?(?:tube|conduit|duct)\b", re.I),
}


def plugin_presentation(scene, *, compiled_names=None):
    name=scene.get("archetype")
    if name=="natural_motion" or scene.get("modality_route")=="GENERATIVE_VISUAL":
        renderer="generative"
    else:
        if compiled_names is None:
            from ..harness.archetypes import ArchetypeRegistry
            compiled_names = ArchetypeRegistry().compiled_plugins()
        if not isinstance(name, str) or name not in compiled_names:
            return None
        renderer="compiled"
    return dict(simultaneous_panels=1,renderer=renderer,spanning_entities=[])


def diagram_presentation(scene, guide=None, *, compiled_names=None):
    canonical = plugin_presentation(scene, compiled_names=compiled_names)
    if canonical:
        return canonical,None
    contract = scene.get("observable_contract") or {}
    if not isinstance(contract, dict):
        return {}, None
    spec = contract.get("presentation", {})
    if not isinstance(spec, dict):
        return {}, "expected a presentation object"
    count = spec.get("simultaneous_panels", 1)
    if type(count) is not int or count < 1:
        return {}, "simultaneous_panels must be a positive integer"
    text = " ".join(str(contract.get(key, "")) for key in ("initial_state", "visible_action", "end_state"))
    counts = {"two": 2, "three": 3, "four": 4, "five": 5}
    # Recover explicit independent panel counts from older frozen scene contracts.
    matches = re.findall(r"\b(two|three|four|five|[2-9]) (?:[\w-]+ ){0,3}panels?\b", text.casefold())
    observed = max([int(word) if word.isdigit() else counts[word] for word in matches], default=1)
    if "simultaneous_panels" in spec and count < observed:
        return {}, "panel count conflicts with the explicit simultaneous layout"
    count = max(count, observed)
    renderer = spec.get("renderer", "freeform" if count > 1 else "compiled")
    if renderer not in ("freeform", "compiled") or (count > 1 and renderer == "compiled"):
        return {}, "independent panels require freeform or a scientifically equivalent revised composition"
    relations = spec.get("spanning_entities", [])
    if not isinstance(relations, list) or any(not isinstance(label, str) or not label.strip() for label in relations):
        return {}, "spanning_entities must list entity labels"
    required = spec.get("required_geometry", [])
    if not isinstance(required, list) or any(not isinstance(k, str) or k not in (*CUSTOM_GEOMETRY, "particle_trajectories") for k in required):
        return {}, "required_geometry must list supported geometry requirements"
    visible = contract.get("entity_states") or {}
    visible = visible if isinstance(visible, dict) else {}
    guide = scene.get("entity_style_guide", []) if guide is None else guide
    hidden = {key for key, state in visible.items() if isinstance(state, dict) and state.get("visible") is False}
    descriptions = [row["geometry"] for row in guide if isinstance(row, dict)
                    and isinstance(row.get("geometry"), str) and row.get("entity") not in hidden]
    # Opposite members of a named pair require separate silhouettes even when
    # the planner describes the relationship only in the entity identifiers.
    names = {row["entity"].casefold() for row in guide if isinstance(row, dict)
             and isinstance(row.get("entity"), str) and row["entity"] not in hidden}
    for name in names:
        words = re.split(r"[ _-]+", name)
        if "left" in words and any(re.split(r"[ _-]+", other) ==
                ["right" if w == "left" else w for w in words] for other in names):
            required = [*required, "paired_bodies"]
            break
    description = " ".join([text, str(scene.get("design", "")), *descriptions])
    required = sorted(set(required) | {k for k, pattern in CUSTOM_GEOMETRY.items() if pattern.search(description)})
    if PARTICLE_TRAJECTORIES.search(str(contract.get("visible_action", ""))):
        required = sorted(set(required) | {"particle_trajectories"})
    presentation = {"simultaneous_panels": count, "renderer": renderer, "spanning_entities": relations}
    if required:
        presentation.update(renderer="freeform", required_geometry=required)
    return presentation, None


IR_PROMPT = """Return one coordinate-free JSON diagram for this scene, using the
frozen facts, observable states, timing, and style guide in the input. Never output
code, positions, sizes, waits, or undeclared fields. If the mechanism cannot be
expressed, return {"archetype":"unsupported"}. Keep neutral, short callouts and
express every required visual action as a timed event. Preserve registered structure
identity, shapes and colors. Separate events that animate the same object.
Use the diagram IDs named by the frozen relationship records. A contact record for
nested outlines uses a transform to flush_to_parent before the declared contact window.
Use detached_organic or another appropriately separated supported state for separation.
Match the declared opening and transition times when implementing a tracked state.
For declared spanning_entities use matching labeled channels across the barrier.
A closed steady baseline uses declared closed channels and no flux events.
Choose one archetype:
- nested_compartments: compartments [{id,label,layer_order,shape:rounded_rect|ellipse,
  color,mechanical_mode:rigid|deformable|scalable,initial_state:normal|expanded|shrunk|
  flush_to_parent|detached_organic}]. Order outside to inside, consecutive from 1.
- split_membrane: orientation vertical|horizontal, two compartments with ids side_a
  and side_b ({id,label,color}), barrier {id,label,color,style:dashed|bilayer}, optional
  channels [{id,label,color,initial_gate:open|closed}]. The first side is left or top.
- molecular_interaction: nodes [{id,label,role:catalyst|substrate|regulator|product|
  complex,shape:rounded_rect|ellipse|circle|triangle|square|diamond,color}].
A nested contour can specify interior_color when its enclosed material has a distinct declared color. Keep color for the outline. Use #RRGGBB colors. Optional particle_populations [{id,label,shape:circle|triangle|
square|diamond|hexagon,color,host_id,count:4..16,permeant:bool,bound_to_host:bool}].
Optional opening_counts maps canonical host IDs to positive integers adding up to count. Use it for populations initially visible in multiple regions. Read previous_render for the ending distribution, orientation and gate states of the last scene. Preserve identifiable regions or declare a fact-supported change of view or condition. Default binding is true for impermeant interior
populations. Keep total populations small. Events [{id,type,start_frac,end_frac,...}]
with fractions in [0,1]. Types and additional fields:
flux: species_id,from_host,to_host,count,waves (2 or 3), cross_barrier (boundary id)
or through_channel (channel id). Nested transfer can cross multiple layers. The
optional cross_barrier names one of the crossed layers. Declare every species_id
in particle_populations. Use the reserved host exterior for outside medium and
never draw the outside medium as a compartment. Transport begins with the species in from_host and leaves at least two
particles there; repeated transfers must conserve particles. For gated transport declare
the channel in channels. Finish its opening event before starting transport through it.
Label the species_id for moving particles and the channel_id for the gate itself.
compartment_transform: target_id,to_state (non-normal state; never deform rigid layers).
compartment_tint: target_id,to_shade (lighter|darker|neutral|#RRGGBB). Use when the
scene states or observable_contract require a filled region to change shade.
gate_change: channel_id,to_gate. boundary_forces: target_id,placement:inside_wall|
outside_wall,direction:outward|inward,color, optional label.
interaction_step: actor_id,target_id,action:bind|release|conform_change|block.
Optional callouts [{target_id,text,appear_frac}] for structures, populations or
force/transition events. Nested diagrams also allow the reserved exterior region as a callout target. Use at most six. Label timed outcomes only once their
visual change occurs. Use approved diagram labels and short fact-grounded names.
Prefer scene.diagram_labels for structures and one to three words for state callouts.
Use state_trace only when the scene requires a plotted trace or state indicator.
Optional state_trace: {label,color,baseline_level,reference_levels,segments}.
Each segment has start_frac,end_frac,start_level,end_level in [0,1], continuous
in level, ordered without overlap. Use only for a supported qualitative trend;
never invent numeric axis labels or a measured scale.
Minimal nested example:
{"archetype":"nested_compartments","compartments":[{"id":"layer_1","label":"Boundary","layer_order":1,"shape":"rounded_rect","color":"#81CFFF","mechanical_mode":"rigid"},{"id":"layer_2","label":"Core","layer_order":2,"shape":"ellipse","color":"#DDAAFF","mechanical_mode":"deformable"}],"particle_populations":[{"id":"species_a","label":"Tracer","shape":"circle","color":"#FFDD77","host_id":"exterior","count":10,"permeant":true}],"events":[{"id":"transfer","type":"flux","species_id":"species_a","from_host":"exterior","to_host":"layer_2","count":8,"start_frac":0.08,"end_frac":0.88}]}
Minimal split example:
{"archetype":"split_membrane","orientation":"vertical","compartments":[{"id":"side_a","label":"Side A","color":"#386B99"},{"id":"side_b","label":"Side B","color":"#575C99"}],"barrier":{"id":"barrier_1","label":"Divider","color":"#AADDFF","style":"bilayer"}}
When revising, edit previous_candidate at the rejected fields when supplied. For callout errors change only callouts. Otherwise use last_valid_ir and the repair feedback.
"""


def _fields(value, required, optional, where):
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - optional:
        raise ValueError(f"{where}: expected fields {sorted(required)} plus optional {sorted(optional)}")


def _label(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 35 or not value.isprintable():
        raise ValueError("Labels must be printable and have 1–35 characters")


def _color(value):
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError("Colors must use #RRGGBB")


def _choice(value, choices, field):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{field}: expected one of {sorted(choices)}")


def _rows(value, low, high, field):
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError(f"{field}: expected {low}–{high} rows")
    return value


def _fraction(value, field):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{field}: expected a fraction from 0 to 1")


def _without_nulls(value):
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_without_nulls(item) for item in value]
    return value


def _serialize_transforms(events):
    valid = [e for e in events if isinstance(e, dict)
             and all(type(e.get(k)) in (float, int) for k in ("start_frac", "end_frac"))
             and 0 <= e["start_frac"] < e["end_frac"] <= 1]
    ordered = sorted(valid, key=lambda e: e["start_frac"])
    if not any(a["end_frac"] > b["start_frac"] for a, b in zip(ordered, ordered[1:])):
        return
    cursor = 0.
    for i, event in enumerate(ordered):
        remaining = len(ordered) - i
        start = min(max(cursor, event["start_frac"]), 1 - remaining * .08)
        next_start = ordered[i+1]["start_frac"] if remaining > 1 else 1.
        end = min(1 - (remaining-1)*.08, max(start+.08, min(event["end_frac"], next_start)))
        event.update(start_frac=round(start, 9), end_frac=round(end, 9))
        cursor = end


NUMBER = re.compile(r"(?<![\w.])[+−-]?\d+(?:[.]\d+)?(?:\s+(?:[%°]+|[a-zA-Z]+))?")


def numeric_phrases(text):
    return {re.sub(r"\s+", " ", match).replace("−", "-").casefold()
            for match in NUMBER.findall(text)}


class ValidatedDiagram(dict):
    """Validated declaration plus non-serialized scene authorization for numbers."""

    def __init__(self, value, numbers):
        super().__init__(value)
        self.numbers = frozenset(numbers)


def _short_label(text, declared, numbers=()):
    _label(text)
    words = re.findall(r"[A-Za-z]+", text)
    phrases = numeric_phrases(text)
    if (len(text) > 32 or not 1 <= len(words) <= 4
            or not re.fullmatch(r"[A-Za-z0-9+−-][A-Za-z0-9 .%°+/'’−-]*", text)
            or (any(c.isdigit() for c in text) and text not in declared and not (phrases and phrases <= set(numbers) and not re.search(r"\d", NUMBER.sub("", text))))):
        raise ValueError(f"Expected a declared short phrase without numerical scales: {text!r}; use 1–4 words, at most 32 characters, and only authorized numeric labels")


def _validate_trace(trace, declared, numbers):
    _fields(trace, {"label", "color", "baseline_level", "segments"}, {"reference_levels", "display"}, "state_trace")
    if "display" in trace:
        _choice(trace["display"], {"indicator", "trace"}, "trace display")
    _short_label(trace["label"], declared, numbers)
    _color(trace["color"])
    _fraction(trace["baseline_level"], "baseline_level")
    level = None
    for ref in _rows(trace.setdefault("reference_levels", []), 0, 4, "reference_levels"):
        _fraction(ref, "reference level")
    end = 0
    for seg in _rows(trace["segments"], 1, 12, "segments"):
        _fields(seg, {"start_frac", "end_frac", "start_level", "end_level"}, set(), "trace segment")
        for key, val in seg.items():
            _fraction(val, key)
        if not end <= seg["start_frac"] < seg["end_frac"] or (level is not None and abs(seg["start_level"]-level) > .001):
            raise ValueError("Trace segments must be ordered and continuous in level")
        end, level = seg["end_frac"], seg["end_level"]


def _normalize_trace(trace):
    if not isinstance(trace, dict):
        return
    references = trace.get("reference_levels")
    if isinstance(references, list):
        for i, ref in enumerate(references):
            if isinstance(ref, dict):
                level = ref.get("level", ref.get("value"))
                if type(level) in (int, float):
                    references[i] = max(0., min(1., level))
    segments = trace.get("segments")
    if isinstance(segments, list):
        for before, after in zip(segments, segments[1:]):
            if isinstance(before, dict) and isinstance(after, dict):
                end, start = before.get("end_level"), after.get("start_level")
                if all(type(x) in (int, float) and 0 <= x <= 1 for x in (end, start)) and abs(end-start) <= .001:
                    after["start_level"] = end


def _apply_style(ir, style_guide):
    identities = {identity(row["entity"]): (i, row) for i, row in enumerate(style_guide)
                  if isinstance(row, dict) and isinstance(row.get("entity"), str)}
    def entry(row):
        if not isinstance(row, dict):
            return len(identities), {}
        for field in ("label", "id"):
            value = row.get(field)
            if isinstance(value, str) and identity(value) in identities:
                return identities[identity(value)]
        return len(style_guide), {}

    for rows in (ir.get("compartments"), ir.get("channels"), ir.get("particle_populations"), [ir.get("barrier")]):
        if isinstance(rows, list):
            for row in rows:
                color = entry(row)[1].get("color")
                if isinstance(color, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
                    row["color"] = color
    channels = ir.get("channels")
    if isinstance(channels, list) and all(isinstance(row, dict) for row in channels):
        channels.sort(key=lambda row: (entry(row)[0], str(row.get("id", ""))))


def _reserve_source_particles(events, populations):
    if not isinstance(populations, list):
        return
    total = sum(row["count"] for row in populations if isinstance(row, dict) and type(row.get("count")) is int)
    for row in populations:
        if not isinstance(row, dict) or type(row.get("count")) is not int or not 4 <= row["count"] <= 16:
            continue
        if "opening_counts" in row:
            continue
        stock = Counter()
        host = row.get("host_id")
        if not isinstance(host, str):
            continue
        needed = 0
        for event in events:
            if event.get("type") != "flux" or event.get("species_id") != row.get("id"):
                continue
            source, destination, count = (event.get(k) for k in ("from_host", "to_host", "count"))
            if not isinstance(source, str) or not isinstance(destination, str) or type(count) is not int or count < 1:
                continue
            stock[source] -= count
            stock[destination] += count
            if source == host:
                needed = max(needed, 2-stock[host])
        increase = max(0, needed-row["count"])
        if needed <= 16 and total+increase <= 64:
            row["count"] += increase
            total += increase


def exterior_callout_available(ir):
    return ir.get("archetype") == "nested_compartments"


def _normalize_references(ir):
    definitions = [row for group in ("compartments", "nodes", "channels", "particle_populations", "events")
                   for row in (ir.get(group) if isinstance(ir.get(group), list) else [])
                   if isinstance(row, dict)]
    if isinstance(ir.get("barrier"), dict):
        definitions.append(ir["barrier"])
    ids = [row["id"] for row in definitions if isinstance(row.get("id"), str)]
    owners = defaultdict(set)
    for row in definitions:
        key = row.get("id")
        if isinstance(key, str):
            for phrase in (key, row.get("label")):
                if isinstance(phrase, str):
                    owners[identity(phrase.replace("_", " "))].add(key)
    aliases = {}
    for key in ids:
        normalized = re.sub(r" +", "_", key.strip())
        if (key != normalized and ids.count(key) == 1 and normalized != "exterior"
                and normalized not in ids and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,29}", normalized)
                and owners[identity(key)] == {key}):
            aliases[key] = normalized
    for row in definitions:
        if isinstance(row.get("id"), str) and row["id"] in aliases:
            row["id"] = aliases[row["id"]]
    reserved = set(ids) | set(aliases.values()) | {"exterior"}
    def resolve(value):
        if value in aliases:
            return aliases[value]
        if value in reserved:
            return value
        matches = owners[identity(value.replace("_", " "))]
        if len(matches) > 1:
            raise ValueError(f"ambiguous object reference {value!r}")
        match = next(iter(matches), value)
        return aliases.get(match, match)

    for group, fields in (
            ("particle_populations", ("host_id",)),
            ("events", ("actor_id", "target_id", "species_id", "channel_id", "through_channel",
                        "from_host", "to_host", "cross_barrier")),
            ("callouts", ("target_id",))):
        rows = ir.get(group)
        for index, row in enumerate(rows if isinstance(rows, list) else []):
            if not isinstance(row, dict):
                continue
            for field in fields:
                value = row.get(field)
                if not isinstance(value, str):
                    continue
                try:
                    row[field] = resolve(value)
                except ValueError as error:
                    raise ValueError(f"{group}[{index}].{field}: {error}") from error
            if group == "particle_populations":
                _map_opening_hosts(row, resolve)


def _map_opening_hosts(row, resolve):
    counts = row.get("opening_counts")
    if isinstance(counts, dict):
        resolved = {resolve(host): count for host, count in counts.items()}
        if len(resolved) != len(counts):
            raise ValueError("opening_counts contains duplicate aliases for one host")
        row["opening_counts"] = resolved



def normalize_diagram_ir(value, style_guide=()):
    ir = _without_nulls(value)
    if not isinstance(ir, dict):
        return ir
    archetype = ir.get("archetype")
    if archetype not in ("nested_compartments", "split_membrane", "molecular_interaction"):
        return ir
    events = ir.get("events")
    if isinstance(events, list) and "state_trace" not in ir:
        traces = [row for row in events if isinstance(row, dict) and row.get("type") == "state_trace"]
        if len(traces) == 1:
            trace = traces[0]
            ir["state_trace"] = {k: v for k, v in trace.items() if k not in {"id", "type"}}
            ir["events"] = [row for row in events if row is not trace]
    split = archetype == "split_membrane"
    nested = archetype == "nested_compartments"
    if split:
        alternate = ir.pop("two_compartments", None)
        if "compartments" not in ir and isinstance(alternate, dict):
            ir["compartments"] = [row | {"id": key} if isinstance(row, dict) else row
                                   for key, row in alternate.items()]
    else:
        for field in ("orientation", "channels", "barrier", "two_compartments"):
            ir.pop(field, None)
    ir.setdefault("particle_populations", [])
    _normalize_references(ir)
    layers = ir.get("compartments")
    events = ir.get("events", [])
    if split and isinstance(layers, list) and len(layers) == 2 and all(
            isinstance(r, dict) and isinstance(r.get("id"), str) and
            re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,29}", r["id"]) and r["id"] != "exterior" for r in layers):
        names = [r["id"] for r in layers]
        if len(set(names)) == 2 and set(names) != {"side_a", "side_b"}:
            aliases = dict(zip(names, ("side_a", "side_b")))
            for row in layers:
                row["id"] = aliases[row["id"]]
            for group, fields in (("particle_populations", ("host_id",)), ("events", ("from_host", "to_host",
                                  "target_id")), ("callouts", ("target_id",))):
                for row in ir.get(group, []) if isinstance(ir.get(group), list) else []:
                    if group == "particle_populations" and isinstance(row, dict):
                        _map_opening_hosts(row, lambda host: aliases.get(host, host))
                    for field in fields:
                        if isinstance(row, dict) and isinstance(row.get(field), str) and row[field] in aliases:
                            row[field] = aliases[row[field]]
    if nested and isinstance(layers, list) and all(isinstance(row, dict) and
            type(row.get("layer_order")) is int for row in layers):
        layers.sort(key=lambda row: row["layer_order"])
        if len(layers) > 4:
            outer = layers[0]
            target = outer.get("id")
            background = {"exterior", "exterior medium", "external medium", "outside",
                          "outside medium", "environment", "external environment", "background"}
            full_frame = any(isinstance(item.get("entity"), str)
                             and identity(item["entity"]) == identity(str(outer.get("label", "")))
                             and re.search(r"full[- ]frame background", str(item.get("geometry", "")), re.I)
                             for item in style_guide)
            referenced = any(isinstance(event, dict) and event.get("target_id") == target
                             for event in events) if isinstance(events, list) else True
            if (identity(str(target)) in background or full_frame) and not referenced:
                layers.pop(0)
                for pop in ir["particle_populations"] if isinstance(ir["particle_populations"], list) else []:
                    if isinstance(pop, dict) and pop.get("host_id") == target:
                        pop["host_id"] = "exterior"
                for event in events:
                    if not isinstance(event, dict):
                        continue
                    for field in ("from_host", "to_host"):
                        if event.get(field) == target:
                            event[field] = "exterior"
                    if event.get("cross_barrier") == target:
                        event.pop("cross_barrier")
                if isinstance(ir.get("callouts"), list):
                    ir["callouts"] = [callout for callout in ir["callouts"]
                                      if not isinstance(callout, dict) or callout.get("target_id") != target]
        for order, row in enumerate(layers, 1):
            row["layer_order"] = order
    populations = ir["particle_populations"]
    if split and isinstance(events, list) and isinstance(ir.get("barrier"), dict) and ir["barrier"].get("id"):
        removed = {e.get("id") for e in events if isinstance(e, dict) and isinstance(e.get("id"), str)
                   and e.get("type") == "compartment_tint" and e.get("target_id") == ir["barrier"]["id"]}
        if removed:
            events = ir["events"] = [e for e in events if not isinstance(e, dict) or e.get("id") not in removed]
            if isinstance(ir.get("callouts"), list):
                ir["callouts"] = [c for c in ir["callouts"] if not isinstance(c, dict) or c.get("target_id") not in removed]
    if isinstance(events, list):
        for index, event in enumerate(events):
            if not isinstance(event, dict):
                continue
            if "start_frac" not in event or "end_frac" not in event:
                event.update(start_frac=index/len(events), end_frac=(index+1)/len(events))
            start, end = event["start_frac"], event["end_frac"]
            if type(start) in (int, float) and type(end) in (int, float) and 0 <= end <= start <= 1:
                event.update(start_frac=min(start, .88), end_frac=min(1., max(.12, start+.12)))
            if event.get("type") == "flux" and isinstance(populations, list):
                for pop in populations:
                    if (isinstance(pop, dict) and pop.get("id") == event.get("species_id")
                        and type(event.get("count")) is int and event["count"] > 0
                        and event.get("from_host") != event.get("to_host")):
                        pop.update(permeant=True, bound_to_host=False)
    if isinstance(events, list):
        tracks = defaultdict(list)
        for event in events:
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            key = event.get("species_id" if kind == "flux" else "target_id")
            if kind in ("flux", "compartment_transform", "compartment_tint") and isinstance(key, str):
                tracks[(kind == "flux", key)].append(event)
        for track in tracks.values():
            _serialize_transforms(track)
        ordered = sorted((e for e in events if isinstance(e, dict)
                          and type(e.get("start_frac")) in (int, float)), key=lambda e: e["start_frac"])
        _reserve_source_particles(ordered, populations)
    _normalize_trace(ir.get("state_trace"))
    _apply_style(ir, style_guide)
    return ir


def validate_diagram_ir(value, *, style_guide=(), numbers=()):
    """Return a normalized copy suitable for persistence and compilation."""
    numbers = frozenset(numbers) | getattr(value, "numbers", frozenset())
    ir = normalize_diagram_ir(value, style_guide)
    if ir == {"archetype": "unsupported"}:
        return ir
    if not isinstance(ir, dict):
        raise ValueError("Expected a diagram object")
    archetype = ir.get("archetype")
    _choice(archetype, {"nested_compartments", "split_membrane", "molecular_interaction"}, "archetype")
    nested = archetype == "nested_compartments"
    split = archetype == "split_membrane"
    structural = {"compartments"} if nested else {"compartments", "orientation", "barrier"} if split else {"nodes"}
    _fields(ir, {"archetype"} | structural,
            {"particle_populations", "events", "callouts", "state_trace"} | ({"channels"} if split else set()), "diagram")
    ids = {}

    def register(row):
        name = row["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,29}", name) or name in ids or name == "exterior":
            raise ValueError(f"Invalid or duplicate id: {name!r}")
        ids[name] = row
        if "label" in row:
            _label(row["label"])
        if "color" in row:
            _color(row["color"])

    common = {"id", "label", "color"}
    compartments, nodes, channels = {}, {}, {}
    if nested or split:
        rows = _rows(ir["compartments"], 1 if nested else 2, 6 if nested else 2, "compartments")
        for row in rows:
            _fields(row, common | ({"layer_order", "shape", "mechanical_mode"} if nested else set()),
                    {"initial_state", "interior_color", "parent_width_ratios"} if nested else set(), "compartment")
            register(row)
            compartments[row["id"]] = row
            if nested:
                if "parent_width_ratios" in row:
                    ratios = row["parent_width_ratios"]
                    if (row.get("layer_order") == 1 or row.get("shape") != "ellipse"
                            or not isinstance(ratios, dict) or not ratios
                            or set(ratios) - {"normal", "expanded", "shrunk"}
                            or any(type(v) not in (int, float) or not 0 < v < 1 for v in ratios.values())):
                        raise ValueError("Expected inner ellipse width fractions by state")
                if "interior_color" in row:
                    _color(row["interior_color"])
                _choice(row["shape"], {"rounded_rect", "ellipse"}, "shape")
                _choice(row["mechanical_mode"], {"rigid", "deformable", "scalable"}, "mechanical_mode")
                _choice(row.setdefault("initial_state", "normal"), STATES, "initial_state")
                if type(row["layer_order"]) is not int:
                    raise ValueError("layer_order must be an integer")
        if nested:
            rows.sort(key=lambda row: row["layer_order"])
            if [row["layer_order"] for row in rows] != list(range(1, len(rows)+1)):
                raise ValueError("layer_order must be consecutive from 1")
            if rows[0]["initial_state"] in {"detached_organic", "flush_to_parent"}:
                raise ValueError("The outermost layer has no parent")
    if split:
        if set(compartments) != {"side_a", "side_b"}:
            raise ValueError("Split compartments require side_a and side_b")
        _choice(ir["orientation"], {"vertical", "horizontal"}, "orientation")
        barrier = ir["barrier"]
        _fields(barrier, common | {"style"}, set(), "barrier")
        register(barrier)
        _choice(barrier["style"], {"dashed", "bilayer"}, "barrier style")
        for row in _rows(ir.setdefault("channels", []), 0, 3, "channels"):
            _fields(row, common | {"initial_gate"}, set(), "channel")
            register(row)
            _choice(row["initial_gate"], {"open", "closed"}, "initial_gate")
            channels[row["id"]] = row
    if not nested and not split:
        for row in _rows(ir["nodes"], 2, 6, "nodes"):
            _fields(row, common | {"role", "shape"}, set(), "node")
            register(row)
            _choice(row["shape"], SHAPES, "node shape")
            _choice(row["role"], {"catalyst", "substrate", "regulator", "product", "complex"}, "role")
            nodes[row["id"]] = row

    species = {}
    stock = Counter()
    hosts = set(compartments) | {"exterior"}
    for row in _rows(ir.setdefault("particle_populations", []), 0, 6, "particle_populations"):
        _fields(row, common | {"host_id", "shape", "count", "permeant"}, {"bound_to_host", "opening_counts"}, "population")
        register(row)
        _choice(row["host_id"], hosts, "host_id")
        _choice(row["shape"], {"circle", "triangle", "square", "diamond", "hexagon"}, "particle shape")
        if type(row["count"]) is not int or not 4 <= row["count"] <= 16 or type(row["permeant"]) is not bool:
            raise ValueError("Population count must be 4–16 and permeant must be boolean")
        row.setdefault("bound_to_host", not row["permeant"] and row["host_id"] != "exterior")
        if type(row["bound_to_host"]) is not bool:
            raise ValueError("bound_to_host must be boolean")
        species[row["id"]] = row
        counts = row.get("opening_counts", {row["host_id"]: row["count"]})
        if (not isinstance(counts, dict) or not counts or set(counts) - hosts or
                any(type(n) is not int or n <= 0 for n in counts.values()) or
                sum(counts.values()) != row["count"]):
            raise ValueError("opening_counts must allocate the population total to known hosts")
        for host, n in counts.items():
            stock[row["id"], host] = n
    if sum(stock.values()) > 64:
        raise ValueError("Use no more than 64 total particles")

    events = _rows(ir.setdefault("events", []), 0, 12, "events")
    event_ids = {}
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Expected an event object")
        kind = event.get("type")
        _choice(kind, EVENT_FIELDS, "event type")
        required, optional = EVENT_FIELDS[kind]
        _fields(event, {"id", "type", "start_frac", "end_frac"} | required, optional, kind)
        register(event)
        event_ids[event["id"]] = event
        for field in ("start_frac", "end_frac"):
            _fraction(event[field], field)
        if event["start_frac"] >= event["end_frac"]:
            raise ValueError("Event windows must have positive duration")
    events.sort(key=lambda row: (row["start_frac"], row["end_frac"], row["id"]))
    busy, gates = {}, {name: (item["initial_gate"], 0) for name, item in channels.items()}
    for event in events:
        kind = event["type"]
        start, end = event["start_frac"], event["end_frac"]
        if kind == "flux":
            _choice(event["species_id"], species, "species_id")
            row = species[event["species_id"]]
            source, dest = event["from_host"], event["to_host"]
            _choice(source, hosts, "from_host")
            _choice(dest, hosts, "to_host")
            if not compartments or not row["permeant"] or row["bound_to_host"] or source == dest:
                raise ValueError("Flux requires a permeant unbound population and distinct compartment hosts")
            if "cross_barrier" in event and "through_channel" in event:
                raise ValueError("Flux may specify at most one crossing reference")
            if "through_channel" in event:
                channel = event["through_channel"]
                _choice(channel, channels, "through_channel")
                if gates[channel][0] != "open" or gates[channel][1] > start:
                    raise ValueError("Flux channel must already be open")
                busy[channel] = max(end, busy.get(channel, 0))
            if split:
                if {source, dest} != {"side_a", "side_b"} or (
                    event.get("cross_barrier", ir["barrier"]["id"]) != ir["barrier"]["id"]):
                    raise ValueError("Split flux must cross the declared divider between the two sides")
            else:
                order = {"exterior": 0} | {name: layer["layer_order"] for name, layer in compartments.items()}
                low, high = sorted((order[source], order[dest]))
                crossed = [name for name, layer in order.items() if low < layer <= high]
                event.setdefault("cross_barrier", crossed[0])
                _choice(event["cross_barrier"], set(crossed), "cross_barrier within the transport path")
            count = event["count"]
            key = (row["id"], source)
            if type(count) is not int or not 1 <= count <= stock[key]-2:
                raise ValueError("Flux must leave at least two stationary source particles")
            stock[key] -= count
            stock[row["id"], dest] += count
            if type(event.setdefault("waves", 2)) is not int or event["waves"] not in (2, 3):
                raise ValueError("waves must be two or three")
            resources = [row["id"]]
        elif kind == "compartment_transform":
            target = event["target_id"]
            _choice(target, compartments if nested else set(), "transform target")
            if compartments[target]["mechanical_mode"] == "rigid":
                raise ValueError("Cannot transform a rigid compartment")
            _choice(event["to_state"], STATES - {"normal"}, "to_state")
            if compartments[target]["layer_order"] == 1 and event["to_state"] in {"flush_to_parent", "detached_organic"}:
                raise ValueError("The outermost layer has no parent")
            resources = [target]
        elif kind == "compartment_tint":
            _choice(event["target_id"], compartments, "tint target")
            shade = event["to_shade"]
            if not isinstance(shade, str) or shade not in {"lighter", "darker", "neutral"}:
                _color(shade)
            resources = [("tint", event["target_id"])]
        elif kind == "gate_change":
            _choice(event["channel_id"], channels, "channel_id")
            _choice(event["to_gate"], {"open", "closed"}, "to_gate")
            resources = [event["channel_id"]]
            gates[event["channel_id"]] = event["to_gate"], end
        elif kind == "boundary_forces":
            targets = set(compartments) | ({ir["barrier"]["id"]} if split else set())
            _choice(event["target_id"], targets, "force target")
            _choice(event["placement"], {"inside_wall", "outside_wall"}, "placement")
            _choice(event["direction"], {"outward", "inward"}, "direction")
            resources = []
        else:
            _choice(event["actor_id"], nodes, "actor_id")
            _choice(event["target_id"], nodes, "target_id")
            if event["actor_id"] == event["target_id"]:
                raise ValueError("Interaction needs distinct nodes")
            _choice(event["action"], {"bind", "release", "conform_change", "block"}, "action")
            resources = [event["actor_id"], event["target_id"]]
        for key in resources:
            if busy.get(key, 0) > start:
                raise ValueError(f"Overlapping events for {key}")
            busy[key] = end

    declared = {row.get("label") for row in ids.values()}
    for event in events:
        if event.get("label"):
            _short_label(event["label"], (), numbers)
    if "state_trace" in ir:
        _validate_trace(ir["state_trace"], declared, numbers)
    callout_targets = set(ids)
    if exterior_callout_available(ir):
        callout_targets.add("exterior")
    for index, callout in enumerate(_rows(ir.setdefault("callouts", []), 0, 6, "callouts")):
        _fields(callout, {"target_id", "text"}, {"appear_frac"}, "callout")
        target = callout["target_id"]
        _choice(target, callout_targets, f"callout target at callouts[{index}].target_id")
        _short_label(callout["text"], declared, numbers)
        appear = callout.setdefault("appear_frac", 0)
        _fraction(appear, "appear_frac")
        event = event_ids.get(target)
        if event:
            if event["type"] not in {"boundary_forces", "compartment_transform", "compartment_tint", "gate_change", "interaction_step"}:
                raise ValueError("Label a moving population by its identity, not its transport event")
            minimum = event["start_frac"] if event["type"] == "boundary_forces" else event["end_frac"]
            if appear < minimum:
                raise ValueError("Callout appear_frac precedes its visible event")
        if not event:
            structural = target in compartments or target in channels or target == ir.get("barrier", {}).get("id")
            same_name = structural and identity(ids[target]["label"]) == identity(callout["text"])
            callout["appear_frac"] = 0. if same_name and appear <= .12 else min(appear, .82)
        else:
            callout["appear_frac"] = max(minimum, min(appear, .82))
    return ValidatedDiagram(ir, numbers)


class SharedDiagramRegistry:
    """Bind shared style identities to one diagram geometry and palette."""

    def __init__(self, entries=None):
        self.entries = deepcopy(entries) if entries is not None else {}

    def lock(self, ir, style_guide):
        guides = {identity(row["entity"]): row for row in style_guide if row.get("entity")}
        catalog = self.entries.setdefault("entities_v2", {})
        for field in ("compartments", "barrier", "channels", "nodes", "particle_populations"):
            if not guides and field != "particle_populations":
                continue
            rows = [ir[field]] if field == "barrier" and field in ir else ir.get(field, [])
            counts = Counter(identity(row["label"]) for row in rows)
            registered = catalog.setdefault(field, {})
            ranks = {}
            for index, row in enumerate(rows):
                label, entity_id = identity(row["label"]), identity(row["id"])
                canonical = next((key for key in (entity_id, label) if key in guides
                                  and (key == entity_id or counts[label] == 1)), None)
                if canonical is None and field == "compartments" and ir["archetype"] == "split_membrane":
                    canonical = entity_id
                key = canonical or (label if counts[label] == 1 and label in registered else entity_id)
                entry = registered.get(key)
                if entry is None:
                    entry = {name: row[name] for name in ("shape", "color", "layer_order", "style",
                                                           "mechanical_mode") if name in row}
                    entry.update(rank=index, archetype=ir["archetype"])
                    registered[key] = entry
                for name in ("shape", "color", "style"):
                    if name in entry and name in row:
                        row[name] = entry[name]
                if canonical in guides:
                    if field == "particle_populations":
                        shapes = re.findall(r"\b(circle|triangle|square|diamond|hexagon)s?\b",
                                            guides[canonical].get("geometry", "").lower())
                        if len(set(shapes)) == 1:
                            row["shape"] = entry["shape"] = shapes[0]
                    else:
                        row["label"] = guides[canonical]["entity"]
                    color = guides[canonical].get("color")
                    if isinstance(color, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
                        row["color"] = color
                if "mechanical_mode" in entry and "mechanical_mode" in row and entry["mechanical_mode"] != row["mechanical_mode"]:
                    raise ValueError(f"Shared entity {row['id']}: mechanical_mode expected "
                                     f"{entry['mechanical_mode']!r}, got {row['mechanical_mode']!r}")
                ranks[row["id"]] = entry.get("layer_order", entry["rank"])
            if field in {"compartments", "channels"}:
                rows.sort(key=lambda row: ranks[row["id"]])
            if field == "compartments" and ir["archetype"] == "nested_compartments":
                for order, row in enumerate(rows, 1):
                    row["layer_order"] = order


def identity(label):
    return re.sub(r"[^\w]+", " ", label.casefold()).strip()
