"""Validated, claim-bound plans for independently rendered short scenes."""
from copy import deepcopy
from colorsys import hls_to_rgb, rgb_to_hls
from math import isfinite
import re

from ..review.causal_order import expand_event_causes, separate_tied_beats
from ..workflows.plan_patch import CONTRACT, FIELDS, apply_plan_patch, causal_state_scope, repair_scope, structure_scope
from ..retrieval.scene_evidence import attach_evidence_questions
from ..workflows.video_continuity import transition_problem
from ..rendering.diagram_ir import DIAGRAM_CAPABILITIES, diagram_presentation, plugin_presentation
from ..canvas_geometry import luminance
from ..rendering.overlay_composer import condition_label_fits
from ..state import digest
from ..planning.structured_decision import choose_enum
from ..review.relative_width import contract_error as width_error
from ..review.visible_relations import CAPABILITIES as VISIBLE_CAPABILITIES, contract_error as visible_relation_error
from ..review.scene_relations import RELATION_PROMPT, SPECIMEN_GUIDANCE, apply_relation_repair, relation_targets, validate_scene_relations
from ..models.gateway import CAPS

class Planner:
    """Build or resume a storyboard bound to the current facts and visual evidence."""

    def __init__(self, ask, event):
        self.ask = ask
        self.event = event

    def run(self, root, task, facts, intent, blueprint):
        from ..retrieval.event_references import attach_events, verified_events
        from ..workflows.artifacts import load, save

        evidence = verified_events(root, facts)
        storyboard_path = root / "storyboard.json"
        storyboard = load(storyboard_path)
        if storyboard is None or storyboard.get("visual_intent") != intent:
            storyboard = plan(task, facts, self.ask, self.event, visual_intent=intent,
                              morphology_reference=blueprint,
                              **({"event_references": evidence} if evidence else {}))
            if task.get("require_mixed") and not any(
                    scene["modality_route"] == GENERATIVE for scene in storyboard["scenes"]):
                raise ValueError("This evaluation requires a mixed storyboard")
            if evidence:
                storyboard["scenes"] = [attach_events(s, evidence) for s in storyboard["scenes"]]
                storyboard["verified_events_sha256"] = digest(evidence)
            from ..review.evidence_review import require_checklists
            require_checklists(storyboard, facts)
            save(storyboard_path, storyboard)
            self.event("scene_plan", "PLANNED", storyboard)
        if storyboard.get("verified_events_sha256") != (digest(evidence) if evidence else None):
            raise ValueError("Storyboard event evidence changed")
        if storyboard["fact_sheet_sha256"] != digest(facts):
            raise ValueError("Storyboard does not match the frozen facts")
        return storyboard


GENERATIVE = "GENERATIVE_VISUAL"
DIAGRAM = "PROGRAMMATIC_DIAGRAM"
ROUTES = {GENERATIVE, DIAGRAM}
SCENE_COUNTS = range(1, 6)
MIN_SCENE_DURATION = {DIAGRAM: 3, GENERATIVE: 4}

DIAGRAM_CLARITY = """Causal bridge: visibly distinguish the relevant cause or condition
before the functional flow and state response; use continuous, directional evidence for
the flow. Use one exact color for each entity class across conditions. Avoid ambiguous
anatomy by matching structures and boundaries to the approved facts and style guide.
Use clear, simple non-overlapping vector entity labels or a legend, with no invented
values, ratios, rates or ticks. Make the main entities visible at frame zero (at most
0.15 s for a transition). Synchronize conditions, stage changes and captions. When an
old state ends its condition label must be removed/replaced at the same boundary;
never show stale state labels. The system can draw declared condition labels from
states on the timeline. Use in-diagram Text for stable entity labels/legends only."""


ROUTING_TAXONOMY = """Route by what the viewer must actually see.
PROGRAMMATIC_DIAGRAM is for all microscopic mechanisms, including 2D cellular and
subcellular cross-sections, smooth flexible boundary deformation, gradients,
directional particle flow, force vectors, rigid boundary limits and comparisons.
Use Manim first for a schematic or precise sequence. GENERATIVE_VISUAL fits natural macro organism, organ or tissue posture
and realistic continuous deformation that cannot be depicted faithfully by compiled or freeform Manim.
State the visible property that requires generation in route_reason. Use one dominant movement.
Use freeform Manim for anatomical cutaways with exact connected paths, named labels, directed arrows or
measured relationships. Declare macro_organism for organ-level explanatory diagrams. Specify view_mode=schematic for explanatory drawings and natural for natural appearance or motion."""

PRESERVE_GENERATIVE = """Preserve GENERATIVE_VISUAL when simplifying natural macro
action. Use one dominant physical change in a dedicated shot. Never downgrade
the macro action to PROGRAMMATIC_DIAGRAM."""

SCALE_SEPARATION = """Keep microscopic mechanism and natural whole-organism or organ
posture change in different shots. Use a dedicated GENERATIVE_VISUAL shot with one dominant action
for natural views of whole organisms or whole organs. PROGRAMMATIC_DIAGRAM may depict complete microscopic cross-sections
and internal organ schematics when the required visible relationships are represented accurately.
Use micro_cellular for microscopic sections and macro_organism for organ-level or whole-organism subjects in either view."""

SLOT_ALLOCATION = """Allocate one or two generated macro shots when required and zero
for purely microscopic tasks. If needed, merge neighboring microscopic scenes
showing compatible steps in the same programmatic view. Bind all relevant claim IDs.
A motion 'reserved for a separate shot' must appear in an actual shot. Keep opposed
macro motions separate if the schedule permits. Preserve all required teaching goals."""


REGISTERED_SCOPE = """Use capability_manifest as the geometry contract for registered plugins.
A straight single gate supports compiled forward passage and blocked return. Simplify a proposed
series of gates to one per shot; legacy conduit_flow never demands freeform for this primitive.
In a selective_membrane spatial_gradient shot, label both fixed compartments, the barrier and
species. Show net solvent migration and retained solute. Do not promise additional nested layers,
volume-changing organelles or separating boundaries. Explain downstream consequences in captions and the
paired observation. Only legacy unregistered anatomy views require the nested-layer checklist."""
CAUSAL_SEQUENCE = """For observation_then_mechanism, start with the macro observation, then
use a visible view_change cue to explain it in microscopic diagrams. For traditional causal sequences keep the full chain of connected microscopic mechanism shots
contiguous and before the dependent macro outcome. Never insert the macro result
between microscopic causes it depends on. An optional comparison recap may follow
the macro outcome or appear before it.
For any shot that combines a driver and a structural response, use explicit causal
phase windows in states and observable_contract.visible_action. Phase 1 starts the
driver, such as sustained directional boundary flux. Phase 2 visibly shows the
resulting contour change. Simultaneous progression is valid if the driver begins
with the response and is visible before the response finishes. Establish the driver
early enough for continuous motion within the first 0.4–0.8 seconds. Fit the ordered
windows exactly to the scene duration and align captions to what is visible.
"""
MICROSCOPIC_STRUCTURE = """For legacy non-plugin scenes only: when the frozen facts or requested objective attributes
volume, pressure or contraction to a core internal compartment, declare that
compartment in entity_style_guide with distinct high-contrast color and its true
outside-to-inside layer_order. Where present, include the rigid outer boundary,
flexible inner boundary, interior matrix and core internal compartment. Reference
illustrations of a different or simpler subject never override the frozen facts.
For successive diagram shots showing the same microscopic individual, the scoped
style guide inherits the full ordered layer set. Name every structural layer in
the global entity_style_guide. Repeat exactly the same baseline rigid
outline dimensions and frame center in each design. Lock the outer geometry
primitive and baseline aspect ratio explicitly in entity_style_guide.geometry
along with the exact baseline width and height. Carry the previous end-state
attachment and containment into the next initial_state of the same sequence.
A previously appressed boundary starts flush. A new gap must result from
the declared on-screen transition. For PROGRAMMATIC_DIAGRAM keep
continuity_from_scene_id null. That field is only for chaining generated footage;
judge diagram continuity from the shared geometry and the previous end_state and
next initial_state. Accept a matching inherited opening pose without requiring
the new shot to replay the transition already shown. Keep geometry and layer
colors fixed across the sequence; change only the prescribed state, such as flow,
compartment size, attachment and force direction.
For every boundary transport shot, explicitly record the following in states and
observable_contract: which compartment has the higher concentration of impermeant
solute, and how the contrasted concentrations drive net flow; the solvent source
compartment, path through the boundary, and destination compartment or main
reservoir; and stationary baseline particles remaining on the source side.
When a core reservoir drives storage, pressure or volume change, state its share
of interior space as a readable qualitative proportion, grounded in the facts.
A dominant reservoir must occupy a substantial share of the interior rather than
an incidental spot. Distinguish the solute and solvent by contrasting shape and color.
For intake-driven pressure against a rigid limit, require sustained visible
particle movement through the boundary and clear outward expansion of the core
internal compartment and flexible enclosure to flush contact with the unchanged
outer edge. Start motion within 0.5 seconds, then show short orthogonal outward
force arrows after contact. Keep the action and state times inside the exact
scene duration. Keep required compartments and the mechanism explicit. Use the shared geometry
and layer identity consistently. Show actual expansion alongside force arrows."""
DIAGRAM_LABEL_POLICY = """For each diagram, use 2–4 short diagram_labels with
neutral structure or substance names that remain valid throughout every stage.
Reject result-state adjectives that only apply after a transition and directional action phrases
that duplicate the condition bar or captions. Keep such wording in timed overlays."""

PLAN_AUDIT = """Honor registered parameterized geometry over legacy freeform shape heuristics. A measurable schematic of organ motion using a matching registered mechanism is sufficient when the request does not require natural footage. Macro scale alone does not require a natural-video shot. Check every programmatic scene against the registered capability manifest. Return REVISE if a supported mechanism is declared unsupported or freeform, or if the chosen plugin cannot express the required visible changes.
Review only the current_proposal against the request and frozen facts.
Return JSON {decision:PASS|REVISE, blocker_issues:[string], minor_notes:[string], repair_targets:[{issue:1,scene_id:"scene_01",field:"captions"}]}. For a localized defect list its target fields; use [] for global redesign or PASS.
Identify each real blocker by scene ID or missing required shot. Return PASS when
blocker_issues is empty, even with minor_notes. Do not require optional material.
Keep required claim coverage and correct modality. Use these core blocker checks:
1. If mixed_observation is true, require the macro observation FIRST and the microscopic explanation
after a declared view_change. Do not reject this teaching order. Otherwise present the
connected microscopic mechanism chain before its dependent macro outcome in a traditional causal sequence.
2. Verify the source and destination compartments, gradient and net flow against
the frozen facts. A gradient direction scientifically opposite to the net flow
specified by the facts is a hard blocker. Missing required anatomy or a missing
mechanism is a coverage defect.
3. Reject reversed cause and response. The driver must start before or alongside
its structural response with clear observable phase order. Block contradictory
captions or a premature result. The first visual_state and initial_state must
describe the same opening in meaning; accept paraphrases.
4. For successive diagrams of the same subject, preserve shared geometry, ordered
layers and topology. Check entity_states against the prose opening, visible events and
captions. Reject an undocumented change or an event without frozen evidence. Honor a
declared time jump only when the elapsed time is part of the explanation. The previous observable_contract.end_state is the required
baseline for the next observable_contract.initial_state. A matching inherited
opening pose is never a premature state. A new outcome of the current shot
appearing before its own driving transition is a premature state. Accept
equivalent wording. For PROGRAMMATIC_DIAGRAM keep continuity_from_scene_id null;
it applies to generated footage only. Check generated links for identity and pose.
Put rendering implementation details in minor_notes, never blocker_issues:
literal wording of the 0.4–0.8 s onset window, repeating stationary baseline
particles remaining on the source side in states, precise styling, and optional
layout guidance. Assess meaningful causal order, not exact timing phrasing.
"""
PLAN_AUDIT += REGISTERED_SCOPE + "\n" + DIAGRAM_LABEL_POLICY + "\n" + ROUTING_TAXONOMY + "\n" + PRESERVE_GENERATIVE + "\n" + SCALE_SEPARATION + """
This is a mandatory rejection criterion. If any PROGRAMMATIC_DIAGRAM depicts
natural macro posture change or mixes it with a microscopic mechanism, return
REVISE and direct a split. Also return REVISE if natural appearance is itself required and has no dedicated
generated shot, or if a microscopic mechanism is assigned to GENERATIVE_VISUAL without an
evidence-backed renderer fallback supplied by the runtime. For an evidenced fallback check
whether the exact frozen action is independently verifiable from the generated footage.
When assessing precise diagram relationships, keep them measurable. Never require their reassignment to generation. A required macro action
'reserved for a separate shot' must appear in another actual shot.
"""



def _check_style_guide(value, report):
    if not isinstance(value, list) or not 1 <= len(value) <= 12:
        report("entity_style_guide", _count(value), "1–12 recurring entity style entries")
    if not isinstance(value, list):
        return
    seen = set()
    layer_positions = set()
    for index, item in enumerate(value):
        path = f"entity_style_guide[{index}]"
        if not isinstance(item, dict):
            report(path, item, "an object")
            continue
        entity, shape, color = (item.get(k) for k in ("entity", "geometry", "color"))
        if not isinstance(entity, str) or not 1 <= len(entity.strip()) <= 60:
            report(f"{path}.entity", _length(entity), "a unique name of 1–60 characters")
        elif entity_key(entity) in seen:
            report(f"{path}.entity", entity, "a unique entity name")
        else:
            seen.add(entity_key(entity))
        if not isinstance(shape, str) or not shape.strip():
            report(f"{path}.geometry", _length(shape), "nonempty drawing description")
        if "layer_order" in item:
            order = item["layer_order"]
            if type(order) is not int or order < 1 or order in layer_positions:
                report(f"{path}.layer_order", order, "a unique positive outer-to-inner layer position")
            else:
                layer_positions.add(order)
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            report(f"{path}.color", color, "a #RRGGBB color")


def validate_style_guide(value):
    errors = []
    _check_style_guide(value, _reporter(errors, "storyboard"))
    if errors:
        raise PlanStructureError(errors)
    return value


def _entity_tokens(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    return tuple(word[:-3] + "y" if len(word) > 4 and word.endswith("ies")
                 else word[:-2] if len(word) > 4 and word.endswith(("ches", "shes", "xes", "zes"))
                 else word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is"))
                 else word for word in words)


def entity_key(name):
    return "_".join(_entity_tokens(name))


def _macro_style_entry(entry):
    description = " ".join(str(entry.get(field, "")) for field in ("entity", "geometry"))
    return bool(MACRO_SCALE.search(description)) and not MICRO_SCALE.search(description)


def scope_entity_style_guide(scene, full_guide, *, inherit_layers=True):
    contract = scene.get("observable_contract", {})
    fields = [scene.get("title"), scene.get("design"), *scene.get("diagram_labels", []),
              *(contract.get(key) for key in ("initial_state", "visible_action", "end_state"))]
    fields.extend(state.get(key) for state in scene.get("states", [])
                  for key in ("visual_state", "condition_label"))
    declared = contract.get("visible_relations", [])
    if isinstance(declared, list):
        fields.extend(row.get(key) for row in declared if isinstance(row, dict)
                      for key in ("source", "target"))
    states = contract.get("entity_states")
    visible_ids = {entity_key(key) for key, state in states.items()
                   if isinstance(key, str) and isinstance(state, dict) and state.get("visible", True) is True
                   } if isinstance(states, dict) else set()
    subjects = contract.get("subject_ids", [])
    if isinstance(subjects, list):
        visible_ids.update(entity_key(key) for key in subjects if isinstance(key, str))
    mentions = [_entity_tokens(field) for field in fields if isinstance(field, str)]
    names = [(item, _entity_tokens(item["entity"])) for item in full_guide]
    # A standalone head noun can refer to an entity only when it is unique.
    # Shared heads require a full phrase match.
    heads = [tokens[-1] for _, tokens in names if tokens]
    scoped = [item for item, tokens in names if tokens and (scene.get("modality_route") != DIAGRAM or not _macro_style_entry(item)) and (
        entity_key(item["entity"]) in visible_ids or any(phrase[i:i+len(tokens)] == tokens for phrase in mentions for i in range(len(phrase)))
        or (len(tokens) > 1 and len(tokens[-1]) >= 4 and heads.count(tokens[-1]) == 1
            and ((tokens[-1],) in mentions or
                 (scene.get("modality_route") == GENERATIVE and
                  any(tokens[-1] in phrase for phrase in mentions))))
    )]

    if not inherit_layers or scene.get("modality_route") != DIAGRAM:
        return scoped
    if scene.get("visual_scale") != MICRO and not any(_ordered_layer(item) for item in scoped):
        return scoped
    layers = sorted((item for item in full_guide if _ordered_layer(item)),
                    key=lambda item: item["layer_order"])
    return layers + [item for item in scoped if not _ordered_layer(item)]


def _ordered_layer(item):
    order = item.get("layer_order")
    return type(order) is int and order > 0 and not _macro_style_entry(item)


MICRO, MACRO = "micro_cellular", "macro_organism"
MICRO_SCALE = re.compile(r"\b(?:microscopic|microcellular|subcellular|cellular|cells?|membranes?|organelles?|molecular|molecules?)\b", re.I)
MACRO_SCALE = re.compile(r"\b(?:macroscopic|whole (?:body|organism|organ|specimen)|posture|limb|gait|organ-scale|tissue-scale)\b", re.I)


def infer_visual_scale(scene, scoped_style_guide):
    explicit = scene.get("visual_scale")
    if explicit in (MICRO, MACRO):
        return explicit
    contract = scene.get("observable_contract", {})
    groups = ((scene.get("title"), scene.get("design")),
              (contract.get("initial_state"), contract.get("end_state")),
              (value for row in scoped_style_guide
               for value in (row.get("entity"), row.get("geometry"))))
    for group in groups:
        description = " ".join(value for value in group if isinstance(value, str)).replace("_", " ")
        if MICRO_SCALE.search(description):
            return MICRO
        if MACRO_SCALE.search(description):
            return MACRO
    return MACRO


def locked_layer_palette(scene, guide):
    ordered = sorted(guide, key=lambda row: row.get("layer_order", 99))
    rows = []
    anchors = scene.get("entity_visual_anchor", {})
    for item in ordered:
        anchor = anchors.get(entity_key(item["entity"]), {}).get("appearance", {})
        colors = anchor.get("layer_palette", [])
        geometry = anchor.get("outline_geometry", item["geometry"])
        for index, color in enumerate(colors or [item["color"]]):
            rows.append({"entity_name": item["entity"], "geometry": geometry if index == 0 else
                         f"Layer {index + 1} in approved topology: {anchor['layer_order']}", "color": color.upper()})
        if item["color"].upper() not in {row["color"] for row in rows if row["entity_name"] == item["entity"]}:
            rows.append({"entity_name": item["entity"], "geometry": item["geometry"], "color": item["color"].upper()})
    return rows


def scene_context(scene, facts):
    guide = scope_entity_style_guide(scene, scene.get("entity_style_guide", []))
    reference = scope_entity_style_guide(scene, scene.get("visual_morphology_reference", []),
                                         inherit_layers=False)
    ids = set(scene["observable_contract"]["claim_ids"])
    anchors = scene.get("entity_visual_anchor", {})
    visual = {}
    if scene.get("modality_route") == GENERATIVE or scene.get("visual_scale") in (MICRO, MACRO):
        scale = infer_visual_scale(scene, guide + reference)
        visual["visual_scale"] = scale
        if scale == MICRO:
            visual["locked_layer_palette"] = locked_layer_palette(scene, guide)
    return {
        **visual,
        **({"entity_visual_anchor": anchors} if anchors else {}),
        "scene": scene | visual | {"entity_style_guide": guide, "visual_morphology_reference": reference},
        "visual_morphology_reference": reference,
        "entity_style_guide": guide,
        "state_time_anchors": [{k: state[k] for k in ("state_id", "start", "end", "visual_state")
                                if k in state} for state in scene.get("states", [])],
        "fact_sheet_sha256": digest(facts),
        "claims": [claim for claim in facts["claims"] if claim["id"] in ids],
        "forbidden_outcomes": facts.get("forbidden_outcomes", []),
        "allowed_simplifications": facts.get("allowed_simplifications", []),
    }


class PlanStructureError(ValueError):
    def __init__(self, errors, field=None, message=None):
        if isinstance(errors, str):
            errors = [{"scene_id": errors, "field": field, "got": None, "expected": message}]
        self.errors = errors
        self.scene_id, self.field = (errors[0][key] for key in ("scene_id", "field"))
        self.message = self._describe(errors[0])
        super().__init__("\n".join(f"{row['scene_id']}.{row['field']}: {self._describe(row)}" for row in errors))

    @staticmethod
    def _describe(row):
        got = row["got"]
        got = got if isinstance(got, str) and got.endswith(" chars") else repr(got)
        return f"got {got}, expected {row['expected']}"


def _reporter(errors, scene_id):
    def report(field, got, expected):
        errors.append({"scene_id": scene_id, "field": field, "got": got, "expected": expected})
    return report


def _length(value):
    return f"{len(value.strip())} chars" if isinstance(value, str) else value


def _count(value):
    return len(value) if isinstance(value, list) else value


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return type(value) in (int, float) and (type(value) is int or isfinite(value))


def _normalize_scene(scene, scene_id):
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
        if design is None or (isinstance(design, str) and (len(design.strip()) < 15 or design.strip() in ROUTES)):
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
    presentation=plugin_presentation(scene)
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


def _normalize_plan(value, bounds=None, ceiling=10):
    if not isinstance(value, dict) or not isinstance(value.get("scenes"), list):
        return value, []
    scenes, changes = [], []
    for index, scene in enumerate(value["scenes"], 1):
        normalized, records = _normalize_scene(scene, f"scene_{index:02}")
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


MODALITY_BUDGET_GUIDANCE = """Honor max_generative_scenes for the selected scene count.
Use current_generative_scenes and remaining_generative_slots as authoritative.
If the quota is full, do not block an abstract diagram merely to request more
generation. Fit required macro actions within the cap by merging only adjacent
same-subject, same-phase actions that form one continuous movement. Keep all
microscopic mechanisms in PROGRAMMATIC_DIAGRAM regardless of free slots."""


def _wan_limits(budget_config):
    return {key + "_limit": (budget_config or {}).get(key + "_limit", CAPS[key])
            for key in ("wan_t2i", "wan_i2v")}


def compute_max_generative_scenes(budget_config, total_scenes):
    limits = _wan_limits(budget_config)
    return max(0, min(2, total_scenes - 1, limits["wan_t2i_limit"] // 2,
                      limits["wan_i2v_limit"] - 1))


def validate_plan(value, facts, total_duration, backend="auto", scene_max_duration=None, *, budget_config=None, duration_range=None, reviewed_fallbacks=()):
    if scene_max_duration is None:
        shots=value.get("scenes") if isinstance(value,dict) else None
        mixed=(isinstance(shots,list) and len(shots) in (2,3) and all(isinstance(s,dict) for s in shots)
               and shots[0].get("archetype")=="natural_motion" and all(s.get("modality_route")==DIAGRAM for s in shots[1:]))
        scene_max_duration=11 if mixed else 10
    normalized, normalizations = _normalize_plan(value, duration_range, scene_max_duration)
    return _validate_normalized_plan(normalized, normalizations, facts, total_duration, backend, scene_max_duration,
                                     budget_config=budget_config, duration_range=duration_range, reviewed_fallbacks=reviewed_fallbacks)


def _validate_normalized_plan(value, normalizations, facts, total_duration, backend, ceiling, require_mixed=False, *, budget_config=None, duration_range=None, reviewed_fallbacks=()):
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
    if backend!="manim" and any(isinstance(s,dict) and s.get("archetype")=="natural_motion" for s in scenes):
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
    from ..harness.archetypes import ArchetypeRegistry
    registry = ArchetypeRegistry()
    compiled_names = registry.compiled_plugins()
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
            for field in ("visible_action", "end_state"):
                if not _text(contract.get(field)):
                    report(f"observable_contract.{field}", contract.get(field), "nonempty text")
            forbidden = contract.get("forbidden_errors")
            if not isinstance(forbidden, list) or not forbidden or any(not _text(item) for item in forbidden):
                report("observable_contract.forbidden_errors", forbidden, "a nonempty list of specific visual errors")
            simplifications = contract.get("allowed_simplifications", [])
            if not isinstance(simplifications, list) or any(not _text(item) for item in simplifications):
                report("observable_contract.allowed_simplifications", simplifications, "a list of nonempty strings")
        for field in ("title", "design"):
            if not _text(scene.get(field)):
                report(field, scene.get(field), "nonempty text")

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
            presentation, problem = diagram_presentation(scene, scoped_guide)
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
    if not errors:
        errors.extend(validate_scene_relations(timeline, known))
    if errors:
        raise PlanStructureError(errors)
    return {"fact_sheet_sha256": digest(facts), "entity_style_guide": styles, "scenes": timeline,
            "normalizations": normalizations, "max_generative_scenes": cap,
            **({"duration_range": [minimum, maximum], "total_duration": start} if duration_range else {})}


def renderer_measurement_conflicts(board):
    blockers = []
    for scene in board["scenes"]:
        contract = scene.get("observable_contract", {})
        required = [r["id"] for r in contract.get("relations", []) if r["kind"] in {"contact", "separation"}]
        if not required:
            continue
        presentation, _ = diagram_presentation(scene)
        if scene["modality_route"] == GENERATIVE or presentation.get("renderer") == "freeform":
            blockers.append(f"{scene['scene_id']}: {', '.join(required)} requires bound painted contours. "
                            "This renderer cannot measure them. Keep required relations on a measurable "
                            "diagram, and depict recognizable form or deformation in a compatible shot. "
                            "Check each relation against the frozen claims before revising the storyboard.")
    return blockers


def _grade_plan_audit(response):
    blocker_field = "blocker_issues" if "blocker_issues" in response else "issues"
    blockers = response.get(blocker_field, [])
    if not isinstance(blockers, list) or any(
        not isinstance(issue, str) or not issue.strip() for issue in blockers
    ):
        blockers = ["Independent reviewer returned invalid blocker issues. Review the current plan again."]
    elif blocker_field == "issues":
        if response.get("decision") == "PASS":
            blockers = []
        elif not blockers:
            blockers = ["Independent review did not approve; address the opening pose, causal timing and modality rules."]
    notes = response.get("minor_notes", [])
    notes = [note for note in notes if isinstance(note, str) and note.strip()] if isinstance(notes, list) else []
    return {"decision": "REVISE" if blockers else "PASS", "blocker_issues": list(blockers),
            "minor_notes": notes}


AUTO_TEACHING_ROUTE = """For a goal that asks for both a visible phenomenon and its internal cause,
choose observation_then_mechanism. A visible change within a microscopic or internal structure alone is a diagram goal. A natural observation requires a separately requested external phenomenon visible in its environmental context. Start with one 4-5 second contextual natural_motion observation,
then use one or two registered diagrams to explain the causal mechanism. For a purely internal
mechanism use deterministic diagrams throughout. Choose a natural-only lesson only when the goal
is solely an external observation. For each change of modality or biological scale, declare
observable_contract.transition with kind=view_change, the specific allowed change and a brief cue
visible at the cut. Show the same biological condition across the change of representation."""
def validate_teaching_route(shots,primary,mixed_observation):
    routes=[s["modality_route"] for s in shots]
    if mixed_observation:
        valid=(len(shots) in (2,3) and routes==[GENERATIVE]+[DIAGRAM]*(len(shots)-1)
               and shots[0].get("archetype")=="natural_motion" )
        if valid and not 4<=shots[0]["duration"]<=5:
            raise PlanStructureError([dict(scene_id=shots[0]["scene_id"],field="duration",got=shots[0]["duration"],expected="4-5 seconds for the opening observation")])
        expected="one 4-5 second external observation followed by one or two internal diagrams"
    else:
        route=GENERATIVE if primary=="natural_motion" else DIAGRAM
        valid=all(value==route for value in routes)
        expected=f"all shots use {route} for the selected teaching goal"
    if not valid:
        raise PlanStructureError([dict(scene_id=shots[0]["scene_id"],field="modality_route",got=routes,expected=expected)])


NATURAL_PLAN_PROMPT="""Direct a continuous natural-video lesson grounded in the supplied frozen facts and their scope.
Use natural_motion for every shot with modality_route GENERATIVE_VISUAL, view_mode natural and visual_scale macro_organism.
Return JSON {entity_style_guide:[{entity,geometry,color}],scenes:[{title,design,duration,modality_route,archetype,
view_mode,visual_scale,route_reason,diagram_labels:[],continuity_from_scene_id,states:[{state_id,start,end,condition_label,visual_state}],
captions:[{state_id,text}],observable_contract:{claim_ids,subject_ids,initial_state,visible_action,end_state,forbidden_errors}}]}.
Use recognizable unlabeled anatomy and its actual natural coloration. Give each declared entity a short stable English name,
visible geometry and a distinct visible HEX color in the style guide. Use exact entity names in subject_ids.
Do not promise drawn labels, silhouette sprites, schematic color overlays, contour measurements, arrows or symbolic auxiliary signals.
Describe the actual physical observation and the one dominant movement. Cover every frozen claim in the lesson, using captions
for supporting facts. Use the smallest eligible number of shots within the supplied time budget, using integer durations.
States partition every second without gaps; each condition_label describes the visible condition during that interval.
Use 1-3 brief captions per shot tied to state_ids. The first visual_state must match the initial_state.
In a continuous shot, inherit the previous end pose and frame via continuity_from_scene_id using IDs scene_01, scene_02 etc.
Maintain the same camera and subject. The next shot advances the action. Omit diagram-only presentation, relations and layer constraints.
Use supplied verified events where relevant. Do not invent anatomical events outside the teaching goal."""


VISUAL_LIMITS_RULES = """
Use the selected archetype's visual_limits as a binding contract. For compiled diagrams keep
independent reference and output hues within max_reference_colors and max_output_colors,
respectively. The combined bounds limit the entity colors promised in one visual state.
With a shared hue, declare the same color for the corresponding named tracks. Distinguish identities with the available
managed labels, using compact wording the label renderer can wrap. Respect max_managed_labels.
When max_attachment_colors is declared, reserve that hue for the independently docked short marks.
The short-mark allowance applies only to independently docked marks. Explicitly declared output
traces are primary path geometry and may grow along the reference while a distinct mark stays docked.
Evaluate the supported trace and short mark as separate roles under their respective limits.
Use those marks only when the teaching goal or a locked visual event calls for them. When the requested
outcome is separate completed pairs, require a clear gap across the full width and a trace next to
each detached track. Keep colors and completed stage values continuous across a cut.
When supports_extra_sprites, supports_direction_arrows or supports_independent_object_translation
is false, omit that unsupported graphical element or motion from design, entity_style_guide and
every visual_state or observable contract. Follow grammar_constraints for topology and motion.
Read realized_geometry_semantics as the geometry that will actually appear. Where endpoints are
fixed but the tracks bow during local opening, 'fixed' describes the endpoints and lack of overall
translation. Accept the curved span in audit. Do not require straight tracks or forbid the supported bow.
Apply every unsupported_kinematics entry as a negative visual limit. If an opening is symmetric and
fixed, show that supported motion and the supported single or dual output, then hold. Leave traveling
windows or differential flank motion to explanatory text when allowed by the goal. If antiparallel or
segmented growth is unsupported, state that the graphic is a conceptual illustration of complementary
composition and omits separate directions and fragments. Record any such visual omission in
observable_contract.allowed_simplifications as a list of strings, and describe the scientific detail in
captions or condition text when relevant. Preserve essential claims. Flag missing essential capabilities instead of
promising an unrenderable visual. In audit return REVISE when design or any other field violates a limit. Record that finding as blocking.
Apply single_channel_side only to scenes that choose channels=1. Place the active template role and its
managed label anchor on that side. The opposite reference may remain visible and labeled within the same
label budget. This field places one output when only one is needed. When the storyboard requires two
outputs, use a registered two-channel mode if available, with its documented shared or separate timing.
Explicitly name one output trace and its template side in single-channel designs.
When extra sprites are disabled and only one reference hue and one output hue are supported, describe
an opening interior as empty space bounded by the reference geometry. Do not assign it an independent fill color.
In audit, count actual diagram_labels and additional on-screen labels explicitly promised by the design.
Entity identities in the style guide do not automatically add on-screen labels.
For supports_independent_object_translation=false, reject an opening window that shifts along the tracks
or a separately rendered object that slides over them. If the geometry grammar permits, use a fixed or
expanding local opening, delayed growth and a stable hold. Describe independent travel in captions only.
For supports_extra_sprites=false, independently scan geometry in entity_style_guide, every visual_state
and the observable_contract. Treat even a small separately rendered envelope, detached moving block or
overlay sprite as a blocker unless the primitive explicitly declares that layer. Remove that visual promise
from every affected field. Keep the fact in a caption or condition strip using permitted simplifications.
"""


SCIENCE_RULES = (" Check scope, timing and direction against quoted evidence. Do not turn a local or "
                     "component action into a whole-object mechanism. State time compression and distinguish "
                     "net flow from individual movement. Use learner-facing labels rather than code identifiers. "
                     "Condition labels stay visible for their full state. Use 'Initially' for onset-only facts. ")

PLUGIN_PLAN_PROMPT = """Plan a lesson from the frozen facts and requested scope. Return one JSON object:
{entity_style_guide:[{entity,geometry,color}],scenes:[{title,design,duration,archetype,modality_route,route_reason,
view_mode,visual_scale,diagram_labels,states:[{state_id,start,end,condition_label,visual_state}],
captions:[{state_id,text}],events?,observable_contract:{claim_ids,subject_ids,initial_state,visible_action,end_state,forbidden_errors,transition?}}]}.

Choose only the selected route and registered primitives in capability_manifest. For a combination of compiled
plugins, select each shot's archetype from the supplied registered capability manifest.
natural_motion is reserved for authorized external footage. Never invent another archetype.
For every visible element and action
in the style guide, design and contract, identify exactly one primitive that can draw it. Use short stable English
entity names, supported hex colors and exact subject IDs. Specify the mode in design. In PROGRAMMATIC_DIAGRAM
shots use a single compiled panel. Keep the camera, reference, moving structure and mechanism mode consistent
across adjacent shots of the same mechanism. Use schematic view for compiled diagrams, macro_organism scale for organ-level and micro_cellular for cellular views. Use diagram labels for structures the viewer must identify.

""" + VISUAL_LIMITS_RULES + """
Use integer durations. A PROGRAMMATIC_DIAGRAM shot lasts 3–10 seconds by default; honor explicit timing limits.
Split a 15-second all-diagram lesson into 2–3 shots (for example 8 + 7 seconds). The durations must sum exactly to
the target unless timing supplies a duration_range. Use 1–4 contiguous states per shot, covering zero to its duration.
Use one to three brief captions tied to existing state IDs. Match each condition and the first state to the actual pose.
Keep diagram_labels as strings. If a supported diagram label must appear in a particular state, add an
events entry {kind:"label",text:<exact diagram_labels entry>,state_id:<existing state ID>}. Use start_s
instead of state_id only when the onset is specified directly in scene seconds. Omit events for untimed labels.
Supply forbidden_errors as a nonempty list of specific strings. If supplied, subject_ids must exactly match the
entity names in entity_style_guide. Omit transition when there is no explicit change; never output transition:null.
When changing modality, condition, viewpoint or time, or replaying, use kind condition_change, view_change, replay
or time_jump as appropriate. Include allowed_change and a cue of at most 60 characters, ideally 3–7 English words.
Carry the previous ending into the next opening. Describe the observable change during each interval. Bind visible participants in entity_states with opening, events [{at_frac,to_state,claim_id}], end and visible; for distinct causal steps use caused_by on the effect event.
Show the requested endpoint before concluding.
For observation_then_mechanism start with a 4-5 second external observation using GENERATIVE_VISUAL, natural_motion,
natural view and macro_organism scale. Follow with the internal diagram and declare
transition={kind:view_change,allowed_change:string,cue:string} in its observable_contract. Natural shots show
physical subjects without diagram labels. Only continuous generated footage takes a continuity_from_scene_id
input frame. Explain each route in terms of the requested teaching goal."""

PLUGIN_PLAN_PROMPT += SCIENCE_RULES

PLUGIN_AUDIT_PROMPT = """Review the current proposal against the frozen claims, request and selected capability manifest.
Every promised graphic and motion must map to a supported primitive. Supporting claims can be taught in captions,
condition strips, labeled peripheral dots or the paired observation. Preserve that distinction in repairs. Check
claim coverage, labels, state windows and caption timing, inherited poses, stable flow holds and declared view changes.
When a label has a promised onset, review its events declaration against the scene states and exact diagram label.
""" + VISUAL_LIMITS_RULES + """
For PROGRAMMATIC_DIAGRAM, continuity_from_scene_id is null.
Never return REVISE because continuity_from_scene_id is null on a compiled diagram. Assess continuity using
entity_states, inherited descriptions and the previous ending pose. Use each state's visual_state prose to assess
arrow presence and strength. Never require show_arrow or arrow_scale as structured storyboard state fields;
the producer maps visual descriptions to the plugin parameters.
Return {decision:PASS|REVISE,blocker_issues:[string],minor_notes:[string],repair_targets:[{issue,scene_id,field}]}.
Give one-based blocker indices and actual editable fields for local repairs. Use [] for global redesign or PASS.""" + SCIENCE_RULES

def _legacy_plan_prompt(manifest):
    prompt = """Build a storyboard using only frozen claims. Follow facts.lesson_scope when supplied: depict given conditions as established at the opening and finish at the requested endpoint. Return JSON {entity_style_guide:[{entity,geometry,color,layer_order?}],scenes:[{
title, design, duration, modality_route, archetype, unsupported_reason?, visual_scale?, view_mode?, route_reason, diagram_labels:[string],
states:[{state_id,start,end,condition_label,visual_state}], captions:[{text,state_id}],
observable_contract:{claim_ids,initial_state,visible_action,end_state,forbidden_errors}}]}.
For PROGRAMMATIC_DIAGRAM select a registered archetype for every scene; only if a necessary capability is absent, use unsupported with a precise unsupported_reason. For GENERATIVE_VISUAL set archetype to natural_motion.
Specify the supported movement and geometry of the selected mode in the contract.
For real organisms and organs describe each visual as an organism silhouette; reserve symbols for abstract entities. For curtain_cover, design and observable_contract must assign exactly one fixed reference and one moving cover. Keep contextual anatomy in captions or optional peripheral indicators; do not require another nested background layer. Apply the registered mode guide separately to net migration and equilibrium; logical left/right sampling regions in one continuous medium share the background. Honor visual_conventions for all labels, opening states, colors and motion. For an 18-second single mechanism prefer two compact scenes. Add scenes only for new teaching events.
Available capabilities: """ + str(manifest) + """
Select the simplest registered mechanism that directly shows the requested observable change. When one mechanism can carry the whole lesson, keep that archetype and the same subjects through all scenes, including setup and recap. Treat upstream triggers and downstream effects as timed auxiliary cues or captions; do not invent separate signal-path, molecular machinery or natural footage scenes for context. A schematic observation of the target in a fixed view can use an anatomical parameterized plugin. Choose natural video for a required natural observation. When the previous shot already reached its endpoint, the next shot inherits that endpoint in its initial_state, first visible_state, entities and caption. Represent an ongoing process at that endpoint with a new observation of its motion; avoid replaying the preceding approach. Use each plugin's actual input vocabulary to constrain visible commitments. For spatial_gradient promise only circle, square or diamond in design, style guide and observable contract. If concentrations reach equilibrium, reserve a distinct final state (typically the last 20-30 percent) for the equalized distribution, with a condition_label such as Concentrations equalized. Synchronize reaching the endpoint with that label. For a natural observation, use natural morphology and lighting without artificial palette changes, annotations or overlay arrows.
Prefer a single compiled panel. Start with the initial state and animate the mechanism, using timed labels for context. Avoid decorative panels or separate gauges. Use short English entity names and put teaching roles in role or labels. For registered shots set presentation={simultaneous_panels:1,renderer:"compiled",spanning_entities:[]}.
When a teaching claim requires an increase or decrease in horizontal size across two states of one subject in a comparable view, declare observable_contract.relative_width with subject, reference (another identifiable structure of stable size), direction (increase or decrease), start and end in scene seconds. Use only for two visibly resolvable widths. Set fixed_framing=true when the reference must retain its on-screen size and viewpoint. Set monotonic=true when a one-way change throughout the interval matters. Split multi-phase responses into distinct shots when needed.
For a flat diagram whose educational goal requires a connected branching path entering each depicted
region, or an interface that must follow a visible region boundary, declare observable_contract.visible_relations.
Each row has id, kind (terminal_inside or boundary_follows), source and target (distinct exact style guide
entities with unique flat colors), targets (number of separate target regions), start and end in scene seconds.
For a palette-bound arrival that must coincide with a teaching beat, use kind first_arrival, one moving source and one fixed target, targets=1, and the earliest/latest allowed arrival times in seconds. Both fills must be visible from frame zero. For boundary_follows include side (top, bottom, left, right in the image). Use only when the visible relation
is scientifically required. A terminal_inside relation needs one continuous path with a distinct terminal
inside each target. Both relations are measured on actual frames and can be implemented with freeform geometry.
When a required viewpoint intentionally partially covers another structure, declare
observable_contract.allowed_projection as [{front,back,start,end,reason}] using exact style entity names
and scene seconds. Only declare a scientifically justified projection. Review the relative positions
and contours of the key visible entities against the textbook morphology reference.
For an incoming cut that changes condition, viewpoint, restarts time or skips ahead, declare
observable_contract.transition={kind:condition_change|view_change|replay|time_jump,
allowed_change:string,cue:string}. Use a short, specific viewer-facing cue in the lesson language.
For condition changes, changed_population_ids may list only populations whose quantity or region
is explicitly changed by the declared condition and supported by frozen facts. Carry all unaffected
state through the cut. For ordinary continuity omit transition. Align the first frame of every
caption or state label asserting an outcome with the observable event. When a later shot shows
a process again from its earlier state at a new scale, declare replay and visibly cue the reset.
Compose around the mechanism and its smallest important feature. Use a compact stable symbol key
for repeated identities and reserve simultaneous leaders for spatial relationships.
Choose any allowed_scene_counts value from timing. Use integer durations within
min_scene_duration_by_modality and max_scene_duration. A diagram can use 3 seconds
and a generated scene needs at least 4 seconds. Aim for total_duration when feasible. When timing supplies a
 duration_range, any total within those inclusive bounds is valid. Otherwise match
 total_duration exactly. If a duration is invalid, redistribute seconds among adjacent
scenes and update affected state endpoints while preserving their intended order.
On revision, make the smallest local edits required by the latest feedback.
For semantic revision, act only on the supplied blocker issues. Preserve valid,
unflagged scenes and their cause-to-effect order. Change the count,
duration or position of a scene only when necessary to resolve a blocker, and
retain the causal sequence when reallocating time.
The validator permits one to three timed caption cues per scene. Prefer two concise
captions, and never produce more than three. Merge closely related explanations
rather than adding cues. Use plain diagram_labels, 1–35 characters
each, and an empty list for generated visuals. Use at most four chronological
non-overlapping states with distinct IDs and condition_label of 1–48 characters.
Each scene needs at least one state, partitioning all time from zero to full length
with exact boundaries, no holes or overlap. Write the opening pose once as
observable_contract.initial_state and omit visual_state from the first state; the
system copies it to that state. If supplied, both fields must describe the same
static opening pose in meaning. Describe only the landmarks and states needed to render and review the pose.
Describe only what is already visible at the start of each state. Write captions
with text and state_id only, omitting start and end. The system uses the referenced
state interval, splitting shared windows sequentially. Omit state_id only for a
caption valid throughout the shot. Every caption must describe the visible state
or dominant action in that shot. Reserve captions about other actions for the
shots that depict those actions.
Use a dedicated generated shot for natural macro action. Show its causal
mechanism separately using the same modality taxonomy.
Declare visual_scale micro_cellular for microscopic diagrams and macro_organism for
macroscopic subjects including anatomical schematics. Give visible nested style entities
a unique positive layer_order from outermost to innermost and name them in the scene contract.
Omit layer_order for sibling structures, signals, paths, stimuli and other non-nested objects.
For opposing responses to different conditions, show each condition before its response.
A mechanism recap can compare two explicitly labeled conditions side by side. Do not animate
one condition becoming the other without a visible causal cue. Declare which structure
changes, which landmarks persist, and how far the evidence supports the change.
Use distinct flat HEX fills for microscopic layers and realistic external forms.
On a dark canvas, every visible entity, including the outermost boundary, needs
relative luminance of at least 0.06. Keep hue consistent with scene descriptions
and increase lightness for very dark colors. Give consecutive nested layers clearly
different hue or brightness, avoiding neighboring shades that read as one layer.
Define one shared palette with 1–12 unique task entities, shape/geometry descriptions
and #RRGGBB colors. Each repeated entity keeps its geometry and color across routes.
Check these counts and ranges before returning JSON.
Every frozen claim ID MUST be covered; group compatible claims in a diagram if necessary.
Before replying, verify that no supplied claim ID was omitted. Each scene
must visibly change over time.
Chemical notation is allowed. Omit measurements. No labels
in generated Wan visuals. For comparison diagrams show both subjects from frame zero,
use one color and the declared geometry per entity class, and include only structures
supported by the frozen facts. A natural_motion lesson may use natural video throughout.
If require_mixed is true, include at least one generated scene within the configured cap. For the manim backend use
only diagrams. Make labels and numbers separate timed captions; keep them brief.
Use the requested language for titles and captions. Do not invent numeric data.
For a qualitative comparison use clearly stated relative conditions and no invented
axis values. An explanatory caption supplements a visible mechanism. For a genuine
change of conditions within the scene, declare non-overlapping states and bind any
state-specific captions to their state_id (omit it for all-scene captions).
""" + "\n" + DIAGRAM_LABEL_POLICY + ROUTING_TAXONOMY + "\n" + DIAGRAM_CLARITY + "\n" + PRESERVE_GENERATIVE + "\n" + SCALE_SEPARATION + "\n" + SLOT_ALLOCATION + "\n" + CAUSAL_SEQUENCE + "\n" + MICROSCOPIC_STRUCTURE
    prompt += """\nUse any visual_morphology_reference as anatomical grounding for the style guide. The biological scale is determined by the visible subject, independent of stylization. Use macro_organism and view_mode=schematic for organ-level internal schematics; a cross-section does not make an organ cellular.
For a continuing subject, include observable_contract.subject_ids in BOTH shots listing its
exact physical entity names from entity_style_guide. Localized prose alone cannot bind the subject.
Prefer the immediately preceding compatible generated shot. Set continuity_from_scene_id
to an earlier generated scene ID when the same physical
subject persists and the prior end pose directly matches this initial state, even
across intervening diagram shots. Otherwise set null. Reuse the exact shared entity
colors and boundary definitions across generated views of the same subject."""
    prompt += "\n" + DIAGRAM_CAPABILITIES + """
For every diagram supply observable_contract.presentation with simultaneous_panels,
renderer (compiled or freeform), and spanning_entities (exact visible labels for
structures required to physically span a separate divider). The divider and its enclosing
outline are boundaries. List only a distinct structure crossing the boundary; use [] if none is required."""
    prompt += "\nUse the smallest eligible scene count that clearly covers all facts. Integrate comparisons or optional context into the current timeline wherever possible. Prefer a continuous sequence that preserves entity states; each shot should advance the requested explanation. Use stable machine IDs throughout. Before returning, check every event against the preceding state and every closing state against the next opening."
    prompt += (" For a directed transfer or regulation between rigid subjects, plan for the flow_chain "
               "compiler. Keep node identities and positions stable. Each relation has one positive-duration "
               "activation window: begin with an empty gap, grow the oriented edge as the transfer travels, "
               "then retain it. Reveal role labels at declared state boundaries. Use energy, matter, signal or "
               "inhibition semantics. Only request additional instruments or geometry when the teaching goal "
               "requires them. Use English common names and visible morphology in the style guide.")
    prompt += (" For rigid flow subjects use only {entity,role,color_hint} in the style guide, color_hint in hex. "
               "Use beats:[{claim_id}] to cite every depicted claim including static context. The compiler derives "
               "claim_ids and each entity end from its last event or opening. Omit these derived fields. "
               "The flow compiler supports rigid nodes, four directed edge types, hidden or dim initial edges and role labels. "
               "Build within these primitives. Limit the lesson to the request. Explicit omissions in allowed_simplifications "
               "exclude those mechanisms and their entities from all shots.")

    prompt += "\n" + RELATION_PROMPT + "\n" + SPECIMEN_GUIDANCE + "\n" + MODALITY_BUDGET_GUIDANCE
    prompt += """
For a new causal sequence author the timed entity events first. On each effect event add
caused_by:[driver_entity_id,driver_state] pointing to its immediate visible predecessor.
Its claim_id must support that dependency. The compiler derives causal_links from these events.
Leave the separate causal_links list empty when using caused_by. Use independently supported
multiple causes only when needed. An upstream cause connected via an intermediate event needs
no duplicate direct edge to the final outcome. Write captions, action and end_state from this
timeline, placing outcomes only after their prerequisites. For a comparison without causation
no dependency is needed."""
    prompt+="\n"+REGISTERED_SCOPE
    return prompt


def visual_limit_blockers(storyboard, plugin_limits):
    from ..harness.visual_limits import (
        conflicting_kinematics, conflicting_template_side, explicit_extra_sprite, explicit_object_translation,
        single_output_in, unsupported_region_fill,
    )

    def texts(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, child in value.items():
                if key not in {"forbidden_errors", "allowed_simplifications", "claim_ids", "subject_ids"}:
                    yield from texts(child)
        elif isinstance(value, list):
            for child in value:
                yield from texts(child)

    blockers = []
    for index, shot in enumerate(storyboard["scenes"], 1):
        plugin = shot.get("archetype")
        limits = plugin_limits.get(plugin, {})
        checks = [(key, detect) for key, detect in (
            ("supports_extra_sprites", explicit_extra_sprite),
            ("supports_independent_object_translation", explicit_object_translation),
        ) if limits.get(key) is False]
        unsupported = limits.get("unsupported_kinematics", [])
        side = limits.get("single_channel_side")
        restricted_fill = (limits.get("supports_extra_sprites") is False
                           and limits.get("max_reference_colors") == limits.get("max_output_colors") == 1)
        if shot.get("modality_route") != DIAGRAM or not (checks or unsupported or side):
            continue
        styles = scope_entity_style_guide(shot, shot.get("entity_style_guide") or storyboard.get("entity_style_guide", []))
        local_styles = shot.get("entity_style_guide") or styles
        state_texts = [state.get("visual_state") or "" for state in shot.get("states", [])]
        fields = {"design":shot.get("design"), "entity_style_guide":[e["geometry"] for e in styles],
                  "visual_state":[state.get("visual_state") for state in shot.get("states", [])],
                  "observable_contract":shot.get("observable_contract")}
        sid = shot.get("scene_id", f"scene_{index:02}")
        if side in ("upper", "lower") and single_output_in(shot, state_texts):
            wrong_side = "upper" if side == "lower" else "lower"
            if mismatch := conflicting_template_side(local_styles, state_texts, wrong_side):
                field, subject = mismatch
                blockers.append(f"{sid} {field}: {subject} binds the single output to the {wrong_side} track. "
                                f"Use the {side} track for the active template and align the managed labels "
                                f"with single_channel_side={side}.")
        if restricted_fill and (fill := unsupported_region_fill(local_styles, state_texts)):
            field, description = fill
            blockers.append(f"{sid} {field}: unsupported independent interior fill '{description}'. "
                            "Describe a hollow opening bounded by the reference geometry. "
                            "Remove the separate fill color from the visual states and style guide.")
        for field, value in fields.items():
            for capability, detect in checks:
                match = next((match for text in texts(value) if (match := detect(text))), None)
                if match:
                    blockers.append(f"{sid} {field}: {plugin} has {capability}=false. "
                                    f"Remove the visual promise '{match}' and keep the supported geometry. "
                                    "Explain the context in captions or condition strips using permitted simplifications.")
        fields["forbidden_errors"] = (shot.get("observable_contract") or {}).get("forbidden_errors")
        for capability in unsupported:
            for field, value in fields.items():
                match = next((hit for text in texts(value)
                              if (hit := conflicting_kinematics(text, capability, forbidden=field=="forbidden_errors"))), None)
                if match:
                    blockers.append(f"{sid} {field}: UNSAT {capability}. Visual instruction '{match}' "
                                    "conflicts with realized_geometry_semantics. Align the visual wording to the "
                                    "realized geometry. Record any permitted omission in allowed_simplifications.")
    return blockers


def contract_wording_paths(scene):
    """Writable prose fields, with all claim bindings and timing retained."""
    fields = {"design":("design",)}
    for collection, keys in (
        ("states", ("visual_state","condition_label")),
        ("captions", ("text",)),
        ("entity_style_guide", ("geometry",)),
    ):
        for index, _ in enumerate(scene.get(collection, [])):
            for key in keys:
                fields[f"{collection}[{index}].{key}"] = (collection,index,key)
    for key in ("initial_state","visible_action","end_state","forbidden_errors"):
        fields[f"observable_contract.{key}"] = ("observable_contract",key)
    if (scene.get("observable_contract") or {}).get("transition"):
        for key in ("cue","allowed_change"):
            fields[f"observable_contract.transition.{key}"] = ("observable_contract","transition",key)
    return fields


def reconciled_wording(scene, reply):
    paths = contract_wording_paths(scene)
    edits = reply.get("edits")
    omissions = reply.get("allowed_simplifications")
    if (not isinstance(edits, dict) or not edits or not edits.keys() <= paths.keys()
            or not isinstance(omissions, list) or not omissions or any(not _text(item) for item in omissions)):
        raise ValueError("Require scoped wording edits and explicit allowed_simplifications")
    updated = deepcopy(scene)
    for field, value in edits.items():
        if field == "observable_contract.forbidden_errors":
            if not isinstance(value, list) or not value or any(not _text(item) for item in value):
                raise ValueError("Require a nonempty list of forbidden_errors")
        elif not _text(value):
            raise ValueError("Require nonempty wording")
        *parents, key = paths[field]
        target = updated
        for parent in parents:
            target = target[parent]
        target[key] = value
    if updated == scene:
        raise ValueError("No wording was changed")
    contract = updated["observable_contract"]
    contract["allowed_simplifications"] = list(dict.fromkeys([*contract.get("allowed_simplifications", []),*omissions]))
    return updated


class CapabilityGap(ValueError):
    def __init__(self, required, available, *, conflicts=()):
        self.details = {"required_capabilities": sorted(required),
                        "available_capabilities": available,
                        "recommended_interface": {"capabilities": sorted(required)}}
        if conflicts:
            self.details["non_negotiable_visual_events"] = list(conflicts)
        super().__init__("No eligible plugin supports the required visual capabilities: " + ", ".join(sorted(required)))


def check_visual_intent_capabilities(intent, manifest):
    from ..planning.visual_intent import unsupported_events

    if blocked := unsupported_events(intent, manifest):
        needed = {key for row in blocked for key in row.get("required_capabilities", ())}
        raise CapabilityGap(needed, {key: plugin["capabilities"] for key, plugin in manifest.items()},
                            conflicts=blocked)


def storyboard_visual_intent_blockers(board, intent, manifest):
    from ..planning.visual_intent import omission_blockers

    scenes = board["scenes"]
    names = {s.get("archetype") or ("natural_motion" if s.get("modality_route") == GENERATIVE else None)
             for s in scenes}
    check_visual_intent_capabilities(intent, {name: manifest[name] for name in names if name in manifest})
    return omission_blockers(board, intent)


def plan(task, facts, ask, event=None, *, morphology_reference=(), event_references=(),
         visual_intent=None, preflight_only=False):
    from ..harness.archetypes import ArchetypeRegistry, VISUAL_CAPABILITIES
    from ..harness.visual_limits import FLAG_KEYS
    intent = visual_intent or {}
    registry = ArchetypeRegistry()
    manifest = registry.capability_manifest()
    compiled_names = registry.compiled_plugins()
    plugin_limits = {name: row["visual_limits"] for name, row in manifest.items()}
    limits = _wan_limits(task.get("budget_overrides"))
    ceiling = task.get("scene_max_duration", 10)
    require_mixed = task.get("require_mixed", False)
    diagram_min = MIN_SCENE_DURATION[DIAGRAM]
    extra = MIN_SCENE_DURATION[GENERATIVE] - diagram_min if require_mixed else 0
    duration_range = _duration_range(task)
    minimum, maximum = duration_range or (task["duration"], task["duration"])
    allowed_counts = [count for count in SCENE_COUNTS
                      if (not require_mixed or count >= 2)
                      and diagram_min * count + extra <= maximum and minimum <= ceiling * count]
    if not allowed_counts:
        raise ValueError("Duration cannot be split within the eligible scene duration bounds")
    caps = {count: 0 if task["backend"] == "manim" else compute_max_generative_scenes(limits, count)
            for count in allowed_counts}
    if require_mixed and not any(caps.values()):
        raise ValueError("Mixed storyboard requires budget for one generated scene and one retry")
    timing = {"max_generative_scenes": caps, "wan_budget": limits, "allowed_scene_counts": allowed_counts, "min_scene_duration_by_modality": MIN_SCENE_DURATION,
              "max_scene_duration": ceiling, "total_duration": task["duration"]}
    if duration_range is not None:
        timing["duration_range"] = duration_range
    prompt = ""
    primary = None
    mixed_observation=False
    fastpath = task.get("engine") == "v6" and not require_mixed
    if fastpath:
        capabilities = {key: value["summary"] for key, value in manifest.items()}
        support = {key: value["capabilities"] for key, value in manifest.items()}
        strategy = task.get("render_strategy", "auto")
        if task["backend"] == "manim" or strategy == "grounded_schematic":
            eligible = compiled_names
        elif strategy == "natural_motion":
            eligible = {"natural_motion"}
        else:
            eligible = registry.plugin_names()
        check_visual_intent_capabilities(intent, {name: manifest[name] for name in sorted(eligible)})
        required = frozenset()
        preferences = frozenset()
        matching = set(eligible)
        selection_context = {"request": task["request"], "capabilities": capabilities,
                             "plugin_support": support, "known_visual_requirements": sorted(VISUAL_CAPABILITIES),
                             "visual_limits": plugin_limits, "known_visual_features": FLAG_KEYS,
                             "render_strategy": task.get("render_strategy", "auto"), **deepcopy(intent)}
        def selection_problem(reply, choice):
            nonlocal required, matching, preferences
            requirements = reply.get("required_capabilities", [])
            if intent:
                required = frozenset(key for row in intent["non_negotiable_visual_events"]
                                     for key in row.get("required_capabilities", ()))
            else:
                if (not isinstance(requirements, list)
                        or any(not isinstance(key, str) or key not in VISUAL_CAPABILITIES for key in requirements)):
                    return "required_capabilities must be a list of known_visual_requirements."
                required = frozenset(requirements)
            features = reply.get("required_visual_features", [])
            if not isinstance(features, list) or any(not isinstance(key, str) or key not in FLAG_KEYS for key in features):
                return "required_visual_features must be a list of known_visual_features."
            preferences = frozenset(features)
            matching = registry.compatible_plugins(required, eligible)
            if required and not matching:
                if not intent:
                    raise CapabilityGap(required, {key: support[key] for key in sorted(eligible)})
                # Each frozen event already has an eligible renderer. Allow a split across plugins.
                matching = set(eligible)
            if choice in eligible:
                check_visual_intent_capabilities(intent, {choice: manifest[choice]})
            if required and choice not in {"observation_then_mechanism", None} and choice not in matching:
                return "Required capabilities need one of these plugins: " + ", ".join(sorted(matching))
            if (selection_context["render_strategy"] != "natural_motion"
                    and choice in ("natural_motion", "observation_then_mechanism")
                    and reply.get("explicit_external_macro_observation") is not True):
                return "That route requires explicit_external_macro_observation=true."
            return None

        primary = choose_enum(
            ask, "lesson_archetype",
            "Return JSON with archetype, explicit_external_macro_observation (boolean), reason, and "
            "required_capabilities (array drawn from known_visual_requirements) and required_visual_features (array drawn from known_visual_features). "
            "Use required_capabilities for essential topology. Use required_visual_features only for optional styling, "
            "including directional arrows in a physical scene. Compare styling only among plugins that already express the mechanism. "
            "Use directed_relation only for an abstract graph of discrete nodes linked by directed arrows (flow_chain). "
            "Never require directed_relation solely for successive steps on a continuous track or in transport or gating. "
            "Use independent_stage_control when stages of a mechanism must be timed separately. "
            "Use contact_transfer for actual attachment, release and deposition between distinct subjects. "
            "An opening within a continuous track requires continuous_track and local_opening. "
            "New paths that grow along existing source paths require continuous_track and template_guided_growth "
            "even when the requested lesson contains several successive phases. "
            "When non_negotiable_visual_events are supplied, inherit their hard capabilities without adding new ones. "
            "Use an empty array for no additional mechanism requirements. Infer the list even when no plugin "
            "matches it. Do not replace mechanism requirements with a generic external observation. "
            "Use JSON null for several compiled plugins. Set the flag true only for a requested naked-eye external "
            "observation. Microscopic surface cells and apertures and internal mechanisms require compiled diagrams. "
            "Choose observation_then_mechanism only for a requested external observation followed by an internal explanation.",
            selection_context, "archetype", [*capabilities, "observation_then_mechanism", None],
            selection_problem, compiled_only={"natural_motion", "observation_then_mechanism"},
        )
        mixed_observation=primary=="observation_then_mechanism"
        if mixed_observation:
            if "scene_max_duration" not in task:
                ceiling=max(ceiling,11)
                timing["max_scene_duration"]=ceiling
            primary=None
        if primary is not None and primary not in manifest:
            raise ValueError("Unknown primary lesson archetype")
        strategy=task.get("render_strategy","auto")
        if strategy=="natural_motion":
            primary="natural_motion"
            mixed_observation=False
        elif strategy=="grounded_schematic" and primary in (None,"natural_motion"):
            primary=None
            mixed_observation=False
            prompt+=" Use a registered schematic plugin with a 2D textbook cross-section."
        if primary=="natural_motion":
            timing["max_generative_scenes"]={n:min(n,limits["wan_i2v_limit"]-1,limits["wan_t2i_limit"]) for n in allowed_counts}
    auto_route=task.get("render_strategy","auto")=="auto" and task.get("engine")=="v6"
    if fastpath:
        if primary:
            chosen = {primary: manifest[primary]}
        else:
            ranked = sorted(matching & compiled_names,
                            key=lambda key: (-sum(plugin_limits[key][flag] for flag in preferences), key))
            chosen = {key: manifest[key] for key in ranked}
            if mixed_observation:
                chosen["natural_motion"] = manifest["natural_motion"]
        if not chosen or (mixed_observation and len(chosen) == 1):
            raise CapabilityGap(required, support)
        selected_route = "observation_then_mechanism" if mixed_observation else primary or "compiled_plugins"
        plugin_context = {"selected_route": selected_route,
                          "capability_manifest": {k:v["summary"] for k,v in chosen.items()},
                          "required_capabilities": sorted(required)}
        prompt = PLUGIN_PLAN_PROMPT
    else:
        prompt = _legacy_plan_prompt(manifest) + VISUAL_LIMITS_RULES + prompt
        if auto_route:
            prompt += "\n" + AUTO_TEACHING_ROUTE
    check_visual_intent_capabilities(intent, chosen if fastpath else manifest)
    if preflight_only:
        return {"status": "VISUAL_INTENT_FEASIBLE", **deepcopy(intent),
                "eligible_plugins": sorted(chosen if fastpath else manifest)}
    if intent:
        prompt += (" Show each non_negotiable_visual_events item as a visible object or event. "
                   "Only omit genuinely auxiliary details. Do not move a required visual into captions or labels.")
    feedback, last_valid_proposal, last_invalid_proposal, previous_hash = None, None, None, None
    scoped = []
    semantic_feedback = None
    structure_retries = semantic_reviews = attempt = 0
    max_structure_retries, max_semantic_reviews, max_calls = 3, 3, 7
    if task.get("budget", 45) > 45:
        max_calls, max_structure_retries, max_semantic_reviews = 18, 8, 5
    while attempt + semantic_reviews + 2 <= max_calls:
        attempt += 1
        context = {"task": task, "facts": facts, "timing": timing, "feedback": feedback,
                   "visible_measurement_capabilities": VISIBLE_CAPABILITIES,
                   "visual_limits": {key: plugin_limits[key] for key in chosen} if fastpath else plugin_limits,
                   **deepcopy(intent)}
        if fastpath:
            context.pop("visible_measurement_capabilities")
            context.update(plugin_context)
        if event_references:
            context["verified_source_events"] = [{k: r[k] for k in ("claim_id", "event", "seconds", "source")}
                                                 for r in event_references]
        if morphology_reference:
            context["visual_morphology_reference"] = morphology_reference
        baseline = last_valid_proposal if last_valid_proposal is not None else last_invalid_proposal
        if feedback and relation_targets(feedback.get("errors", []), last_invalid_proposal):
            baseline = last_invalid_proposal
        if baseline is not None:
            context["previous_proposal"] = baseline
        targets = _label_repair_targets(baseline, feedback.get("errors", [])) if feedback and baseline is last_invalid_proposal and baseline is not None else []
        state_targets = relation_targets(feedback.get("errors", []), baseline) if feedback else []
        joint_scope = causal_state_scope(feedback.get("errors", [])) if feedback else []
        if feedback and feedback.get("duplicate_state_repair") and state_targets:
            joint_scope = sorted({(target["scene_id"], field) for target in state_targets
                                  for field in ("observable_contract.entity_states", "observable_contract.causal_links",
                                                "observable_contract.transition", "observable_contract.initial_state",
                                                "observable_contract.end_state", "observable_contract.visible_action",
                                                "design", "states", "captions")})
        if joint_scope and last_invalid_proposal:
            source = last_invalid_proposal
            timelines = {}
            for i, shot in enumerate(source["scenes"], 1):
                sid = f"scene_{i:02}"
                if not any(target == sid for target, field in joint_scope):
                    continue
                rows = shot["observable_contract"].get("entity_states", {})
                prior = source["scenes"][i-2]["observable_contract"] if i > 1 else {}
                prior_rows = prior.get("entity_states", {})
                rows = rows if isinstance(rows, dict) else {}
                prior_rows = prior_rows if isinstance(prior_rows, dict) else {}
                timelines[sid] = [{"entity": key, "opening_cause_only": row.get("opening"),
                                   "prior_ending": prior_rows.get(key, {}).get("end"),
                                   "events_eligible_as_effects": row.get("events", [])}
                                  for key, row in rows.items()
                                  if isinstance(row, dict) and row.get("visible", True)]
            mapping = {"scenes": [{"scene_id": f"scene_{i:02}"} for i in range(1, len(source["scenes"])+1)]}
            reply = ask("scene_plan_causal_repair",
                        "Return {edits:[{scene_id,field,value}]}. Correct only the listed fields. Supply only fields requiring changes, each as a complete replacement. Inherit prior ending poses. For each separately narrated causal step identify its "
                        "actual visible cause and a later distinct response grounded in its frozen claim. "
                        "An effect must occur in events, not merely match an opening or end pose. Do not reset the inherited opening to replay a transition. When the previous shot already established the outcome, depict the continuing activity and its observable consequences. For a continuing condition remove links to prior-shot onsets and synchronize visible_action, captions, states and design to the current shot. Preserve all claims and depict their consequences. For ordinary continuity omit the transition edit entirely. For an actual replay supply transition={kind:replay,allowed_change:string,cue:string}, with a visible cue. For held conditions and recaps, keep the state visible without inventing a new onset. A continuing motion can have a distinct later position if supported by the shot. Preserve unrelated states and prose. Do not drop a required mechanism.",
                        {"previous_proposal": source, "facts": facts, "errors": feedback["errors"],
                         "allowed_fields": joint_scope, "visible_endpoints_by_scene": timelines,
                         "pending_review": semantic_feedback})
            try:
                proposal = apply_plan_patch(source, mapping, joint_scope, reply)
            except ValueError as error:
                if event:
                    event("scene_plan_causal_repair", "REJECTED", {"reason": str(error)})
                proposal = ask("scene_plan", prompt, context | {"patch_error": str(error)})
        elif state_targets:
            repair_context = {"task": task, "pending_semantic_feedback": semantic_feedback,
                              "previous_proposal": baseline, "targets": state_targets,
                              "claims": facts["claims"], "attempt": attempt}
            repair_prompt = (
                "Return repairs:[{scene_id,entity_id,state:{opening,end,visible,events:[{at_frac,to_state,claim_id}]}}]. "
                "Use the request and the previous and following shots to identify whether this shot shows "
                "an onset, continuing condition, or explicitly cued replay. Copy each current_state and correct "
                "the transition. Check its direction against every affected caption, timed state and claim. "
                "On the same repair row provide dependent states and captions as complete arrays, and "
                "initial_state, visible_action, end_state, design or causal_links when they need updating. "
                "Supply shared fields once per scene. Preserve captions and poses unrelated to the correction. "
                "For an intentional reset, include time_jump=true and a visible cue in initial_state."
            )
            for correction in range(2):
                reply = ask("scene_plan_relation_repair", repair_prompt, repair_context)
                try:
                    proposal = apply_relation_repair(baseline, state_targets, reply)
                except ValueError as error:
                    if event:
                        event("scene_plan_relation_repair", "INVALID_FORMAT", {"reason": str(error), "attempt": attempt})
                    if attempt + semantic_reviews + 2 > max_calls:
                        raise
                    attempt += 1
                    if correction:
                        # Local edits can conflict on fields shared by several entities.
                        # Replan from the unchanged baseline and run normal validation.
                        proposal = ask("scene_plan", prompt, context | {"patch_error": str(error)})
                        break
                    repair_context = repair_context | {"format_error": str(error), "previous_reply": reply}
                else:
                    if event:
                        event("scene_plan_relation_repair", "APPLIED", {"attempt": attempt, "changes": [
                            {"scene_id": target["scene_id"], "entity_id": target["entity_id"],
                             "before": target["current_state"],
                             "after": proposal["scenes"][int(target["scene_id"][6:])-1]["observable_contract"]
                                      ["entity_states"][target["entity_id"]]} for target in state_targets]})
                    break
        elif targets:
            reply = ask("scene_plan_label_repair",
                        'Return {"labels":[string]} in target order. Write concise condition labels of 1–48 '
                        'characters (aim for 30), preserving the relevant state, direction and qualifier. '
                        'Use the supplied old labels. Use just the name of the condition (2–5 words). Its mechanism is already in visual_state.',
                        {"task": task, "targets": targets, "attempt": attempt})
            proposal = _apply_label_repairs(baseline, targets, reply)
        elif scoped and feedback and feedback.get("kind") == "semantic":
            reply = ask("scene_plan_local_repair",
                        "Return {edits:[{scene_id,field,value}]}. Replace only necessary authorized fields. "
                        "For arrays supply the entire corrected field. Verify adjacent opening and end states "
                        "and caption tense. Bind causal links to visible entity_states in the same scene. Use the exact opening or a unique timed event for the cause and a later timed event for the effect. If a required endpoint is hidden or missing, revise its timeline together with the link and preserve continuity. Do not emit a timed change to an already-held opening state. Trace each proposed pair to exactly one visible timestamp and check that the effect follows the cause. When changing presentation, reconcile every reference to the old composition in design, opening, action, ending, timed states and captions in the same edit. Preserve unrelated content and all frozen facts.",
                        context | {"reviewed_plan": storyboard, "allowed_fields": scoped})
            try:
                proposal = apply_plan_patch(last_valid_proposal, storyboard, scoped, reply)
            except ValueError as error:
                if event:
                    event("scene_plan_local_repair", "REJECTED", {"reason": str(error)})
                scoped = []
                continue
            if event:
                event("scene_plan_local_repair", "APPLIED", {"before": digest(last_valid_proposal),
                      "after": digest(proposal), "edits": reply["edits"]})
        elif feedback and (fields := structure_scope(feedback.get("errors", []), last_invalid_proposal)):
            source = last_invalid_proposal
            mapping = {"scenes": [{"scene_id": f"scene_{i:02}"} for i in range(1, len(source["scenes"]) + 1)]}
            reply = ask("scene_plan_structure_repair", prompt + """
For this revision return {edits:[{scene_id,field,value}]} or {replan_reason:string}.
Resolve all supplied findings together on previous_proposal. Each edit replaces one complete allowed
field. Preserve correct content. If another field or the shot sequence must change to keep the lesson
coherent, explain the dependency in replan_reason.""",
                        context | {"previous_proposal": source, "allowed_fields": fields})
            try:
                proposal = apply_plan_patch(source, mapping, fields, reply)
            except ValueError as error:
                reason = reply.get("replan_reason") if isinstance(reply, dict) else None
                proposal = ask("scene_plan", prompt, context | {"previous_proposal": source,
                                                               "replan_reason": reason or str(error)})
            else:
                if event:
                    event("scene_plan_structure_repair", "APPLIED", {"attempt": attempt, "edits": reply["edits"]})
        else:
            proposal = ask("scene_plan", prompt, context)
        normalized, normalizations = _normalize_plan(proposal, duration_range or (task["duration"], task["duration"]), ceiling)
        proposal_hash = digest(normalized)
        if normalizations and event:
            event("scene_plan", "NORMALIZED", {"attempt": attempt, "normalizations": normalizations})
        try:
            storyboard = _validate_normalized_plan(normalized, normalizations, facts, task["duration"],
                                                  task["backend"], ceiling, require_mixed=require_mixed, budget_config=limits,
                                                  duration_range=duration_range)
            if fastpath:
                unknown = [dict(scene_id=shot["scene_id"],field="archetype",got=shot.get("archetype"),
                                expected=f"one of {sorted(chosen)}")
                           for shot in storyboard["scenes"] if shot.get("archetype") not in chosen]
                if unknown:
                    raise PlanStructureError(unknown)
                validate_teaching_route(storyboard["scenes"],primary,mixed_observation)
            if auto_route:
                for left,right in zip(storyboard["scenes"],storyboard["scenes"][1:]):
                    if left["modality_route"]!=right["modality_route"]:
                        transition=right["observable_contract"].get("transition") or {}
                        if transition.get("kind")!="view_change" or transition_problem(transition):
                            raise PlanStructureError([dict(scene_id=right["scene_id"],field="observable_contract.transition",
                                got=transition,expected="view_change with allowed_change and visible cue at the modality cut")])
            if primary and (primary=="natural_motion" or all(s["modality_route"]==DIAGRAM for s in storyboard["scenes"])):
                mismatch = [s for s in storyboard["scenes"] if s.get("archetype") != primary]
                if mismatch:
                    raise PlanStructureError([{"scene_id":s["scene_id"],"field":"archetype","got":s.get("archetype"),"expected":primary} for s in mismatch])
        except PlanStructureError as error:
            if causal_state_scope(error.errors):
                max_structure_retries = max(max_structure_retries, 5)
                max_calls = max(max_calls, 10)
            if any(e["field"] == "observable_contract.relations" for e in error.errors):
                max_structure_retries = max(max_structure_retries, 4)
            if semantic_feedback and not state_targets and all(e.get("entity_id") for e in error.errors):
                max_calls = max(max_calls, 12)
            feedback = {"kind": "structure", "scene_id": error.scene_id, "field": error.field,
                        "message": str(error), "errors": error.errors}
            if last_valid_proposal is not None:
                feedback["prior_semantic_feedback"] = semantic_feedback
                feedback["instruction"] = (
                    "Use the last structurally valid previous_proposal as the revision baseline. "
                    "Preserve its verified structure and address the pending semantic feedback. For a recap returning to an earlier time, explicitly declare time_jump=true in observable_contract and show the time reset in the scene."
                )
            quota_error = next((row for row in error.errors if row["field"] == "max_generative_scenes"), None)
            if quota_error:
                limit = 0 if task["backend"] == "manim" else compute_max_generative_scenes(
                    limits, len(normalized["scenes"]))
                feedback["instruction"] = (
                    (feedback.get("instruction", "") + " ").lstrip()
                    + f"Use at most {limit} generated shots. Merge closely coupled same-phase mechanisms "
                    "for the same subject and keep scientifically faithful abstract mechanisms in diagrams."
                )
            if proposal_hash == previous_hash:
                feedback["duplicate_state_repair"] = bool(state_targets)
                feedback["instruction"] = (
                    (feedback.get("instruction", "") + " ").lstrip()
                    + "Previous retry produced an identical proposal without changing the invalid fields; "
                    "you MUST directly modify each listed field to satisfy the exact expected range."
                )
                if event:
                    event("scene_plan", "DUPLICATE_PROPOSAL", {"attempt": attempt, "sha256": proposal_hash})
            if event:
                event("scene_plan", "REJECTED", {"attempt": attempt, **feedback})
            if (structure_retries >= max_structure_retries and not relation_targets(error.errors, normalized)) or attempt + semantic_reviews + 2 > max_calls:
                raise
            structure_retries += 1
            if isinstance(proposal, dict) and proposal:
                last_invalid_proposal = normalized
            previous_hash = proposal_hash
            continue

        # A validated revision closes its structural repair cycle. A subsequent
        # semantic edit may introduce a new defect with a different baseline.
        structure_retries = 0
        last_valid_proposal = normalized
        previous_hash = proposal_hash
        semantic_reviews += 1
        audit_task = {key: task[key] for key in ("request", "duration", "audience", "language",
                                                "backend", "require_mixed") if key in task}
        audit_task["scene_max_duration"] = ceiling
        if duration_range is not None:
            audit_task["duration_range"] = duration_range
        current = sum(scene["modality_route"] == GENERATIVE for scene in storyboard["scenes"])
        maximum = storyboard["max_generative_scenes"]
        quota = {"current_generative_scenes": current, "max_generative_scenes": maximum,
                 "remaining_generative_slots": max(0, maximum - current)}
        audit_context = {"mixed_observation":mixed_observation, "capability_manifest":manifest, "task": audit_task, "fact_sheet": facts, "current_proposal": storyboard, **quota}
        audit_context["visual_limits"] = {s["archetype"]: plugin_limits[s["archetype"]]
                                          for s in storyboard["scenes"] if s.get("archetype") in plugin_limits}
        if primary:
            audit_context["primary_archetype"] = primary
        if morphology_reference:
            audit_context["visual_morphology_reference"] = morphology_reference
        audit_context.update(deepcopy(intent))
        if fastpath:
            audit_context.update(plugin_context)
            fidelity = ("\nIndependently require visible coverage of each non_negotiable_visual_events item. "
                        "Treat title, labels and captions without a corresponding object or action as a blocking omission."
                        if intent else "")
            raw_audit = ask("scene_plan_review", PLUGIN_AUDIT_PROMPT + fidelity, audit_context)
        else:
            raw_audit = ask("scene_plan_review", PLAN_AUDIT + VISUAL_LIMITS_RULES + (AUTO_TEACHING_ROUTE if auto_route else "") + "\nCheck each shot against the request spans in fact_sheet.lesson_scope. Check that any depicted onset was requested and the final outcome stays within the endpoint.\n" + SPECIMEN_GUIDANCE + "\n" + VISIBLE_CAPABILITIES + "\nThe continuity_from_scene_id field is a generated-video input frame pointer. An adjacent diagram inherits subject states via entity_states. Evaluate diagram cuts using the prior ending and next opening only. A null generated-video pointer on diagrams is required. When blockers can be fixed locally, include repair_targets:[{issue:1-based blocker index,scene_id,field}] covering each blocker. Choose field exclusively from " + ", ".join(sorted(FIELDS | {"observable_contract." + k for k in CONTRACT})) + ". Only cite frozen claims. Include each dependent field that needs correction. For global replanning omit targets.\nReject unsupported allowed_projection exceptions. Use renderer_evidence when present. Relative width is measured directly on rendered pixels for either backend; it does not require compiler-bound contours.  If a diagram depends on visible branch entry or a shared interface that fits the visible_relations schema, require its declaration; do not accept a visual claim with no measurable relation. A required contact or separation measurement needs compiler-bound contours; flag a conflicting freeform or generated route. Distinguish required scientific relationships from an arbitrary drafting choice. The subject must be recognizable from its identifying landmarks without reading the labels. Flag a route mismatch that prevents the stated teaching goal; request a feasible representation or split complementary goals across shots while retaining every fact. For separately narrated cause and effect, compare causal_links with the claims, captions and actual entity-state times. Flag missing drivers or omitted links for causal steps that need to be visibly distinguished. Evaluate whether recognizable geometry or measurable precision is the teaching objective; require a feasible renderer and explicit route reason." + "\n" + DIAGRAM_CAPABILITIES + "\nCheck declared presentation against required visible spatial relations and simultaneous comparisons. Reject a sequential substitute for an essential simultaneous comparison. Compare each entity opening, timed change and end to the prose initial_state, visible_action and end_state in the same shot. Reject contradictory requirements for the same contour or gate, including a static state paired with an approach, opening or release." + "\n" + MODALITY_BUDGET_GUIDANCE + SCIENCE_RULES, audit_context)
        audit = _grade_plan_audit(raw_audit)
        conflicts = renderer_measurement_conflicts(storyboard)
        if conflicts:
            audit["decision"] = "REVISE"
            audit["blocker_issues"].extend(conflicts)
        limit_blockers = visual_limit_blockers(storyboard, plugin_limits)
        limit_blockers.extend(storyboard_visual_intent_blockers(storyboard, intent, manifest))
        if limit_blockers:
            audit["decision"] = "REVISE"
            audit["blocker_issues"].extend(limit_blockers)
        if event:
            event("scene_plan_review", audit["decision"], {"attempt": attempt, "semantic_review_round": semantic_reviews, **quota, **audit})
        if audit["decision"] == "PASS":
            if any(c.get("support") for c in facts["claims"]):
                attach_evidence_questions(storyboard, facts, ask, event)
            return storyboard | {"review": audit} | ({"visual_intent": deepcopy(intent)} if intent else {})
        scoped = [] if limit_blockers else repair_scope(raw_audit, storyboard)
        if conflicts and not limit_blockers and (scoped or not raw_audit.get("blocker_issues")):
            for conflict in conflicts:
                sid = conflict.split(":", 1)[0]
                scoped.extend((sid, field) for field in ("observable_contract.relations",
                              "observable_contract.presentation", "modality_route", "route_reason"))
            scoped = sorted(set(scoped))
        issues = audit["blocker_issues"]
        feedback = {"kind": "semantic", "issues": issues, "decision": audit["decision"], **quota}
        if quota["remaining_generative_slots"] == 0:
            feedback["instruction"] = (
                f"Current generative quota is FULL ({current}/{maximum}). If the review calls for more "
                "generated coverage, you MUST merge closely coupled same-phase mechanisms for the same "
                "subject into one existing GENERATIVE_VISUAL scene. Preserve all core mechanisms and "
                "keep total GENERATIVE_VISUAL <= max_generative_scenes. Keep scientifically faithful "
                "abstract mechanisms in PROGRAMMATIC_DIAGRAM when appropriate."
            )
        if event:
            event("scene_plan", "REJECTED", {"attempt": attempt, **feedback})
        semantic_feedback = feedback
        # Structural retries may consume the nominal plan budget before the first
        # scientific review. Reserve a correction and a second independent check.
        if semantic_reviews == 1:
            max_calls = max(max_calls, attempt + semantic_reviews + 3)
        if semantic_reviews >= max_semantic_reviews or attempt + semantic_reviews + 2 > max_calls:
            raise ValueError("Independent storyboard audit: " + str(issues))
    raise ValueError("Storyboard planning exhausted its call budget")
