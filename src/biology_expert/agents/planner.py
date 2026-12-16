"""Plan a lesson and recover its storyboard from verified evidence."""
from copy import deepcopy

from ..planning.audit import (
    _grade_plan_audit,
    renderer_measurement_conflicts,
    validate_teaching_route,
)
from ..planning.constraints import PlanStructureError
from ..planning.guidance import (
    AUTO_TEACHING_ROUTE,
    CAUSAL_SEQUENCE,
    DIAGRAM,
    DIAGRAM_CLARITY,
    DIAGRAM_LABEL_POLICY,
    GENERATIVE,
    MICROSCOPIC_STRUCTURE,
    MIN_SCENE_DURATION,
    MODALITY_BUDGET_GUIDANCE,
    PLAN_AUDIT,
    PLUGIN_AUDIT_PROMPT,
    PLUGIN_PLAN_PROMPT,
    PRESERVE_GENERATIVE,
    REGISTERED_SCOPE,
    ROUTING_TAXONOMY,
    SCALE_SEPARATION,
    SCENE_COUNTS,
    SCIENCE_RULES,
    SLOT_ALLOCATION,
    VISUAL_LIMITS_RULES,
)
from ..planning.structured_decision import choose_enum

# Compatibility exports for consumers of the original planner module.
from ..planning.style import MACRO as MACRO
from ..planning.style import MICRO as MICRO
from ..planning.style import scene_context as scene_context
from ..planning.validation import (
    _apply_label_repairs,
    _duration_range,
    _label_repair_targets,
    _normalize_plan,
    _validate_normalized_plan,
    _wan_limits,
    compute_max_generative_scenes,
)
from ..planning.validation import validate_plan as validate_plan
from ..planning.visual_limits import (
    CapabilityGap,
    check_visual_intent_capabilities,
    storyboard_visual_intent_blockers,
    visual_limit_blockers,
)
from ..rendering.diagram_ir import DIAGRAM_CAPABILITIES
from ..retrieval.scene_evidence import attach_evidence_questions
from ..review.scene_relations import (
    RELATION_PROMPT,
    SPECIMEN_GUIDANCE,
    apply_relation_repair,
    relation_targets,
)
from ..review.visible_relations import CAPABILITIES as VISIBLE_CAPABILITIES
from ..state import digest
from ..workflows.plan_patch import (
    CONTRACT,
    FIELDS,
    apply_plan_patch,
    causal_state_scope,
    repair_scope,
    structure_scope,
)
from ..workflows.video_continuity import transition_problem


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


def plan(task, facts, ask, event=None, *, morphology_reference=(), event_references=(),
         visual_intent=None, preflight_only=False):
    from ..harness.archetypes import VISUAL_CAPABILITIES, ArchetypeRegistry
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
    reviewed_plan = None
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
        elif scoped and reviewed_plan is not None and feedback and feedback.get("kind") == "semantic":
            reply = ask("scene_plan_local_repair",
                        "Return {edits:[{scene_id,field,value}]}. Replace only necessary authorized fields. "
                        "For arrays supply the entire corrected field. Verify adjacent opening and end states "
                        "and caption tense. Bind causal links to visible entity_states in the same scene. Use the exact opening or a unique timed event for the cause and a later timed event for the effect. If a required endpoint is hidden or missing, revise its timeline together with the link and preserve continuity. Do not emit a timed change to an already-held opening state. Trace each proposed pair to exactly one visible timestamp and check that the effect follows the cause. When changing presentation, reconcile every reference to the old composition in design, opening, action, ending, timed states and captions in the same edit. Preserve unrelated content and all frozen facts.",
                        context | {"reviewed_plan": reviewed_plan, "allowed_fields": scoped})
            try:
                proposal = apply_plan_patch(last_valid_proposal, reviewed_plan, scoped, reply)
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
        reviewed_plan = storyboard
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
