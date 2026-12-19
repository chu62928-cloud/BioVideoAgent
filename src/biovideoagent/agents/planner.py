"""Plan a lesson and recover its storyboard from verified evidence."""
from copy import deepcopy

from ..planning.audit import (
    _grade_plan_audit,
    renderer_measurement_conflicts,
    validate_teaching_route,
)
from ..planning.constraints import PlanStructureError
from ..planning.guidance import (
    CAUSAL_SEQUENCE,
    DIAGRAM,
    PRESERVE_GENERATIVE,
    SLOT_ALLOCATION,
    GENERATIVE,
    MIN_SCENE_DURATION,
    MODALITY_BUDGET_GUIDANCE,
    PLUGIN_AUDIT_PROMPT,
    PLUGIN_PLAN_PROMPT,
    PLAN_RULES,
    ROUTING_TAXONOMY,
    SCALE_SEPARATION,
    SCENE_COUNTS,
    TRANSPORT_GUIDANCE,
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
from ..retrieval.scene_evidence import attach_evidence_questions
from ..review.scene_relations import (
    apply_relation_repair,
    relation_targets,
)
from ..state import digest
from ..workflows.plan_patch import (
    apply_plan_patch,
    causal_state_scope,
    repair_scope,
    structure_scope,
)
from ..workflows.video_continuity import transition_problem


class Planner:
    """Build or resume a storyboard bound to the current facts and visual evidence."""

    def __init__(self, ask, event, *, registry=None):
        self.registry = registry
        self.ask = ask
        self.event = event

    def run(self, root, task, facts, intent, blueprint):
        from ..retrieval.event_references import attach_events, verified_events
        from ..workflows.artifacts import load, save

        evidence = verified_events(root, facts)
        storyboard_path = root / "storyboard.json"
        storyboard = load(storyboard_path)
        if storyboard is None or storyboard.get("visual_intent") != intent:
            storyboard = plan(task, facts, self.ask, self.event, visual_intent=intent, registry=self.registry,
                              review_root=root,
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


def _select_plugins(task, registry, intent, timing, ask):
    """Limit the planning context to renderers allowed by user intent and quotas."""
    from ..harness.archetypes import VISUAL_CAPABILITIES
    from ..harness.visual_limits import FLAG_KEYS
    manifest = registry.capability_manifest()
    compiled_names = registry.compiled_plugins()
    strategy = task.get("render_strategy", "auto")
    limits = timing["wan_budget"]
    ceiling = timing["max_scene_duration"]
    counts = timing["allowed_scene_counts"]
    natural_caps = {n: max(0, min(n, limits["wan_i2v_limit"] - 1, limits["wan_t2i_limit"])) for n in counts}
    low, high = timing.get("duration_range", (timing["total_duration"],) * 2)
    natural_counts = [n for n in counts if natural_caps[n] == n and MIN_SCENE_DURATION[GENERATIVE] * n <= high]
    # Reserve the opening observation before assigning the remaining time to diagrams.
    diagram_ceiling = ceiling if "scene_max_duration" in task else 11
    observation_counts = [n for n in SCENE_COUNTS if n >= 2 and compute_max_generative_scenes(limits, n)
                          and 4 + MIN_SCENE_DURATION[DIAGRAM] * (n - 1) <= high
                          and low <= 5 + diagram_ceiling * (n - 1)]
    primary = None
    mixed_observation = False
    required = frozenset()
    if task.get("require_mixed"):
        chosen = manifest
        selected_route = "mixed"
    else:
        eligible = set(compiled_names)
        if strategy == "natural_motion":
            if not natural_counts:
                raise ValueError("Insufficient generation budget for natural motion and one retry")
            eligible = {"natural_motion"}
        elif task["backend"] == "auto" and strategy == "auto" and (natural_counts or observation_counts):
            eligible = registry.plugin_names()
        capabilities = {k: manifest[k]["summary"] for k in sorted(eligible)}
        support = {k: manifest[k]["capabilities"] for k in capabilities}
        plugin_limits = {k: manifest[k]["visual_limits"] for k in capabilities}
        choices = [key for key in capabilities if key != "natural_motion" or natural_counts]
        if "natural_motion" in eligible and observation_counts and strategy == "auto":
            choices.append("observation_then_mechanism")
        if eligible & compiled_names:
            choices.append(None)
        check_visual_intent_capabilities(intent, {name: manifest[name] for name in sorted(eligible)})
        preferences = frozenset()
        matching = set(eligible)
        selection_context = {"request": task["request"], "capabilities": capabilities,
                             "plugin_support": support, "known_visual_requirements": sorted(VISUAL_CAPABILITIES),
                             "visual_limits": plugin_limits, "known_visual_features": FLAG_KEYS,
                             "render_strategy": strategy, **deepcopy(intent)}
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
            selection_context, "archetype", choices,
            selection_problem, compiled_only={"natural_motion", "observation_then_mechanism"},
        )
        mixed_observation = primary == "observation_then_mechanism"
        if mixed_observation:
            timing["max_scene_duration"] = diagram_ceiling
            timing["allowed_scene_counts"] = observation_counts
            timing["max_generative_scenes"] = dict.fromkeys(observation_counts, 1)
            primary = None
        if primary == "natural_motion":
            timing["max_generative_scenes"] = {n: n for n in natural_counts}
            timing["allowed_scene_counts"] = natural_counts
        elif not mixed_observation:
            timing["max_generative_scenes"] = dict.fromkeys(counts, 0)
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
    check_visual_intent_capabilities(intent, chosen)
    context = {"selected_route": selected_route,
               "capability_manifest": {k: v["summary"] for k, v in chosen.items()},
               "required_capabilities": sorted(required)}
    return chosen, context, primary, mixed_observation


def plan(task, facts, ask, event=None, *, morphology_reference=(), event_references=(),
         visual_intent=None, preflight_only=False, registry=None, review_root=None):
    """Build a draft or, when given a run directory, a verified production plan.

    Planner.run always supplies the directory for the evidence audit and its cache.
    Capability preflight returns before drafting or reviewing a storyboard.
    """
    from ..harness.archetypes import ArchetypeRegistry
    from ..workflows.task import validate_route
    validate_route(task)
    intent = visual_intent or {}
    registry = registry or ArchetypeRegistry()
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
    chosen, plugin_context, primary, mixed_observation = _select_plugins(task, registry, intent, timing, ask)
    plugin_limits = {name: row["visual_limits"] for name, row in chosen.items()}
    ceiling = timing["max_scene_duration"]
    auto_route = task.get("render_strategy", "auto") == "auto"
    extra_rules = ""
    audit_prompt = PLUGIN_AUDIT_PROMPT
    if primary and "selective_transport" in chosen[primary]["capabilities"]:
        extra_rules += "\n" + TRANSPORT_GUIDANCE
        audit_prompt += """
For transport, check source and destination compartments, gradient and net flow when specified.
For PROGRAMMATIC_DIAGRAM keep continuity_from_scene_id null and preserve shared geometry, ordered layers and topology.
Missing required anatomy is a blocker. Require clear observable phase order."""
    if require_mixed:
        guidance = ("\nInclude both natural_motion and compiled diagrams. Declare a view_change at every "
                    "modality cut with allowed_change and a visible cue.\n" +
                    "\n".join((ROUTING_TAXONOMY, SCALE_SEPARATION, MODALITY_BUDGET_GUIDANCE,
                               PRESERVE_GENERATIVE, SLOT_ALLOCATION, CAUSAL_SEQUENCE)))
        extra_rules += guidance
        audit_prompt += guidance + """
Separate microscopic mechanisms from external movement as a mandatory rejection criterion. If a required
action has no dedicated shot or mixes both scales, return
REVISE and direct a split. Check the connected microscopic mechanism chain before its dependent macro outcome.
Reject reversed cause and response. The driver must start before or alongside the response.
Keep precise relationships measurable. Never require their reassignment to generation."""
    if preflight_only:
        return {"status": "VISUAL_INTENT_FEASIBLE", **deepcopy(intent),
                "eligible_plugins": sorted(chosen)}
    if intent:
        extra_rules += (" Show each non_negotiable_visual_events item as a visible object or event. "
                   "Only omit genuinely auxiliary details. Do not move a required visual into captions or labels.")
    contracts = {}
    if review_root is not None:
        from ..planning.sequence import sequence_requests
        contracts = {name: registry.plugins[name].planning_intent for name in chosen
                     if getattr(registry.plugins.get(name), "planning_intent", None)}
        ask = sequence_requests(ask, extra_rules, contracts)
    prompt = PLUGIN_PLAN_PROMPT + extra_rules
    feedback, last_valid_proposal, last_invalid_proposal, previous_hash = None, None, None, None
    reviewed_plan = None
    scoped = []
    semantic_feedback = None
    structure_retries = semantic_reviews = attempt = 0
    max_structure_retries, max_semantic_reviews, max_calls = 3, 3, 7
    if task.get("budget", 45) > 45:
        max_calls, max_structure_retries, max_semantic_reviews = 18, 8, 5
    # The sole evidence patch stays in the current selection and context. It gets
    # one validation pass, never another draft or another plugin-selection call.
    evidence_patch = None
    while evidence_patch is not None or attempt + semantic_reviews + 2 <= max_calls:
        attempt += 1
        context = {"task": task, "facts": facts, "timing": timing, "feedback": feedback,
                   "visual_limits": plugin_limits, **plugin_context, **deepcopy(intent)}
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
        if evidence_patch is not None:
            proposal = evidence_patch
        elif joint_scope and last_invalid_proposal:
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
            reply = ask("scene_plan_structure_repair", PLAN_RULES + extra_rules + """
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
        normalized, normalizations = _normalize_plan(
            proposal, duration_range or (task["duration"], task["duration"]), ceiling,
            compiled_names=registry.compiled_plugins())
        proposal_hash = digest(normalized)
        if normalizations and event:
            event("scene_plan", "NORMALIZED", {"attempt": attempt, "normalizations": normalizations})
        try:
            storyboard = _validate_normalized_plan(normalized, normalizations, facts, task["duration"],
                                                  task["backend"], ceiling, require_mixed=require_mixed, budget_config=limits,
                                                  duration_range=duration_range, registry=registry)
            unknown = [dict(scene_id=shot["scene_id"],field="archetype",got=shot.get("archetype"),
                            expected=f"one of {sorted(chosen)}")
                       for shot in storyboard["scenes"] if shot.get("archetype") not in chosen]
            if unknown:
                raise PlanStructureError(unknown)
            if not require_mixed:
                validate_teaching_route(storyboard["scenes"], primary, mixed_observation)
            if auto_route:
                for left,right in zip(storyboard["scenes"],storyboard["scenes"][1:]):
                    if left["modality_route"]!=right["modality_route"]:
                        transition=right["observable_contract"].get("transition") or {}
                        if transition.get("kind")!="view_change" or transition_problem(transition):
                            raise PlanStructureError([dict(scene_id=right["scene_id"],field="observable_contract.transition",
                                got=transition,expected="view_change with allowed_change and visible cue at the modality cut")])
            storyboard["max_generative_scenes"] = min(
                storyboard["max_generative_scenes"], timing["max_generative_scenes"].get(len(storyboard["scenes"]), 0)
            )
        except PlanStructureError as error:
            if evidence_patch is not None:
                raise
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
                limit = timing["max_generative_scenes"].get(len(normalized["scenes"]), 0)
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
        audit_context = {"mixed_observation":mixed_observation, "task": audit_task, "fact_sheet": facts, "current_proposal": storyboard, **quota}
        audit_context["visual_limits"] = {s["archetype"]: plugin_limits[s["archetype"]]
                                          for s in storyboard["scenes"] if s.get("archetype") in plugin_limits}
        if primary:
            audit_context["primary_archetype"] = primary
        if morphology_reference:
            audit_context["visual_morphology_reference"] = morphology_reference
        if event_references:
            audit_context["verified_source_events"] = context["verified_source_events"]
        audit_context.update(deepcopy(intent))
        audit_context.update(plugin_context)
        fidelity = ("\nIndependently require visible coverage of each non_negotiable_visual_events item. "
                    "Treat title, labels and captions without a corresponding object or action as a blocking omission."
                    if intent else "")
        if contracts:
            from ..planning.feasibility import inspect_board, REVIEW
            checks = inspect_board(storyboard, contracts)
            if event:
                event("render_intent", "CHECKED", {"checks": checks})
            if checks:
                audit_context["plugin_contracts"] = {name: contract.view() for name, contract in contracts.items()}
                audit_context["planning_checks"] = checks
                fidelity += REVIEW
        raw_audit = ask("scene_plan_review", audit_prompt + fidelity, audit_context)
        audit = _grade_plan_audit(raw_audit)
        conflicts = renderer_measurement_conflicts(storyboard, compiled_names=registry.compiled_plugins())
        if conflicts:
            audit["decision"] = "REVISE"
            audit["blocker_issues"].extend(conflicts)
        limit_blockers = visual_limit_blockers(storyboard, plugin_limits)
        limit_blockers.extend(storyboard_visual_intent_blockers(storyboard, intent, chosen))
        if limit_blockers:
            audit["decision"] = "REVISE"
            audit["blocker_issues"].extend(limit_blockers)
        if event:
            event("scene_plan_review", audit["decision"], {"attempt": attempt, "semantic_review_round": semantic_reviews, **quota, **audit})
        if audit["decision"] == "PASS":
            if any(c.get("support") for c in facts["claims"]):
                attach_evidence_questions(storyboard, facts, ask, event)
            if review_root is not None:
                from ..planning.evidence_loop import review_or_repair
                patch = review_or_repair(review_root, task, facts, storyboard, ask, event,
                                         allow_repair=evidence_patch is None)
                if patch is not None:
                    evidence_patch = patch
                    feedback = None
                    continue
            if intent or review_root is not None:
                storyboard["visual_intent"] = deepcopy(intent)
            return storyboard | {"review": audit}
        if evidence_patch is not None:
            raise ValueError(f"Independent storyboard audit after evidence repair: {audit['blocker_issues']}")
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
