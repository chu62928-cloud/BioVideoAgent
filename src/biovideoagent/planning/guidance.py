"""Planning instructions and shot constraints."""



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


MODALITY_BUDGET_GUIDANCE = """Honor max_generative_scenes for the selected scene count.
Use current_generative_scenes and remaining_generative_slots as authoritative.
If the quota is full, do not block an abstract diagram merely to request more
generation. Fit required macro actions within the cap by merging only adjacent
same-subject, same-phase actions that form one continuous movement. Keep all
microscopic mechanisms in PROGRAMMATIC_DIAGRAM regardless of free slots."""


AUTO_TEACHING_ROUTE = """For a goal that asks for both a visible phenomenon and its internal cause,
choose observation_then_mechanism. A visible change within a microscopic or internal structure alone is a diagram goal. A natural observation requires a separately requested external phenomenon visible in its environmental context. Start with one 4-5 second contextual natural_motion observation,
then use one or two registered diagrams to explain the causal mechanism. For a purely internal
mechanism use deterministic diagrams throughout. Choose a natural-only lesson only when the goal
is solely an external observation. For each change of modality or biological scale, declare
observable_contract.transition with kind=view_change, the specific allowed change and a brief cue
visible at the cut. Show the same biological condition across the change of representation."""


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
