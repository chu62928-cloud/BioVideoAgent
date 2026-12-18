"""Compile independent initial-frame and motion specifications."""
import re

from ..planning.style import MACRO, MICRO, infer_visual_scale, locked_layer_palette, scene_context, scope_entity_style_guide
from ..state import digest
from ..workflows.artifacts import load, save

CLEAN_VISUAL = "Realistic scientific studio rendering."
FIELDS = ("entity_morphology", "single_motion_action", "camera_and_lighting",
          "negative_constraints", "no_text_constraint")
NEGATIVE_TEXT = "text, labels, arrows, numbers, watermark"
NEGATED = re.compile(r"\b(no|not|without|avoid|never|don't|cannot|mustn't|forbid|exclude)\b", re.I)


MICRO_STYLE = ("Clean 2D flat vector textbook cross-section diagram, crisp solid outlines, "
               "distinct matte flat fills, dark background")
MICRO_TEXTURE_EXCLUSIONS = (
    "concentric rings", "ripple waves", "glowing halo",
    "3D render", "glossy glass", "translucent gel", "frosted plastic", "glowing neon aura",
    "soap bubble sheen", "photorealistic 3D depth", "dramatic rim lighting", "perspective tilt",
    "lumpy fleshy texture", "dark hollow cavern",
)
EMPTY_INTERIOR = re.compile(r"\b(?:(?:empty|hollow) (?:cellular |cell )?interior|dark hollow cavern)\b", re.I)
DEPTH_STYLE = re.compile(r"\b(?:3D|glass|gel|glossy|translucent|frosted|neon)\b", re.I)
MICRO_GUIDANCE = """Use an orthographic 2D flat vector section with crisp solid contours and
distinct matte flat fills. Preserve visible topology. Where the contract specifies a
filled interior, use a uniform matte pale interior matrix. Preserve open channels
and other declared openings. Apply each locked_layer_palette color to its named
visible layer in outside-to-inside order. In review, a generic circle replacing a
declared noncircular outline, a missing declared layer, flattened color distinctions,
or reflective depth obscuring structure must fail morphology_pass."""
MICRO_ACTION_GUIDANCE = """Describe microscopic transport markers as tiny discrete dots or
particles. Avoid circles, rings or ripples as names for particles. Preserve the
declared shape of actual biological structures."""
WAN_COLOR_GUIDANCE = """Translate the reference palette into accurate natural color names in
every positive and negative generation field. Keep the reference hue and relative
brightness. Do not reproduce literal color codes in generation text."""
NATURAL_CONTEXT = ("Show the movement in its normal living or environmental context, with visible "
                   "attachment and surrounding tissue or habitat. Keep the moving boundaries visible. "
                   "No isolated floating specimen, lettering, arrows or split screen.")
LOCKED_CAMERA = "Static locked camera, no zoom, no pan, no camera movement."
MACRO_FRAMING = ("Full-subject medium-wide eye-level view, subject occupying roughly 60% of frame height, "
                 "entire top apex and bottom base well above the lower edge with generous dark margins on all four sides")
MACRO_EXCLUSIONS = ("camera", "tripod", "photography equipment", "cropped base",
                    "cut off bottom", "tight close-up")
MACRO_TRIGGERS = re.compile(
    r"\b(?:studio\s+(?:camera|rig)|cameras?|dslrs?|tripods?|lens(?:es)?|"
    r"macro|close[- ]?ups?|zoom(?:ed)?[ -]+in)\b", re.I)
MACRO_GUIDANCE = """Use realistic studio rendering of the complete external subject with clean dark margins.
In positive morphology, action and framing omit physical photography equipment nouns
(camera, DSLR, tripod, lens, studio rig) and tight-view terms (macro, close-up, zoomed in).
Describe full-subject medium-wide eye-level framing at roughly 60% of frame height
(55–65%). Keep the top apex completely visible and the bottom base well above the
lower edge, with generous dark margins on all four sides.
A natural physical support in contact with the subject is allowed even if absent
from the style guide. Specify the same support or ground contact in both phases.
Preserve the support geometry, position and contact visible in the approved first
frame throughout motion. Use approved_initial_morphology when present to carry
the same support into the motion specification. Do not introduce or remove it.
Begin the dominant posture change in the first second. It should be clearly
visible by 65–85% of the clip and hold a readable terminal pose in the last frame.
Use a single short affirmative core action sentence, at most 210 characters,
with exclusions in negative_constraints."""


def macroscopic_render(scene):
    return bool(scene and infer_visual_scale(scene, scene.get("entity_style_guide", [])) == MACRO)


def sanitize_macro_prompt(text):
    return " ".join(MACRO_TRIGGERS.sub("", text).split())


def microscopic_render(spec, scene):
    scene = scene or {}
    guide = scope_entity_style_guide(scene, scene.get("entity_style_guide", []))
    if infer_visual_scale(scene, guide) == MICRO:
        return True
    return not scene and infer_visual_scale({"title": spec.get("entity_morphology")}, []) == MICRO


def material_description(text, microscopic):
    if microscopic:
        text = EMPTY_INTERIOR.sub("uniform matte pale interior matrix", text)
        text = " ".join(DEPTH_STYLE.sub("", text).split())
    return text


def positive_fragment(text):
    fragments = re.split(r"[.!?;\n]+", text)
    return ". ".join(f.strip() for f in fragments if f.strip() and not NEGATED.search(f))


def positive_morphology(text):
    """Preserve approved anatomy, including relational clauses with negation."""
    return re.sub(r"(?im)(^|(?<=[.!?])\s+)(?:show|depict|render) only\s+", r"\1", text).strip()


FULL_SUBJECT_FRAMING = """For an external view of a whole organism or organ, frame the full subject
in the central safe area, including every visible tip, apex, moving end and base.
Leave clean dark margins on all four sides. Use a wider view when necessary to
keep the subject and its range of motion clear of the image edges. Apply this
rule to complete external views and preserve explicitly required cutaways."""


def camera_without_backdrop(camera):
    parts = []
    for sentence in re.split(r"[.\n]+", camera):
        if not re.search(r"\b(?:background|backdrop)\b", sentence, re.I):
            parts.append(sentence.strip())
            continue
        before, _, after = re.split(r"(\b(?:background|backdrop)\b)", sentence, maxsplit=1, flags=re.I)
        view = re.split(r"\s+(?:on|against|with|over)\s+", before, maxsplit=1, flags=re.I)
        if len(view) > 1:
            parts.append(view[0].strip(" ,"))
        elif "," in before:
            prefix = before.rsplit(",", 1)[0].strip()
            if re.search(r"\b(?:camera|view|lighting|light|angle|focus|lens|framing|shot)\b", prefix, re.I):
                parts.append(prefix)
        if "," in after:
            parts.append(after.split(",", 1)[1].strip())
    return ". ".join(filter(None, parts))


POSE_STATES = (
    (r"\b(?:upright|erect|straight|horizontal(?:ly)?|unbent|level)\b",
     r"\b(?:droop\w*|sag\w*|bend\w*|bent|tilt\w*|downward|curv\w*)\b"),
    (r"\b(?:closed|sealed|folded)\b", r"\b(?:open(?:ed)?|unfolded|unsealed)\b"),
    (r"\b(?:expanded|inflated|extended)\b", r"\b(?:contracted|deflated|retracted)\b"),
    (r"\b(?:attached|connected|flush)\b", r"\b(?:detached|separated|disconnected)\b"),
)


def opening_prompt_state(scene, spec):
    """Scope a generated description to the frozen initial state before transport."""
    initial = (scene or {}).get("observable_contract", {}).get("initial_state", "")
    if not isinstance(initial, str):
        raise ValueError("The opening state must be a textual scene declaration")
    if not initial.strip():
        if (scene or {}).get("entity_visual_anchor"):
            raise ValueError("An inherited appearance requires a declared opening state")
        return "", dict(spec), []
    conflicts = []
    for first, second in POSE_STATES:
        if bool(re.search(first, initial, re.I)) != bool(re.search(second, initial, re.I)):
            conflicts.append((first, second) if re.search(first, initial, re.I) else (second, first))
    def filter_clauses(text, patterns):
        clauses = [clause.strip(" ,.;") for clause in re.split(r"[;,.](?!\d)|\b(?:but|while)\b", text)]
        kept = []
        for clause in filter(None, clauses):
            if any(re.search(pattern, clause, re.I) for pattern in patterns):
                removed.append(clause)
            else:
                kept.append(clause)
        return ". ".join(kept)
    removed = []
    adjusted = dict(spec)
    if conflicts:
        adjusted["entity_morphology"] = filter_clauses(spec["entity_morphology"], [b for _, b in conflicts])
        adjusted["negative_constraints"] = [part for clause in spec.get("negative_constraints", [])
                                            if (part := filter_clauses(clause, [a for a, _ in conflicts]))]
    return initial.strip(), adjusted, removed


def stable_anchor_phrase(text):
    parts = re.split(r"[,;.]|\b(?:while|with|held|posed)\b", text)
    return ", ".join(part.strip() for part in parts if part.strip() and not any(
        re.search(pattern, part, re.I) for pair in POSE_STATES for pattern in pair))


def visual_prompt_parts(spec, moving, scene=None):
    microscopic = microscopic_render(spec, scene)
    description = positive_morphology(material_description(spec["entity_morphology"], microscopic))
    camera = positive_fragment(material_description(spec["camera_and_lighting"], microscopic))
    anchors = (scene or {}).get("entity_visual_anchor", {})
    established = " ".join(
        f"Retain {record['entity']}: {stable_anchor_phrase(look['outline_geometry'])}; layers from outside inward: "
        f"{stable_anchor_phrase(look['layer_order'])}; material: {look['material']}; layer colors: {', '.join(look['layer_palette'])}."
        for record in anchors.values() for look in (record["appearance"],)
    )
    if microscopic:
        scoped = scope_entity_style_guide(scene or {}, (scene or {}).get("entity_style_guide", []))
        palette = locked_layer_palette(scene or {}, scoped)
        if palette:
            layers = " / ".join(f"{layer['entity_name']}: {layer['geometry']} {layer['color']}"
                                for layer in palette)
            established += " Locked layers from outside inward: " + layers + "."
        established = material_description(established, True)
    action = " ".join(material_description(spec["single_motion_action"], microscopic).split()) if moving else ""
    if (scene or {}).get("archetype") == "natural_motion":
        return ("Naturalistic observational footage.",description,established,action,camera,
                LOCKED_CAMERA+" "+NATURAL_CONTEXT)
    camera = camera_without_backdrop(camera)
    camera = ". ".join(filter(None, (camera, "Pure dark scientific studio background")))
    style = MICRO_STYLE if microscopic else CLEAN_VISUAL
    framing = MACRO_FRAMING if macroscopic_render(scene) else ""
    parts = (style, description, established, action, camera, framing)
    return tuple(map(sanitize_macro_prompt, parts)) if framing else parts


def visual_prompt(spec, moving, scene=None):
    return " ".join(filter(None, visual_prompt_parts(spec, moving, scene)))


def negative_prompt(spec, scene):
    clauses = [NEGATIVE_TEXT] + [re.sub(r"^(?:no|avoid|without)\s+", "", text, flags=re.I)
                                  for text in spec.get("negative_constraints", [])]
    if microscopic_render(spec, scene):
        clauses[1:1] = MICRO_TEXTURE_EXCLUSIONS
    elif (scene or {}).get("archetype")=="natural_motion":
        clauses[1:1]=["floating isolated subject","studio cutout","split screen","arrows"]
    elif macroscopic_render(scene):
        clauses[1:1] = MACRO_EXCLUSIONS
    return ", ".join(clauses)


def normalized_spec_hash(spec):
    def normalize(value):
        if isinstance(value, str):
            return " ".join(value.casefold().split())
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        return value
    return digest(normalize(spec))


PREFLIGHT_TEMPLATES = {
    "initial": """INITIAL FRAME REVIEW. Return JSON {decision:PASS|REVISE,actionable_fix}.
Inspect only static composition, initial morphology, visible spatial containment and
connectivity, and absence of embedded text. Ignore motion, final state and duration.
Assess only the model-authored spec fields and exclusions. The positive excerpt
contains only model-authored fields. The wrapper supplies a fixed dark backdrop.""",
    "motion": """MOTION SEQUENCE REVIEW. Return JSON {decision:PASS|REVISE,actionable_fix}.
Assess the physical plausibility of one continuous action, its observable progression
from the declared starting pose to the intended endpoint, and preservation of required
terminal morphology and spatial relationships. Movement and the final state are
required here. Never reject because motion or end-state language is present. Use
the model-authored spec fields and identify a specific physical or scientific defect.""",
}

SUBJECT_SCOPE = """Depict only subjects declared in this shot's observable_contract
or scoped entity_style_guide. A natural support continuous with the subject
is allowed in macro shots regardless of whether it has a style entry. For natural macro motion omit undeclared microscopic
insets, cellular diagrams and abstract force arrows. Where discrete particles are
required, use moderate counts, sparse readable spacing and ample clean dark negative
space. Keep camera_and_lighting consistent with a pure dark scientific studio backdrop."""

VISIBLE_SURFACES = """Positive entity_morphology describes only visible external surfaces,
contours, exposed cutaway features when explicitly shown, and visible interfaces.
In positive fields, never name hidden, buried, or fully occluded structures, even
as something enclosed or concealed. Describe the visible enclosing surface and
interface instead. Keep unintended exposure and stray objects in negative_constraints.
For repair, delete every mention of the exposed hidden structure from the previous
positive description; keep its unintended exposure only in negative_constraints.
In preflight, request REVISE if the positive excerpt names such an unseen structure.
When shared_appearance_lock is present, preserve the colors and boundary geometry
of visible shared entities. Express the reference shades using natural color names
in the generation fields. Preflight checks those fixed identities.
Preserve all visible containment and topology required by the scene contract."""


MORPHOLOGY_FIDELITY = """Preserve the characteristic outer contour and visible layer
topology specified by visual_morphology_reference and the scoped entity_style_guide.
A defined non-spherical or rigid contour must retain its distinctive geometry and
visible layers. Reject a generic sphere, bubble or featureless block in its place.
Use entity_visual_anchor only for invariant component shapes, layer structure,
palette and material. Take pose, orientation, attachment changes and extent from the
current initial_state, even if an inherited free-text description mentions an older
pose. A change of pose need not change stable component geometry."""


class VisualSpecCompiler:
    def __init__(self, ask):
        self.ask = ask

    def compile(self, folder, scene, facts, defect=None, *, phase="motion"):
        if phase not in {"initial", "motion"}:
            raise ValueError("Unknown visual preflight phase")
        folder.mkdir(parents=True, exist_ok=True)
        context = scene_context(scene, facts) | {"repair_feedback": defect, "phase": phase}
        if phase == "motion" and scene.get("approved_initial_morphology"):
            context["approved_initial_morphology"] = scene["approved_initial_morphology"]
        if scene.get("shared_appearance_lock"):
            context["shared_appearance_lock"] = scene["shared_appearance_lock"]
        style = ("\n".join((MICRO_GUIDANCE, MICRO_ACTION_GUIDANCE,
                           "Keep entity_morphology within 380 characters. List every visible layer "
                           "from outside to inside, using a concise geometry and natural color name."))
                 if microscopic_render({}, scene) else MACRO_GUIDANCE)
        style += "\n" + WAN_COLOR_GUIDANCE
        key = digest(context)
        seen = set()
        best = None
        for attempt in range(2):
            name = f"visual_spec_{phase}_{attempt + 1}.json" if phase == "initial" else f"visual_spec_{attempt + 1}.json"
            path = folder / name
            record = load(path)
            if record is None:
                proposal = self.ask("visual_spec", """Return JSON with entity_morphology,
single_motion_action, camera_and_lighting, negative_constraints (array of strings)
and no_text_constraint (true). Put only positive descriptions in the first three
fields, put exclusions only in negative_constraints. Honor the task entity style
guide (geometry and palette) and the exact state time anchors. For initial phase
omit single_motion_action or return an empty string. State the exact current opening
pose positively. Do not import an earlier pose into either positive or negative
fields. Describe static containment,
morphology and framing only in a concise visual
description. Fill the usable frame with the subject and the visible mechanism while retaining its full motion envelope. For an enclosed subject positively describe the enclosing structure as
continuous and describe any subject features that the camera can actually see.
For motion describe one coherent action, the physical transition, and final state;
preserve the declared boundary/shape relationships and relative timing across states.
Keep the same individual, viewpoint and visible landmarks across the action. Bound motion
by the supported end state. If size or identity is unspecified, use only the qualitative
change supported by the claims; do not add a new structure to amplify the action.
In a five or six second shot center on one directional change, not opposed actions. Repair feedback may contain guesses or conflicting
proposals; retain the factual defect and follow the current scene contract.""" + "\n" + SUBJECT_SCOPE + "\n" + style + "\n" + VISIBLE_SURFACES + "\n" + FULL_SUBJECT_FRAMING + "\n" + MORPHOLOGY_FIDELITY, context)
                action = proposal.get("single_motion_action", "")
                valid = (all(isinstance(proposal.get(field), str) and proposal[field].strip()
                             for field in ("entity_morphology", "camera_and_lighting"))
                         and isinstance(action, str) and (phase == "initial" or bool(action.strip()))
                         and proposal.get("no_text_constraint") is True
                         and isinstance(proposal.get("negative_constraints"), list)
                         and all(isinstance(x, str) and x.strip() for x in proposal["negative_constraints"]))
                spec = {field: proposal.get(field) for field in FIELDS} | {"single_motion_action": action}
                if valid and defect and phase == "motion":
                    spec["repair_positive_action"] = spec["single_motion_action"]
                candidate_hash = normalized_spec_hash(spec)
                repeated = candidate_hash in seen
                if not valid:
                    review = {"decision": "REVISE", "actionable_fix": "Invalid structured specification"}
                elif repeated:
                    review = {"decision": "REVISE", "actionable_fix": "Normalized specification repeated"}
                else:
                    review = self.ask("visual_preflight", PREFLIGHT_TEMPLATES[phase] + "\n" + SUBJECT_SCOPE + "\n" + style + "\n" + VISIBLE_SURFACES + "\n" + FULL_SUBJECT_FRAMING + "\n" + MORPHOLOGY_FIDELITY,
                                      context | {"spec": spec, "actual_positive_prompt": ". ".join(filter(None, (
                                          positive_morphology(spec["entity_morphology"]),
                                          spec["single_motion_action"] if phase == "motion" else "",
                                          positive_fragment(spec["camera_and_lighting"]),
                                      )))})
                record = {"context_sha256": key, "spec": spec, "review": review, "valid": valid,
                          "phase": phase, "spec_sha256": candidate_hash, "duplicate": repeated,
                          **{field: context[field] for field in ("visual_scale", "locked_layer_palette",
                                                                "entity_visual_anchor") if field in context},
                          "passed": review.get("decision") == "PASS"}
                save(path, record)
            if record["context_sha256"] != key:
                raise ValueError("Visual spec context changed")
            if record.get("valid"):
                current = record["spec"]
                if best is None or len(str(current)) > len(str(best)):
                    best = current
            if record["passed"]:
                return record["spec"]
            if record["duplicate"] or record["spec_sha256"] in seen:
                break
            seen.add(record["spec_sha256"])
            context["previous_attempt"] = record
        if best is None:
            raise ValueError("No valid structured visual specification")
        save(folder / f"preflight_{phase}_limit.json",
             {"status": "ADVISORY_LIMIT_REACHED", "spec_sha256": normalized_spec_hash(best),
              "requires_image_or_video_review": True})
        return best
