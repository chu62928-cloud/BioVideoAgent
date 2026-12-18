"""Freeze required on-screen events before consulting any renderer."""
import re
from pathlib import Path

from ..state import digest
from ..workflows.artifacts import load, save
from ..harness.visual_limits import conflicting_kinematics, explicit_extra_sprite

INTENT_PROMPT = """Extract the original request's minimum scientifically faithful visual events.
Use the original wording and textbook quotations only. Return JSON with non_negotiable_visual_events
and omittable_details. Each event has event_id (unique snake_case), subject_or_action (short matchable
noun or action phrase), visual_requirement (plain, positive on-screen instruction) and optional
required_capabilities (list drawn from known_visual_requirements).
Keep each explicitly requested core entity, interaction and outcome in the visual list, even when the
lesson says 'explain'. Use the passages to verify the proposed depiction and stop at the original endpoint.
Names inside the title of a process and evidence about an earlier or later process do not add visual actors
or stages. Keep supporting agents, transport of each small unit, and later distribution optional when the
user asks only to show the new structure growing and being formed. Preserve every explicitly requested
interaction. Simple shapes may faithfully express the necessary motion.
Never add completion of an entire stage, simultaneity, strict ordering, or direction from a neutral verb.
Scope comes from the request and retrieved excerpts. A final composition does not specify a pathway.
Use full_span_separation only for explicit, sourced complete separation, local_opening for an explicitly local
opening, and template_guided_growth for visible extension along a reference. The two final paired
products are an outcome of that growth, so merely showing completed pairs does not require a separate
docking action. Use independent_attachment for an individually visible short mark docking against a
defined location on a reference. Use particle_adhesion for adhesion of loose particles as the requested
mechanism. Use contact_transfer for a visible handoff or deposition between distinct subjects. A mark
binding directly to a reference needs no handoff. Continuous growth without individually depicted moving
units uses template_guided_growth alone. Use directed_relation only for explicit directed links between
discrete nodes. Use particle_redistribution only for requested movement of a particle population.
Use antiparallel_segmented_growth only for requested opposing or discontinuous extension.
Give every visual_requirement the minimum concrete movement that satisfies the exact request.
For an output trace forming along a track, describe the visible advancing trace. Add no mandatory
tool, intermediate transport, or unit-by-unit cadence drawn solely from the evidence or process name.
Use other tags only where required by the user and never reduce the requested visuals to text.
Return omittable_details as strings. The mechanisms may be drawn with simple geometric marks."""

_OMISSION = re.compile(
    r"\b(?:omit(?:s|ted|ting)?|skip(?:s|ped)?|exclude(?:s|d)?|without|"
    r"(?:no|not)\s+(?:drawn|shown|depicted|visuali[sz]ed|rendered|animated)|"
    r"(?:label|caption|subtitle|text|condition (?:strip|bar))[- ]only|"
    r"only\s+(?:in|by|as|via|through|using)\s+(?:the\s+)?(?:a\s+)?(?:labels?|captions?|subtitles?|text|condition (?:strip|bar))|"
    r"(?:convey\w*|explain\w*|indicat\w*|represent\w*|show\w*|describe\w*)\s+"
    r"(?:in|by|as|via|through|using)\s+(?:the\s+)?(?:a\s+)?(?:labels?|captions?|subtitles?|text|condition (?:strip|bar)))\b",
    re.I,
)
_UNIT_CADENCE = re.compile(r"\b(?:one[ -]by[ -]one|one at a time|unit[ -]by[ -]unit)\b", re.I)
_CLAUSES = re.compile(r"[;.!?\n]+|\b(?:but|however|rather than|whereas)\b", re.I)
_STOP = set("a an the and or orients of for in on to each at with show visible separate independent entity physical action using".split())


def textbook_excerpts(facts):
    """Project the retrieved quotations and their provenance, omitting generated claims."""
    excerpts = []
    seen = set()
    for claim in facts.get("claims", []):
        for passage in (claim, *claim.get("additional_support", [])):
            source = passage.get("source_url")
            text = passage.get("support")
            if isinstance(source, str) and source and isinstance(text, str) and text.strip() and text not in seen:
                excerpts.append({"source": source, "location": passage.get("location"), "excerpt": text[:1400]})
                seen.add(text)
    return excerpts


def _intent(reply, known, *, request=None):
    if not isinstance(reply, dict):
        raise ValueError("Expected an object with visual events and omittable details")
    events = reply.get("non_negotiable_visual_events")
    details = reply.get("omittable_details")
    if not isinstance(events, list) or not isinstance(details, list) or any(
            not isinstance(x, str) or not x.strip() for x in details):
        raise ValueError("Expected arrays non_negotiable_visual_events and omittable_details")
    required = ("event_id", "subject_or_action", "visual_requirement")
    normalized, ids = [], set()
    for event in events:
        if not isinstance(event, dict) or any(not isinstance(event.get(k), str) or not event[k].strip() for k in required):
            raise ValueError("Each event needs event_id, subject_or_action and visual_requirement")
        key = event["event_id"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", key) or key in ids:
            raise ValueError("Event IDs must be unique snake_case")
        capabilities = event.get("required_capabilities", [])
        if not isinstance(capabilities, list) or any(not isinstance(x, str) or x not in known for x in capabilities):
            raise ValueError("Event capabilities must be entries in known_visual_requirements")
        requirement = event["visual_requirement"]
        if _OMISSION.search(requirement):
            raise ValueError("A required visual event needs positive on-screen wording")
        if request is not None and _UNIT_CADENCE.search(requirement) and not _UNIT_CADENCE.search(request):
            raise ValueError("Preserve the requested visible growth. Require a per-unit cadence only "
                             "when the original request explicitly calls for it.")
        ids.add(key)
        normalized.append({k: event[k].strip() for k in required} | {"required_capabilities": sorted(set(capabilities))})
    return {"non_negotiable_visual_events": normalized, "omittable_details": details}


def freeze_visual_intent(root, request, facts, ask, record=None):
    from ..harness.archetypes import VISUAL_CAPABILITIES

    evidence = textbook_excerpts(facts)
    binding = digest({"user_prompt": request, "evidence_excerpts": evidence})
    path = Path(root) / "visual_intent.json"
    prior = load(path)
    if prior is not None:
        if prior.get("input_sha256") != binding:
            raise ValueError("Frozen visual intent inputs changed")
        return _intent(prior, VISUAL_CAPABILITIES)

    context = {"user_prompt": request, "evidence_excerpts": evidence,
               "known_visual_requirements": sorted(VISUAL_CAPABILITIES)}
    prompt = INTENT_PROMPT
    for _ in range(2):
        try:
            intent = _intent(ask("non_negotiable_visual_events", prompt, context), VISUAL_CAPABILITIES, request=request)
        except ValueError as error:
            prompt = INTENT_PROMPT + "\nCorrect the format: " + str(error)
        else:
            save(path, intent | {"input_sha256": binding})
            if record:
                record("non_negotiable_visual_events", "FROZEN", intent)
            return intent
    raise ValueError("Could not validate the pre-planning visual intent")


def unsupported_events(intent, manifest):
    failures = []
    for event in intent.get("non_negotiable_visual_events", ()):
        required = set(event.get("required_capabilities", ()))
        text = event["visual_requirement"]
        reasons = {}
        for name, plugin in manifest.items():
            limits = plugin["visual_limits"]
            missing = required - set(plugin["capabilities"])
            blocked = {key for key in limits.get("unsupported_kinematics", ())
                       if key in required or conflicting_kinematics(text, key)}
            if limits.get("supports_extra_sprites") is False and (
                    "independent_attachment" in required or explicit_extra_sprite(text)):
                blocked.add("supports_extra_sprites")
            if not (missing or blocked):
                break
            reasons[name] = sorted(missing | blocked)
        else:
            failures.append(event | {"plugin_conflicts": reasons})
    return failures


def _words(text):
    return {word.removesuffix("s") for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in _STOP}


def omission_blockers(storyboard, intent):
    events = intent.get("non_negotiable_visual_events", ())
    issues = []
    for shot in storyboard["scenes"]:
        contract = shot.get("observable_contract", {})
        sources = {
            "allowed_simplifications": contract.get("allowed_simplifications") or (),
            "visual_state": [s.get("visual_state") for s in shot.get("states", ())],
            "visible_action": [contract.get("visible_action"), shot.get("design")],
        }
        for field, values in sources.items():
            for value in values:
                if not isinstance(value, str):
                    continue
                for clause in _CLAUSES.split(value):
                    if not _OMISSION.search(clause):
                        continue
                    words = _words(clause)
                    for event in events:
                        subject = _words(event["subject_or_action"])
                        identified = event["event_id"] in clause or (
                            bool(subject) and len(subject & words) >= min(len(subject), 2))
                        if identified:
                            issues.append(f"{shot.get('scene_id', 'scene')} {field}: SPECIFICATION_GAMING_OMISSION "
                                          f"{event['event_id']}. Show {event['visual_requirement']} on screen.")
    return list(dict.fromkeys(issues))
