"""Compile an ordered lesson outline to the existing storyboard contract."""
from pydantic import BaseModel, ConfigDict, Field, create_model

from ..models.structured import OutputError, ask_checked, model_issues, problem
from ..workflows.video_continuity import transition_problem
from .guidance import DIAGRAM, GENERATIVE
from .output import Style, Text, field_outline
from .style import MACRO, MICRO


class OutlineItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Beat(OutlineItem):
    condition_label: Text
    visual_state: Text
    caption: Text | None = Field(None, json_schema_extra={"x-omit-when-unused": True})


class ShotFields(OutlineItem):
    title: Text
    design: Text
    archetype: Text
    route_reason: Text
    visual_scale: Text
    claim_ids: list[Text] = Field(min_length=1)
    diagram_labels: list[Text] = Field(default_factory=list)
    visible_action: Text
    forbidden_errors: list[Text] = Field(min_length=1)


class ShotIntent(ShotFields):
    beats: list[Beat] = Field(min_length=2, max_length=4)
    transition: dict | None = Field(None, json_schema_extra={"x-omit-when-unused": True})


class Outline(OutlineItem):
    entity_style_guide: list[Style] = Field(min_length=1, max_length=12)
    scenes: list[ShotIntent] = Field(min_length=1, max_length=5)


def options(context):
    return {
        name: {"scales": [MACRO] if name == "natural_motion" else [MACRO, MICRO],
               "label_limit": context["visual_limits"][name]["max_managed_labels"]}
        for name in context["capability_manifest"]
    }


def reject(loc, expected, got=None):
    raise OutputError([problem(loc, expected, got)])


def allocate(timing, route, plugins, weights):
    """Allocate integer seconds by weighted fair sharing within the actual bounds."""
    count = len(plugins)
    if count != len(weights) or count not in timing["allowed_scene_counts"]:
        reject(("scenes",), f"Use one of these shot counts: {timing['allowed_scene_counts']}", count)
    natural = [name == "natural_motion" for name in plugins]
    if sum(natural) > timing["max_generative_scenes"][count]:
        reject(("scenes",), "Respect the generative shot quota")
    limits = timing["min_scene_duration_by_modality"]
    durations = [limits[GENERATIVE if gen else DIAGRAM] for gen in natural]
    ceilings = [timing["max_scene_duration"]] * count
    if route == "observation_then_mechanism":
        if count < 2 or not natural[0] or any(natural[1:]):
            reject(("scenes",), "Use exactly one opening natural observation followed by diagrams")
        ceilings[0] = min(5, ceilings[0])
    if route == "mixed" and (all(natural) or not any(natural)):
        reject(("scenes",), "Include both a diagram and a natural shot")
    bounds = timing.get("duration_range", (timing["total_duration"],) * 2)
    target = min(bounds[1], sum(ceilings))
    if (target < max(bounds[0], sum(durations))
            or any(a > b for a, b in zip(durations, ceilings))):
        reject(("scenes",), "Select a feasible shot count and route for this duration")
    for _ in range(target - sum(durations)):
        available = [j for j in range(count) if durations[j] < ceilings[j]]
        durations[min(available, key=lambda j: durations[j] / weights[j])] += 1
    return durations


def compile_outline(value, context):
    issues = model_issues(Outline, value)
    if issues:
        raise OutputError(issues)
    draft = Outline.model_validate(value)
    permitted = options(context)
    durations = allocate(context["timing"], context["selected_route"],
                         [s.archetype for s in draft.scenes], [len(s.beats) for s in draft.scenes])
    shots = []
    for index, (intent, seconds) in enumerate(zip(draft.scenes, durations)):
        loc = ("scenes", index)
        name = intent.archetype
        if name not in permitted:
            reject((*loc, "archetype"), f"Choose one of {list(permitted)}", name)
        spec = permitted[name]
        if intent.visual_scale not in spec["scales"]:
            reject((*loc, "visual_scale"), f"Choose one of {spec['scales']}", intent.visual_scale)
        if len(intent.diagram_labels) > spec["label_limit"]:
            reject((*loc, "diagram_labels"), f"At most {spec['label_limit']} labels")
        natural = name == "natural_motion"
        change = intent.transition
        if change is not None:
            error = transition_problem(change)
            if not index or error:
                reject((*loc, "transition"), error or "Omit transition for the first shot")
        if shots and (shots[-1]["archetype"] != name or shots[-1]["visual_scale"] != intent.visual_scale):
            if not change or change["kind"] != "view_change":
                reject((*loc, "transition"), "A change in plugin or scale requires an explicit view_change")
        carry = bool(index and change is None)
        states, captions = [], []
        n = len(intent.beats)
        for j, beat in enumerate(intent.beats):
            pose = beat.visual_state
            if carry and not j:
                prior = shots[-1]["observable_contract"]["end_state"]
                if pose not in ("INHERIT", prior):
                    reject((*loc, "beats", j, "visual_state"), "Use INHERIT or declare a transition", pose)
                pose = prior
            elif pose == "INHERIT":
                reject((*loc, "beats", j, "visual_state"), "Describe the actual visible pose")
            state_id = f"s{j+1}"
            states.append(dict(state_id=state_id, start=round(j*seconds/n, 3), end=round((j+1)*seconds/n, 3),
                               condition_label=beat.condition_label, visual_state=pose))
            if beat.caption:
                captions.append(dict(state_id=state_id, text=beat.caption))
        contract = dict(claim_ids=intent.claim_ids, initial_state=states[0]["visual_state"],
                        visible_action=intent.visible_action, end_state=states[-1]["visual_state"],
                        forbidden_errors=intent.forbidden_errors)
        if change is not None:
            contract["transition"] = change
        shot = dict(title=intent.title, design=intent.design, duration=seconds, archetype=name,
                    route_reason=intent.route_reason, visual_scale=intent.visual_scale,
                    diagram_labels=intent.diagram_labels, states=states, captions=captions,
                    modality_route=GENERATIVE if natural else DIAGRAM,
                    view_mode="natural" if natural else "schematic", observable_contract=contract)
        if carry and natural:
            shot["continuity_from_scene_id"] = f"scene_{index:02}"
        shots.append(shot)
    return {"entity_style_guide": value["entity_style_guide"], "scenes": shots}


class Cut(OutlineItem):
    kind: Text
    allowed_change: Text
    cue: Text
    opening: Beat


class Segment(ShotFields):
    beats: list[Beat] = Field(min_length=1, max_length=3)
    cut: Cut | None = Field(None, json_schema_extra={"x-omit-when-unused": True})


def slots(context):
    """Choose the smallest feasible count before requesting any model output."""
    timing = context["timing"]
    route = context["selected_route"]
    names = sorted(context["capability_manifest"])
    compiled = [n for n in names if n != "natural_motion"]
    for count in sorted(timing["allowed_scene_counts"]):
        if route in ("observation_then_mechanism", "mixed"):
            choices = [["natural_motion"]] + [compiled] * (count-1)
        else:
            choices = [names] * count
        if not all(choices) or any(name not in names for choice in choices for name in choice):
            continue
        try:
            allocate(timing, route, [choice[0] for choice in choices], [1] * count)
        except OutputError:
            continue
        return {f"scene_{i:02}": choice for i, choice in enumerate(choices, 1)}
    reject(("timing",), "No feasible shot count and modality combination")


def lesson_type(keys):
    return create_model("LessonOutline", __base__=OutlineItem,
                        entity_style_guide=(list[Style], ...), opening=(Beat, ...),
                        **{k: (Segment, ...) for k in keys})


def expand(reply, schedule, model):
    issues = model_issues(model, reply)
    if issues:
        raise OutputError(issues)
    scenes = []
    for key, names in schedule.items():
        item = dict(reply[key])
        if item["archetype"] not in names:
            reject((key, "archetype"), f"Choose from {names}", item["archetype"])
        cut = item.pop("cut", None)
        if not scenes:
            if cut is not None:
                reject((key, "cut"), "The first shot uses the lesson opening; omit cut")
            opening = reply["opening"]
        elif cut is not None:
            opening = cut["opening"]
            item["transition"] = {k: v for k, v in cut.items() if k != "opening"}
        else:
            opening = dict(condition_label=scenes[-1]["beats"][-1]["condition_label"], visual_state="INHERIT")
        item["beats"] = [opening, *item["beats"]]
        scenes.append(item)
    return dict(entity_style_guide=reply["entity_style_guide"], scenes=scenes)


def sequence_requests(ask, extra, contracts=None):
    """Compile full outlines; scoped edits keep the existing patch contract."""
    from .guidance import DIAGRAM_LABEL_POLICY, SCIENCE_RULES, VISUAL_LIMITS_RULES

    def request(purpose, instruction, context):
        if purpose != "scene_plan":
            return ask(purpose, instruction, context)
        schedule = slots(context)
        model = lesson_type(schedule)
        rules = ("Plan a lesson from frozen facts. Return one JSON object with these exact keys:\n"
                 + field_outline(model) + """
Fill every numbered shot exactly once. No scenes array. The program assigns durations, state IDs,
modality and camera view. Match each archetype to its allowed slot. Use a listed visual_scale.
Write ONE lesson opening: {condition_label,visual_state}. Each shot supplies 1–3 subsequent visible
beats (condition_label,visual_state,caption). Include a brief caption in at least one beat per shot.
Each beat advances the demonstration; do not repeat the opening. The program copies the final
visible pose as the next shot's opening. Keep labels neutral and valid across the boundary.
Only for a real change of view, condition, time or replay, supply cut with kind (view_change,
condition_change,time_jump,replay), allowed_change, cue (max 60 characters) and opening
{condition_label,visual_state} describing the new first pose. Never put cut on scene_01.
A plugin or scale change requires view_change. Omit cut for ordinary continuation.
Use a single compiled panel per diagram. Stick to the supplied capabilities and no extra graphics.
Natural views have no diagram labels. Keep camera and geometry stable. Cover all claim IDs,
describe the requested endpoint, and avoid unsupported claims. Use short stable entity names
with #RRGGBB colors. Keep condition labels within 48 characters.
""" + VISUAL_LIMITS_RULES + SCIENCE_RULES + "\n" + DIAGRAM_LABEL_POLICY + extra)
        data = context | {"slots": schedule, "plugin_options": options(context)}
        if contracts:
            data["plugin_contracts"] = {k: v.view() for k, v in contracts.items()}
            rules += """
For each shot whose archetype is listed in plugin_contracts, add a sibling render_intent object
inside that numbered shot. Fill all required fields in its compact contract. Use [] for no dots
or no retained species. Describe exactly the same actions in the design and the beats. Use built-in
effects only. Do not include producer_fields or detailed drawing parameters. For other plugins omit
render_intent. Avoid more than four labels where possible without losing identity."""

        def compile_reply(reply, feedback):
            if not contracts or not isinstance(reply, dict):
                return compile_outline(expand(reply, schedule, model), context)
            cleaned, intents = dict(reply), {}
            for key in schedule:
                if isinstance(reply.get(key), dict):
                    cleaned[key] = dict(reply[key])
                    intents[key] = cleaned[key].pop("render_intent", None)
            board = compile_outline(expand(cleaned, schedule, model), context)
            for key, shot in zip(schedule, board["scenes"], strict=True):
                if shot["archetype"] in contracts:
                    shot["observable_contract"]["render_intent"] = intents[key]
                elif intents[key] is not None:
                    reject((key, "render_intent"), "Omit for this plugin")
            return board

        return ask_checked(ask, purpose, rules, data, compile_reply)
    return request
