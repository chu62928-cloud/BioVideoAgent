"""Role-specific tool contracts and their state-dependent availability."""

from jsonschema.validators import validator_for

from ..models.structured import OutputError, schema_issues


RESEARCH_TOOLS = {
    'search_textbook': 'Search an authoritative textbook for teaching mechanisms.',
    'search_literature': 'Search physiology or reviews for a specific remaining gap.',
    'search_encyclopedia': 'Search for an introductory explanation.',
    'search_within_evidence': 'Find relevant passages in a downloaded source by ID.',
}
SCOPE = {'type': 'object', 'additionalProperties': False, 'properties': {
    key: {'type': 'array', 'items': {'type': 'string', 'minLength': 1}}
    for key in ('given_conditions', 'requested_events', 'endpoint')}}


def research_parameters(name, downloaded):
    props = {'query': {'type': 'string', 'minLength': 1, 'maxLength': 240, 'pattern': r'\S'},
             'lesson_scope': SCOPE}
    required = ['query']
    if name == 'search_within_evidence':
        props['evidence_id'] = {'type': 'string', 'enum': sorted(downloaded)}
        required.append('evidence_id')
    return {'type': 'object', 'properties': props, 'required': required, 'additionalProperties': False}


def research_tools(context):
    """Only expose actions that can be bound to this round's evidence."""
    return {name: {"description": RESEARCH_TOOLS[name],
                   "parameters": research_parameters(name, context["downloaded"])}
            for name in context["tools"] if name in RESEARCH_TOOLS
            and (name != "search_within_evidence" or context["downloaded"])}


def schema(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


ENVELOPE_KEYS = {
    "states",
    "captions",
    "entity_style_guide",
    "diagram_labels",
    "duration",
    "forbidden_errors",
    "presentation",
    "modality_route",
    "view_mode",
    "visual_scale",
    "title",
    "design",
    "route_reason",
    "observable_contract",
    "continuity_from_previous",
    "events",
}

TEXT = {"type": "string", "minLength": 1}
SCENE = schema(scene_id=TEXT)
PARAMETERS = {
    "inspect_scene_state": SCENE,
    "manage_sprite": schema(
        entity_id=TEXT, mode={"enum": ["fetch", "regenerate_t2i"]}, reject_reason={"type": "string"}
    ),
    "update_scene_spec": schema(scene_id=TEXT, archetype=TEXT, spec={"type": "object"}),
    "render_and_check_l0": SCENE,
    "request_l1_review": SCENE,
    "escalate_to_director": schema(
        scene_id=TEXT, reason=TEXT, conflicting_requirements={"type": "array", "items": TEXT}
    ),
    "declare_gap_and_stop": schema(scene_id=TEXT, missing_capability=TEXT, evidence=TEXT),
}
PARAMETERS["manage_sprite"]["required"].remove("reject_reason")


RESULTS = {
    "inspect_scene_state": {
        "type": "object",
        "required": ["contract", "draft", "sprites", "candidate", "rejected", "budget"],
    },
    "manage_sprite": schema(ok={"const": True}, sprite_sha256=TEXT),
    "update_scene_spec": schema(
        ok={"const": True},
        candidate_fingerprint=TEXT,
        previously_rejected={"type": "boolean"},
        state_windows={"type": "array"},
        event_windows={"type": "array"},
        stripped_envelope_keys={"type": "array", "items": TEXT},
    ),
    "render_and_check_l0": schema(
        ok={"type": "boolean"}, candidate_id=TEXT, report={"type": "object"}, ready_for_l1={"type": "boolean"}
    ),
    "request_l1_review": {
        "type": "object",
        "required": ["ok", "verdict"],
        "properties": {
            "ok": {"const": True},
            "verdict": {"enum": ["PASS", "REVISE", "SERVICE_INTERRUPTED"]},
            "report": {"type": "object"},
        },
        "additionalProperties": False,
    },
    "escalate_to_director": schema(ok={"const": True}, contract={"type": "object"}),
    "declare_gap_and_stop": schema(ok={"const": True}),
}
RESULTS["update_scene_spec"]["properties"].update(
    auto_adjusted_colors={"type": "object", "additionalProperties": schema(**{"from": TEXT, "to": TEXT})},
    auto_normalized_windows={
        "type": "object",
        "additionalProperties": schema(
            **{
                key: {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
                for key in ("from", "to")
            }
        ),
    },
    message=TEXT,
    next_tool={"const": "render_and_check_l0"},
    draft_already_saved={"type": "boolean"},
)


ERROR_RESULT = schema(ok={"const": False}, error=TEXT)
ERROR_RESULT["properties"]["hint"] = TEXT

TOOL_SCHEMAS = {
    name: {"parameters": params, "returns": {"anyOf": [RESULTS[name], ERROR_RESULT]}}
    for name, params in PARAMETERS.items()
}


def scene_tool_blocks(draft, candidate, *, requires_node):
    """Cheap prerequisites shared by the producer prompt and locked dispatch."""
    blocked = {}
    if not draft.get("archetype"):
        blocked["render_and_check_l0"] = "NO_DRAFT_SAVED: call update_scene_spec first."
    if not candidate.get("l0_passed"):
        blocked["request_l1_review"] = "L0_OR_ARTIFACT_REQUIRED"
    if requires_node and not draft.get("spec", {}).get("nodes"):
        blocked["manage_sprite"] = "NO_DRAFT_ENTITY: save a draft with nodes first."
    return blocked


def _validator(schema):
    cls = validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


# Compile both sides of every contract once, keeping schemas serializable for the producer.
_INPUT = {name: _validator(item["parameters"]) for name, item in TOOL_SCHEMAS.items()}
_OUTPUT = {name: _validator(item["returns"]) for name, item in TOOL_SCHEMAS.items()}


def validate_call(scene_id, name, arguments):
    if not isinstance(name, str) or name not in _INPUT:
        raise ValueError(f"Unknown scene tool: {name}")
    errors = schema_issues(_INPUT[name], arguments, ("arguments",))
    if errors:
        raise OutputError(errors)
    if arguments.get("scene_id", scene_id) != scene_id:
        raise ValueError("Tool scoped to current scene")


def validate_result(name, result):
    _OUTPUT[name].validate(result)
