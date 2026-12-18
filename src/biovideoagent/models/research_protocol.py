"""Wire formats for the same single-action Researcher loop."""
import json
from jsonschema import Draft202012Validator

from .structured import problem, schema_issues

from ..prompts.composition import messages, role_for, research_settings

DESCRIPTIONS = {
    'search_textbook': 'Search an authoritative textbook for teaching mechanisms.',
    'search_literature': 'Search physiology or reviews for a specific remaining gap.',
    'search_encyclopedia': 'Search for an introductory explanation.',
    'search_within_evidence': 'Find relevant passages in a downloaded source by ID.',
}
SCOPE = {'type': 'object', 'additionalProperties': False, 'properties': {
    key: {'type': 'array', 'items': {'type': 'string', 'minLength': 1}}
    for key in ('given_conditions', 'requested_events', 'endpoint')}}


def parameters(name, downloaded):
    props = {'query': {'type': 'string', 'minLength': 1, 'maxLength': 240, 'pattern': r'\S'},
             'lesson_scope': SCOPE}
    required = ['query']
    if name == 'search_within_evidence':
        props['evidence_id'] = {'type': 'string', 'enum': sorted(downloaded)}
        required.append('evidence_id')
    return {'type': 'object', 'properties': props, 'required': required, 'additionalProperties': False}


def available(context):
    return [name for name in context['tools'] if name in DESCRIPTIONS and
            (name != 'search_within_evidence' or context['downloaded'])]


def action_issues(action, context):
    tools = available(context)
    if not isinstance(action, dict) or action.get("tool") not in tools:
        return [problem(("tool",), "Choose from " + ", ".join(tools),
                        action.get("tool") if isinstance(action, dict) else None)]
    args = {k: v for k, v in action.items() if k != "tool"}
    spec = parameters(action["tool"], context["downloaded"])
    return schema_issues(Draft202012Validator(spec), args)


def valid_action(action, context):
    return not action_issues(action, context)


def request_options(purpose, instruction, context):
    role = role_for(purpose)
    if role is None:
        return {}
    if purpose != 'research_action':
        return {'messages': messages(role, instruction, context)}
    instruction, options = action_options(instruction, context, research_settings().protocol)
    return dict(options, messages=messages(role, instruction, context))


def action_options(instruction, context, protocol):
    options = {}
    if protocol == 'native':
        instruction = '\n'.join(s for s in instruction.splitlines() if not s.startswith('Return JSON {tool,'))
        instruction += '\nCall exactly one available function. Do not respond with prose.'
        options['tools'] = [{'type': 'function', 'function': {
            'name': name, 'description': DESCRIPTIONS[name],
            'parameters': parameters(name, context['downloaded'])}} for name in available(context)]
        if not options['tools']:
            raise ValueError('No eligible research tools')
    return instruction, options


def decode_action(message):
    calls = message.tool_calls or []
    if len(calls) != 1 or calls[0].type != 'function':
        return {}
    fn = calls[0].function
    try:
        args = json.loads(fn.arguments)
    except (TypeError, ValueError):
        return {}
    if not isinstance(args, dict) or 'tool' in args:
        return {}
    return dict(args, tool=fn.name)
