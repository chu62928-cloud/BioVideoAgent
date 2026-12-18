"""Wire formats for the same single-action Researcher loop."""
import json
from jsonschema import Draft202012Validator

from ..harness.tool_registry import research_tools
from .structured import problem, schema_issues

from ..prompts.composition import messages, role_for, research_settings


def action_issues(action, context):
    tools = research_tools(context)
    if not isinstance(action, dict) or not isinstance(action.get("tool"), str) or action["tool"] not in tools:
        return [problem(("tool",), "Choose from " + ", ".join(tools),
                        action.get("tool") if isinstance(action, dict) else None)]
    args = {k: v for k, v in action.items() if k != "tool"}
    spec = tools[action["tool"]]["parameters"]
    return schema_issues(Draft202012Validator(spec), args)


def valid_action(action, context):
    return not action_issues(action, context)


def request_options(purpose, instruction, context):
    role = role_for(purpose)
    if purpose != 'research_action':
        return {'messages': messages(role, instruction, context)}
    context = dict(context, tools=list(research_tools(context)))
    if not context["tools"]:
        raise ValueError("No eligible research tools")
    instruction, options = action_options(instruction, context, research_settings().protocol)
    return dict(options, messages=messages(role, instruction, context))


def action_options(instruction, context, protocol):
    options = {}
    if protocol == 'native':
        instruction = '\n'.join(s for s in instruction.splitlines() if not s.startswith('Return JSON {tool,'))
        instruction += '\nCall exactly one available function. Do not respond with prose.'
        options['tools'] = [{'type': 'function', 'function': dict(name=name, **spec)}
                            for name, spec in research_tools(context).items()]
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
