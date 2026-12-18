"""Normalize and retry small structured decisions at the model boundary."""
import json


def choose_enum(ask, purpose, instruction, context, field, choices, problem, *, compiled_only=()):
    """Retry an invalid reply twice, preserving the original decision context."""
    named = {value.casefold(): value for value in choices if isinstance(value, str)}
    available = list(choices)
    request = dict(context)
    error = None
    for _ in range(3):
        guidance = f"\nAllowed {field} values: {json.dumps(available)}."
        if error:
            guidance += " Correct the prior response using decision_error in the input."
            request["decision_error"] = error
        try:
            reply = ask(purpose, instruction + guidance, request)
        except (ValueError, TypeError) as exc:
            error = f"Expected a structured JSON object ({type(exc).__name__})."
            continue
        if not isinstance(reply, dict) or field not in reply:
            error = f"Return an object with the {field!r} field."
            continue
        value = reply[field]
        if isinstance(value, str):
            value = value.strip().casefold()
            value = None if value in ("", "null", "none") else named.get(value, value)
        if (value is not None and not isinstance(value, str)) or value not in available:
            error = f"Invalid {field}: {value!r}."
            continue
        error = problem(reply, value)
        if error is None:
            return value
        if value in compiled_only:
            available = [item for item in available if item not in compiled_only]
            for key in ("capabilities", "plugin_support", "visual_limits"):
                if key in context:
                    request[key] = {k: v for k, v in context[key].items() if k in available}
    raise ValueError(f"{purpose} failed after three responses: {error} Allowed {field}: {json.dumps(available)}")
