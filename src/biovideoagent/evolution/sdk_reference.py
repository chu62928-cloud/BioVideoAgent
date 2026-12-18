"""Introspect only the trusted bindings inserted by the assembler."""
import inspect
import re
from traceback import extract_tb

from .evolution_gate import HOST_PRELUDE_CODE, HOST_PRELUDE_SYMBOLS


def sdk_signatures():
    namespace = {}
    # This is the checked-in prelude, never author-supplied source.
    exec(HOST_PRELUDE_CODE, namespace)
    signatures = {}
    for name in sorted(HOST_PRELUDE_SYMBOLS):
        symbol = namespace[name]
        if not callable(symbol):
            continue
        signatures[name] = str(inspect.signature(symbol))
        if inspect.isclass(symbol):
            for method, member in inspect.getmembers(symbol, inspect.isroutine):
                if not method.startswith("_"):
                    signatures[f"{name}.{method}"] = str(inspect.signature(member))
    return signatures


def sdk_error_hint(error):
    if not isinstance(error, (NameError, AttributeError, TypeError)):
        return None
    signatures = sdk_signatures()
    hints = []

    def match(name):
        return [f"{qualified}{signature}" for qualified, signature in signatures.items()
                if name in (qualified, qualified.rsplit(".", 1)[-1])]

    if isinstance(error, (NameError, AttributeError)):
        hints = match(error.name)
    else:
        # CPython argument errors normally name the callable.
        callable_name = re.match(r"([A-Za-z_][\w.]*)\(", str(error))
        if callable_name:
            hints = match(callable_name.group(1))
    if not hints:
        # Exceptions raised inside a trusted helper can omit its name from the message.
        for frame in reversed(extract_tb(error.__traceback__)):
            hints = match(frame.name)
            if hints:
                break
    return f"Use the live SDK signature: {' or '.join(hints)}." if hints else None
