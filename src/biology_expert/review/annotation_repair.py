"""Model-selectable edits to existing text coordinates in rendered Manim code."""
import ast
import math


def positions(source):
    slots = {}
    for method in ast.walk(ast.parse(source)):
        if not isinstance(method, ast.FunctionDef) or method.name != "construct":
            continue
        labels = {}
        for stmt in method.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                labels.pop(name, None)
                call = stmt.value
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "Text"
                        and call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)):
                    labels[name] = call.args[0].value
            if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                continue
            call = stmt.value
            fn = call.func
            if not (isinstance(fn, ast.Attribute) and fn.attr == "move_to" and isinstance(fn.value, ast.Name)
                    and fn.value.id in labels and len(call.args) == 1 and not call.keywords):
                continue
            arg = call.args[0]
            if arg.lineno != arg.end_lineno or not isinstance(arg, (ast.List, ast.Tuple)):
                continue
            try:
                xyz = ast.literal_eval(arg)
            except (ValueError, SyntaxError):
                continue
            if len(xyz) == 3 and all(type(n) in (float, int) for n in xyz) and xyz[2] == 0:
                slots[str(arg.lineno)] = (labels[fn.value.id], xyz, arg.col_offset, arg.end_col_offset)
    return slots


def apply_positions(source, slots, edits):
    if not isinstance(edits, dict) or not edits or not edits.keys() <= slots.keys():
        raise ValueError("Choose existing text position IDs")
    lines = source.encode().splitlines(keepends=True)
    changed = False
    for key, xy in edits.items():
        if not isinstance(xy, list) or len(xy) != 2 or any(type(n) not in (float,int) or not math.isfinite(n) for n in xy):
            raise ValueError("Expected finite x and y")
        _, old, start, end = slots[key]
        if list(old[:2]) != xy:
            index = int(key)-1
            lines[index] = lines[index][:start] + repr([*xy, 0]).encode() + lines[index][end:]
            changed = True
    if not changed:
        raise ValueError("Unchanged positions")
    return b"".join(lines).decode()


def apply_source_edits(source, edits):
    """Apply nonoverlapping exact replacements against one immutable baseline."""
    if not isinstance(edits, list) or not edits:
        raise ValueError("Expected exact source edits")
    lines = source.splitlines(keepends=True)
    spans = []
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("Expected an edit object")
        start, end, replacement = (edit.get(k) for k in ("first_line", "last_line", "replacement"))
        if (type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines)
                or not isinstance(replacement, str)):
            raise ValueError("Invalid source line range or replacement")
        spans.append((start - 1, end, replacement))
    cursor = 0
    parts = []
    for start, end, replacement in sorted(spans):
        if start < cursor:
            raise ValueError("Source edits overlap")
        parts.extend(lines[cursor:start])
        if replacement:
            parts.append(replacement.rstrip("\n") + "\n")
        cursor = end
    result = "".join(parts + lines[cursor:])
    if result == source:
        raise ValueError("Unchanged source")
    return result
