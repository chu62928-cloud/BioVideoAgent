"""Restricted Manim diagrams with a low-resolution probe in the existing sandbox."""
import ast
import hashlib
from inspect import getsource
import json
import os
import re
import shutil
import subprocess
import sys
from subprocess import TimeoutExpired
import unicodedata
from pathlib import Path

from ..legacy.code2video_adapter import probe
from ..agents.planner import DIAGRAM_CLARITY

SHAPES = set("""Circle Dot Ellipse Line DashedLine Polygon Rectangle RoundedRectangle Square
Arc Arrow DoubleArrow Annulus Triangle VMobject VGroup Group NumberLine Axes CubicBezier
SurroundingRectangle""".split())
ANIMATIONS = set("""Create Uncreate FadeIn FadeOut GrowFromCenter GrowArrow Transform
ReplacementTransform TransformFromCopy MoveAlongPath Indicate AnimationGroup LaggedStart
MoveToTarget Wait Succession Circumscribe ApplyMethod Write""".split())
MATH = {"sqrt", "sin", "cos", "tan", "asin", "acos", "atan2", "hypot", "copysign", "pi"}
BUILTINS = {"pow", "range", "abs", "min", "max", "round", "len", "enumerate", "zip", "sum",
            "list", "tuple", "dict", "set"}
NUMPY = {"array", "linspace", "sin", "cos", "sqrt", "clip", "pi", "arctan2", "sign", "copysign", "hypot"}
CONTAINER_METHODS = {"append", "extend", "pop", "insert", "clear", "copy", "keys",
                     "values", "items", "get", "format", "join", "strip", "lower", "upper"}
FUNCTIONS = SHAPES | ANIMATIONS | MATH | BUILTINS | (NUMPY - {"pi"}) | {"linear", "smooth", "Text", "MarkupText"}
BLOCKED_SYNTAX = {"While", "Lambda", "Try", "With", "AsyncFor", "Await"}
BLOCKED_CALLS = {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr",
                 "globals", "locals", "input", "breakpoint", "os", "subprocess"}
UPDATE_APIS = {"always_redraw", "add_updater", "ValueTracker"}
UPDATE_GUIDANCE = "use deterministic self.play with AnimationGroup or LaggedStart"
METHODS_WITH_TARGET = {"generate_target"}
BLOCKED_ATTRIBUTES = {"background_color", "get_area", "camera", "config"}
METHODS = set("""play wait add remove move_to shift scale stretch rotate next_to align_to
to_edge set_color set_fill set_stroke set_opacity set_z_index arrange copy
get_center get_left get_right get_top get_bottom get_start get_end point_from_proportion
set_points_as_corners set_points_smoothly make_smooth round_corners close_path c2p get_origin get_corner get_edge_center get_width get_height get_x get_y
become set_x set_y set_z scale_to_fit_width scale_to_fit_height arrange_in_grid
to_corner flip""".split()) | CONTAINER_METHODS | METHODS_WITH_TARGET
NODES = (ast.Module, ast.ImportFrom, ast.Import, ast.alias, ast.ClassDef, ast.FunctionDef, ast.arguments,
         ast.arg, ast.Expr, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Attribute, ast.Call,
         ast.keyword, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
         ast.USub, ast.UAdd, ast.Mod, ast.Pow, ast.FloorDiv, ast.AugAssign, ast.If, ast.IfExp,
         ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.BoolOp,
         ast.And, ast.Or, ast.Not, ast.ListComp, ast.comprehension, ast.Pass, ast.Return, ast.Dict, ast.Set, ast.Tuple, ast.List, ast.For, ast.Continue, ast.Break, ast.Starred, ast.Subscript, ast.Slice)
STANDARD_IMPORTS = "from manim import *\nimport math\nfrom math import pi, sin, cos, tan, sqrt, atan2, hypot, copysign\nimport numpy as np\nfrom numpy import sign, clip, linspace\n"

CONSTANTS = set("""ORIGIN UP DOWN LEFT RIGHT UL UR DL DR PI TAU DEGREES BLUE BLUE_A BLUE_B
BLUE_C BLUE_D BLUE_E RED RED_A RED_B RED_C RED_D RED_E WHITE BLACK GRAY GREY YELLOW
YELLOW_A GOLD GREEN TEAL PURPLE PINK ORANGE MAROON LIGHT_GRAY DARK_GRAY""".split())


def _label_tokens(text):
    def stem(word):
        if len(word) > 4 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            return word[:-1]
        return word
    return tuple(stem(w) for w in re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def fact_label_vocabulary(facts):
    phrases = [claim.get("statement", "") for claim in (facts or {}).get("claims", [])]
    phrases.extend((facts or {}).get("learning_objectives", []))
    return [text for text in phrases if isinstance(text, str) and text.strip()]


ELEMENTS = frozenset("""
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce
Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At
Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn
Nh Fl Mc Lv Ts Og
""".split())
BIOCHEMICAL_ABBREVIATIONS = frozenset({"ATP", "ADP", "AMP", "NAD", "NADH", "NADP", "NADPH", "FAD", "FADH2"})
FORMULA = re.compile(r"(?:[A-Z][a-z]?(?:[1-9][0-9]*)?)+(?:[+-])?")


def _label_allowed(label, labels, facts, compiled_labels=()):
    if not isinstance(label, str) or len(label.strip()) > 60 or any(c in label for c in "<>\n\r"):
        return False
    text = unicodedata.normalize("NFKC", label.strip()).replace("−", "-")
    if label in compiled_labels:
        return True
    if text in BIOCHEMICAL_ABBREVIATIONS:
        return True
    if len(text) <= 16 and FORMULA.fullmatch(text) and set(re.findall(r"[A-Z][a-z]?", text)) <= ELEMENTS:
        return True
    if any(c in text for c in "%°=") or re.search(r"[+-]?\d+(?:[.,]\d+)?\s+[^\W\d_]", text):
        return False
    tokens = _label_tokens(label)
    if not 1 <= len(tokens) <= 6:
        return False
    if any(text.casefold() == unicodedata.normalize("NFKC", declared.strip()).casefold() for declared in labels):
        return not text[0].isdigit()
    if any(c.isdigit() for c in text):
        return False
    corpus = fact_label_vocabulary(facts)
    if tokens in {("high",), ("low",)} or tokens in {_label_tokens(item) for item in labels}:
        return True
    return any(any(candidate[i:i+len(tokens)] == tokens for i in range(len(candidate)))
               for candidate in map(_label_tokens, corpus))


def _pure_helpers(helpers, *, methods=False):
    pure_calls = (MATH | BUILTINS | NUMPY) - {"set", "dict"}
    for function in helpers:
        if function.decorator_list or function.returns or function.args.kwonlyargs or any(
            arg.annotation for arg in function.args.args + function.args.posonlyargs
        ) or function.args.defaults or function.args.kw_defaults or function.args.vararg or function.args.kwarg:
            raise ValueError("Pure helper needs plain parameters and no decorators or defaults")
        nodes = list(ast.walk(function))
        lines = function.end_lineno - function.lineno + 1
        statements = sum(isinstance(node, ast.stmt) for node in nodes) - 1
        guidance = "Inline the coordinate list or split it into short numeric point expressions."
        if statements > 40 or lines > 55:
            raise ValueError(f"Pure helper {function.name} at line {function.lineno} has "
                             f"{statements} statements and {lines} lines; limits are 40 statements "
                             f"and 55 lines. {guidance}")
        if not any(isinstance(node, ast.Return) and node.value is not None
                   and not (isinstance(node.value, ast.Constant) and node.value.value is None)
                   for node in nodes):
            raise ValueError(f"Pure helper {function.name} at line {function.lineno} must return a "
                             f"computed value or point list ({lines} lines). {guidance}")
        locals_ = {x.id for x in nodes if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
        params = [arg.arg for arg in function.args.posonlyargs + function.args.args]
        if methods and (not params or params[0] != "self"):
            raise ValueError("Private Scene helper must begin with self")
        locals_.update(params[1:] if methods else params)
        if methods:
            locals_.discard("self")
        # Allow append only on a fresh list initialized directly in this function.
        assignments = [node for node in function.body if isinstance(node, ast.Assign)]
        local_lists = {target.id for node in assignments if isinstance(node.value, ast.List)
                       for target in node.targets if isinstance(target, ast.Name)}
        bound = [node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)]
        local_lists = {name for name in local_lists if name not in params and bound.count(name) == 1}
        calls = {node.func for node in nodes if isinstance(node, ast.Call)}
        for node in nodes:
            if isinstance(node, ast.Name) and node.id not in locals_ | pure_calls | {"math", "np"}:
                raise ValueError("Pure helper references external state: " + node.id)
            if isinstance(node, ast.Attribute) and not (
                isinstance(node.value, ast.Name) and node.value.id in {"math", "np"}
                and node.attr in (MATH if node.value.id == "math" else NUMPY)
                and isinstance(node.ctx, ast.Load)
            ) and not (
                node in calls and isinstance(node.value, ast.Name)
                and node.value.id in local_lists and node.attr == "append"
            ):
                raise ValueError("Pure helper cannot modify or inspect external objects")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in pure_calls:
                raise ValueError("Pure helper cannot call " + node.func.id)
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                raise ValueError("Pure helper cannot mutate argument containers")


UNKNOWN_LABEL_VALUE = object()
LABEL_REPAIR_GUIDANCE = "Pass literal strings or iterate over a constant list/tuple of declared short labels"


def _constant_label_value(node, values):
    if isinstance(node, ast.Constant) and type(node.value) in (str, int, float):
        return node.value
    if isinstance(node, ast.Name):
        return values.get(node.id, UNKNOWN_LABEL_VALUE)
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(UNKNOWN_LABEL_VALUE if isinstance(item, ast.List)
                     else _constant_label_value(item, values) for item in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        number = _constant_label_value(node.operand, values)
        if type(number) in (int, float):
            return -number if isinstance(node.op, ast.USub) else number
    if isinstance(node, ast.Subscript):
        sequence = _constant_label_value(node.value, values)
        index = _constant_label_value(node.slice, values)
        if isinstance(sequence, tuple) and type(index) is int and -len(sequence) <= index < len(sequence):
            return sequence[index]
    return UNKNOWN_LABEL_VALUE


def _label_loop_values(node, values, shadowed):
    result = _constant_label_value(node, values)
    if isinstance(result, tuple):
        return result
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in {"range", "enumerate"} - shadowed and not node.keywords):
        args = [_constant_label_value(arg, values) for arg in node.args]
        if node.func.id == "enumerate" and len(args) == 1 and isinstance(args[0], tuple):
            return tuple(enumerate(args[0]))
        if node.func.id == "range" and 1 <= len(args) <= 3 and all(type(arg) is int for arg in args):
            try:
                indices = range(*args)
                if len(indices) <= 128:
                    return indices
            except (ValueError, OverflowError):
                pass
    return (UNKNOWN_LABEL_VALUE,)


def _bound_names(node):
    return {part.id for part in ast.walk(node)
            if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}


def _bind_label_value(target, value, values, unsafe_sequences):
    if isinstance(target, ast.Name):
        values[target.id] = (UNKNOWN_LABEL_VALUE if isinstance(value, tuple) and target.id in unsafe_sequences
                             else value)
    elif isinstance(target, (ast.List, ast.Tuple)):
        items = value if isinstance(value, tuple) and len(value) == len(target.elts) else (
            UNKNOWN_LABEL_VALUE,) * len(target.elts)
        for child, item in zip(target.elts, items):
            _bind_label_value(child, item, values, unsafe_sequences)


def _validate_labels(entry, labels, facts, compiled_labels=()):
    parents = {child: parent for parent in ast.walk(entry) for child in ast.iter_child_nodes(parent)}
    builtins = {"Text", "MarkupText"}
    unsafe_sequences = set()
    for node, parent in parents.items():
        if not isinstance(node, ast.Name):
            continue
        if node.id in builtins and not (isinstance(parent, ast.Call) and parent.func is node):
            raise ValueError(f"Unsupported Manim label constructor reference {node.id} at line {node.lineno}")
        if not isinstance(node.ctx, ast.Load):
            continue
        if isinstance(parent, ast.Subscript) and parent.value is node:
            enclosing = parent
            while isinstance(parents.get(enclosing), ast.Subscript):
                enclosing = parents[enclosing]
            if not isinstance(enclosing.ctx, ast.Store):
                user = parents.get(enclosing)
                if isinstance(user, ast.Call) and isinstance(user.func, ast.Name) and user.func.id in builtins:
                    continue
                if isinstance(user, ast.keyword) and isinstance(parents.get(user), ast.Call):
                    call = parents[user]
                    if isinstance(call.func, ast.Name) and call.func.id in builtins:
                        continue
        if isinstance(parent, ast.For) and parent.iter is node:
            continue
        if (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name)
            and parent.func.id == "enumerate" and isinstance(parents.get(parent), ast.For)
            and parents[parent].iter is parent):
            continue
        unsafe_sequences.add(node.id)

    shadowed = _bound_names(entry)
    budget = 4096
    def inspect_expression(node, values):
        if isinstance(node, ast.ListComp):
            values = values.copy()
            for generator in node.generators:
                inspect_expression(generator.iter, values)
                for name in _bound_names(generator.target):
                    values[name] = UNKNOWN_LABEL_VALUE
                for condition in generator.ifs:
                    inspect_expression(condition, values)
            inspect_expression(node.elt, values)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in builtins:
            arg = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "text"), None)
            value = _constant_label_value(arg, values)
            if not _label_allowed(value, labels, facts, compiled_labels):
                expr = ast.unparse(arg) if arg is not None else "(missing text)"
                detail = expr if value is UNKNOWN_LABEL_VALUE else f"{value!r} from {expr}"
                raise ValueError(f"Unsupported Manim label at line {node.lineno}: {detail}. "
                                 f"{LABEL_REPAIR_GUIDANCE}. Allowed labels: {list(labels)!r}")
        for child in ast.iter_child_nodes(node):
            inspect_expression(child, values)

    def inspect_block(body, values):
        nonlocal budget
        for stmt in body:
            budget -= 1
            if budget < 0:
                raise ValueError("Static label analysis exceeded its bounded work limit. " + LABEL_REPAIR_GUIDANCE)
            if isinstance(stmt, ast.Assign):
                inspect_expression(stmt.value, values)
                value = _constant_label_value(stmt.value, values)
                # Do not propagate mutable aliases or rows taken out of another list.
                if isinstance(value, tuple) and not isinstance(stmt.value, (ast.List, ast.Tuple)):
                    value = UNKNOWN_LABEL_VALUE
                for target in stmt.targets:
                    inspect_expression(target, values)
                    _bind_label_value(target, value, values, unsafe_sequences)
            elif isinstance(stmt, ast.For):
                inspect_expression(stmt.iter, values)
                writes = _bound_names(stmt)
                if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                       and node.func.id in builtins for node in ast.walk(stmt)):
                    for item in _label_loop_values(stmt.iter, values, shadowed) or (UNKNOWN_LABEL_VALUE,):
                        local = values | {name: UNKNOWN_LABEL_VALUE for name in writes}
                        _bind_label_value(stmt.target, item, local, unsafe_sequences)
                        inspect_block(stmt.body, local)
                values.update(dict.fromkeys(writes, UNKNOWN_LABEL_VALUE))
                inspect_block(stmt.orelse, values.copy())
            elif isinstance(stmt, ast.If):
                inspect_expression(stmt.test, values)
                inspect_block(stmt.body, values.copy())
                inspect_block(stmt.orelse, values.copy())
                values.update(dict.fromkeys(_bound_names(stmt), UNKNOWN_LABEL_VALUE))
            else:
                inspect_expression(stmt, values)
                values.update(dict.fromkeys(_bound_names(stmt), UNKNOWN_LABEL_VALUE))

    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
           and node.func.id in builtins for node in ast.walk(entry)):
        inspect_block(entry.body, {})


def _validate_render_complexity(entry, helpers):
    """Reject statically measurable oversized geometry before launching Manim."""
    curves = {"set_points_smoothly", "set_points_as_corners"}
    constructors = SHAPES | {"Text", "MarkupText"}
    helper_shapes = {}

    def size(node, values):
        if isinstance(node, (ast.List, ast.Tuple)):
            return len(node.elts)
        if isinstance(node, ast.Name):
            return values.get(node.id)
        if isinstance(node, ast.ListComp):
            counts = [size(gen.iter, values) for gen in node.generators]
            return math_product(counts)
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            args = [_constant_label_value(arg, {}) for arg in node.args]
            if name == "range" and 1 <= len(args) <= 3 and all(type(arg) is int for arg in args):
                try:
                    return len(range(*args))
                except (OverflowError, ValueError):
                    return 121
            if name == "linspace":
                count = next((_constant_label_value(kw.value, {}) for kw in node.keywords if kw.arg == "num"),
                             args[2] if len(args) >= 3 else 50)
                return count if type(count) is int and count >= 0 else None
            if name in {"list", "tuple", "enumerate", "array"} and len(node.args) == 1:
                return size(node.args[0], values)
            return helper_shapes.get(name)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = size(node.left, values), size(node.right, values)
            return left + right if left is not None and right is not None else None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for seq, multiplier in ((node.left, node.right), (node.right, node.left)):
                count = _constant_label_value(multiplier, {})
                length = size(seq, values)
                if type(count) is int and length is not None:
                    return length * max(0, count)
        return None

    def math_product(counts):
        result = 1
        for count in counts:
            if count is None:
                return None
            result *= count
        return result

    def inspect(node, values, multiplier):
        if isinstance(node, ast.FunctionDef):
            return 0
        if isinstance(node, ast.For):
            count = size(node.iter, values)
            loop_values = values.copy()
            for name in _bound_names(node.target):
                loop_values.pop(name, None)
            body = block(node.body, loop_values, multiplier * (count if count is not None else 1))
            values.update({name: None for name in _bound_names(node)})
            return inspect(node.iter, values, multiplier) + body + block(node.orelse, values, multiplier)
        if isinstance(node, ast.If):
            count = inspect(node.test, values, multiplier)
            count += max(block(node.body, values.copy(), multiplier), block(node.orelse, values.copy(), multiplier))
            values.update({name: None for name in _bound_names(node)})
            return count
        if isinstance(node, ast.ListComp):
            count = size(node, values)
            return inspect(node.elt, values, multiplier * (count if count is not None else 1))
        count = 0
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in constructors:
                count += multiplier
            if isinstance(func, ast.Attribute) and func.attr == "copy":
                count += multiplier
            if node.args and isinstance(func, ast.Attribute) and func.attr in curves:
                vertices = size(node.args[0], values)
                if vertices is not None and vertices > 64:
                    raise ValueError(f"Manim curve exceeds 64 vertices at line {node.lineno}: {vertices}")
        count += sum(inspect(child, values, multiplier) for child in ast.iter_child_nodes(node))
        if isinstance(node, ast.Assign):
            length = size(node.value, values)
            for target in node.targets:
                for name in _bound_names(target):
                    values[name] = length if isinstance(target, ast.Name) else None
        return count

    def block(statements, values, multiplier):
        return sum(inspect(stmt, values, multiplier) for stmt in statements)

    for function in helpers:
        for stmt in function.body:
            if (isinstance(stmt, ast.For) and not stmt.orelse and len(stmt.body) == 1
                and isinstance(stmt.body[0], ast.Expr) and isinstance(stmt.body[0].value, ast.Call)):
                call = stmt.body[0].value
                if isinstance(call.func, ast.Attribute) and call.func.attr == "append" and isinstance(call.func.value, ast.Name):
                    name = call.func.value.id
                    count = size(stmt.iter, {})
                    if count is not None:
                        helper_shapes[function.name] = (name, count)
            if isinstance(stmt, ast.Return) and stmt.value is not None:
                estimate = helper_shapes.pop(function.name, None)
                helper_shapes[function.name] = (estimate[1] if estimate and isinstance(stmt.value, ast.Name)
                                                and stmt.value.id == estimate[0] else size(stmt.value, {}))
    helper_shapes = {name: count for name, count in helper_shapes.items() if type(count) is int}
    count = block(entry.body, {}, 1)
    if count > 120:
        raise ValueError(f"Manim construction exceeds 120 Mobjects: estimated {count}; reuse objects and reduce loops")


def validate_manim(code, labels=(), facts=None):
    from .diagram_compiler import CompiledDiagram
    if isinstance(code, CompiledDiagram):
        labels = (*labels, *code.labels)
    tree = ast.parse(code)
    for node in ast.walk(tree):
        names = ([node.id] if isinstance(node, ast.Name) else [node.attr] if isinstance(node, ast.Attribute)
                 else [alias.name for alias in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else [])
        for name in names:
            if name in UPDATE_APIS:
                raise ValueError(f"Unsupported Manim API: {name}; {UPDATE_GUIDANCE}")
    imports = [node for node in tree.body if isinstance(node, (ast.ImportFrom, ast.Import))]
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    _pure_helpers(helpers)
    helper_names = {node.name for node in helpers}
    if (len(helper_names) != len(helpers) or any(name.startswith("__") for name in helper_names)
        or helper_names & (FUNCTIONS | BLOCKED_CALLS | {"np", "math", "Scene"})):
        raise ValueError("Invalid or conflicting pure helper name")
    if (len(classes) != 1 or len(tree.body) != len(imports) + len(helpers) + 1
        or sum(getattr(node, "module", None) == "manim" for node in imports) != 1
        or not 1 <= len(imports) <= 6 or tree.body[-1] is not classes[0]):
        raise ValueError("Expected Manim imports followed by one Scene class")
    for imported in imports:
        if isinstance(imported, ast.Import):
            if len(imported.names) != 1 or (imported.names[0].name, imported.names[0].asname) not in {
                ("numpy", "np"), ("math", None)
            }:
                raise ValueError("Only allowed Manim, math and numpy symbols can be imported")
            continue
        symbols = NUMPY if imported.module == "numpy" else MATH if imported.module == "math" else (
            SHAPES | ANIMATIONS | CONSTANTS | {"Scene", "*", "linear", "smooth", "Text", "MarkupText"}
            if imported.module == "manim" else set()
        )
        if imported.level or any(token.asname or token.name not in symbols for token in imported.names):
            raise ValueError("Unsupported import from " + str(imported.module) + ": " +
                             ", ".join(token.name for token in imported.names if token.asname or token.name not in symbols))
    scene = classes[0]
    if (scene.decorator_list or scene.keywords or len(scene.bases) != 1
        or not isinstance(scene.bases[0], ast.Name) or scene.bases[0].id != "Scene"
        or any(not isinstance(method, ast.FunctionDef) for method in scene.body)):
        raise ValueError("Expected one class extending Scene with a construct method")
    entries = [method for method in scene.body if method.name == "construct"]
    if (len(entries) != 1 or entries[0].decorator_list or entries[0].returns
        or ast.unparse(entries[0].args) != "self"):
        raise ValueError("Expected exactly construct(self) without decorators")
    entry = entries[0]
    nested = [stmt for stmt in entry.body if isinstance(stmt, ast.FunctionDef)]
    _pure_helpers(nested)
    nested_names = {node.name for node in nested}
    if (len(nested_names) != len(nested) or nested_names & helper_names
        or nested_names & (FUNCTIONS | BLOCKED_CALLS | {"np", "math", "Scene", "self"})
        or any(name.startswith("__") for name in nested_names)):
        raise ValueError("Invalid or conflicting nested pure helper name")
    external_names = (MATH | BUILTINS | NUMPY | {"math", "np"}) & _bound_names(entry)
    if nested and external_names:
        raise ValueError("A pure nested helper cannot capture shadowed numeric names")
    helper_names |= nested_names
    scene_helpers = [method for method in scene.body if method is not entry]
    scene_names = {method.name for method in scene_helpers}
    if len(scene_names) != len(scene_helpers) or any(
        not re.fullmatch(r"_[A-Za-z][A-Za-z0-9_]*", name) or name.startswith("_audit")
        for name in scene_names
    ):
        raise ValueError("Use unique private names for pure Scene helpers")
    _pure_helpers(scene_helpers, methods=True)
    private_calls = {node.func for node in ast.walk(entry) if isinstance(node, ast.Call)}
    generated_targets = {
        node.func.value.id for node in ast.walk(entry)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "generate_target" and isinstance(node.func.value, ast.Name)
        and node.func.value.id != "self"
    }
    for node in ast.walk(tree):
        if type(node).__name__ in BLOCKED_SYNTAX or not isinstance(node, NODES):
            raise ValueError("Unsupported Manim syntax: " + type(node).__name__)
        if isinstance(node, ast.Name) and (node.id in BLOCKED_CALLS or (
            node.id.startswith("_") and node.id != "_" and (node.id not in helper_names or not isinstance(node.ctx, ast.Load))
        )):
            raise ValueError("Unsupported Manim name: " + node.id)
        if isinstance(node, ast.Attribute):
            namespace = node.value.id if isinstance(node.value, ast.Name) else None
            allowed = {"np": NUMPY, "math": MATH}.get(namespace, METHODS | {"animate", "target"})
            if namespace == "self" and node in private_calls:
                allowed = allowed | scene_names
            paired_store = node.attr == "target" and namespace in generated_targets
            if node.attr == "target" and isinstance(node.ctx, ast.Store) and not paired_store:
                raise ValueError("Assign .target only on a named object paired with generate_target()")
            if (node.attr in BLOCKED_ATTRIBUTES or node.attr not in allowed
                or isinstance(node.ctx, ast.Store) and not paired_store):
                raise ValueError("Unsupported Manim API: " + node.attr)
        if isinstance(node, ast.comprehension) and node.is_async:
            raise ValueError("Unsupported Manim syntax: async comprehension")
        if isinstance(node, (ast.ImportFrom, ast.Import)) and node not in imports:
            raise ValueError("Only top-level imports are allowed")
        if isinstance(node, ast.FunctionDef) and node is not entry and node not in helpers + scene_helpers + nested:
            raise ValueError("Place pure nested helpers directly inside construct")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in FUNCTIONS | helper_names:
                raise ValueError("Unsupported Manim call: " + node.func.id)
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise ValueError("Unsupported computed call")
            if any(arg.arg is None for arg in node.keywords):
                raise ValueError("Unsupported keyword expansion")
        numeric = {"include_numbers", "numbers_to_include"}
        if isinstance(node, ast.keyword) and node.arg in numeric:
            if not isinstance(node.value, ast.Constant) or node.value.value is not False:
                raise ValueError("Unsupported numerical axis labels")
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in numeric:
                    if not isinstance(v, ast.Constant) or v.value is not False:
                        raise ValueError("Unsupported numerical axis labels")
    _validate_labels(entry, labels, facts, code.numeric_labels if isinstance(code, CompiledDiagram) else ())
    _validate_render_complexity(entry, helpers + scene_helpers + nested)
    return scene.name


def sanitize_python_code(code):
    """Extract one Python body from a possible explanatory transport envelope."""
    fence = chr(96) * 3
    lines = code.strip().splitlines()
    opening = next((i for i, line in enumerate(lines)
                    if line.strip().casefold() in {fence, fence+"py", fence+"python"}), None)
    if opening is not None and opening < len(lines)-1:
        closing = next((i for i in range(opening+1, len(lines)) if lines[i].strip() == fence), len(lines))
        if any(line.strip().startswith(fence) for line in lines[closing+1:]):
            raise ValueError("Multiple code blocks are ambiguous")
        lines = lines[opening+1:closing]
    else:
        first = next((i for i, line in enumerate(lines) if re.match(r"^(from |import |class |def )", line)), 0)
        if first and any(line.strip().startswith(("@", "#!")) for line in lines[:first]):
            raise ValueError("Executable leading content cannot be discarded")
        lines = lines[first:]
        if lines and lines[-1].strip() == fence:
            lines.pop()
        while (lines and re.match(r"^[A-Za-z][A-Za-z -]{4,}[.!:]$", lines[-1])
               and not re.match(r"^(return|import|from|raise|assert|yield)\b", lines[-1])):
            lines.pop()
    result = "\n".join(lines).strip("\n")
    if not result:
        raise ValueError("No Python code body found")
    if lines and lines[-1].strip() == "}":
        try:
            ast.parse(result)
        except SyntaxError as error:
            if error.msg == "unmatched '}'" and error.lineno == len(result.splitlines()):
                candidate = "\n".join(lines[:-1]).rstrip()
                try:
                    tree = ast.parse(candidate)
                except SyntaxError:
                    pass
                else:
                    if any(isinstance(node, ast.ClassDef) and any(
                        isinstance(method, ast.FunctionDef) and method.name == "construct"
                        for method in node.body
                    ) for node in tree.body):
                        result = candidate
    return result + "\n"


unwrap_code_fence = sanitize_python_code


def normalized_code_sha256(code):
    clean = sanitize_python_code(code)
    try:
        normalized = ast.dump(ast.parse(clean), include_attributes=False)
    except SyntaxError:
        normalized = clean
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def render_error(stderr):
    clear = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", stderr)
    diagnoses = [line.strip(" │") for line in clear.splitlines()
                 if re.match(r"^\s*\w*(?:Error|Exception):", line.strip(" │"))]
    return diagnoses[-1] if diagnoses else clear[-1100:]


def annotation_primitives(objects, safe_box):
    from math import hypot

    def contains(box, point, margin=0):
        x, y = point
        return box[0]-margin <= x <= box[2]+margin and box[1]-margin <= y <= box[3]+margin

    def distance(point, start, end):
        dx, dy = end[0]-start[0], end[1]-start[1]
        length = dx*dx + dy*dy
        fraction = max(0, min(1, ((point[0]-start[0])*dx + (point[1]-start[1])*dy)/length)) if length else 0
        return hypot(point[0]-start[0]-fraction*dx, point[1]-start[1]-fraction*dy)

    area = (safe_box[2]-safe_box[0]) * (safe_box[3]-safe_box[1])
    labels, markers, containers, lines = [], [], [], []
    for item in objects:
        obj = item.get("object")
        classes = {cls.__name__ for cls in type(obj).__mro__}
        box = item["box"]
        width, height = box[2]-box[0], box[3]-box[1]
        if item["kind"] == "text":
            labels.append(item)
        elif item["kind"] == "shape" and "Line" in classes and "DashedLine" not in classes:
            lines.append((item, obj.get_start()[:2].tolist(), obj.get_end()[:2].tolist()))
        elif item["kind"] == "shape":
            if (classes & {"Dot", "Circle", "Ellipse", "Polygon", "Rectangle", "RegularPolygram"}
                and 0 < width * height <= .003 * area and max(width, height) <= .65):
                markers.append(item)
            if width * height >= .05 * area and (item.get("closed_outline") or classes & {"RoundedRectangle", "VMobject"}):
                containers.append(item)
    return labels, markers, containers, lines, contains, distance


def inspect_particle_text(objects, safe_box, time_s):
    """Check every sampled frame, including the last resting pose."""
    if __package__:
        from ..canvas_geometry import intersection, padded
    else:
        from canvas_geometry import intersection, padded

    labels, markers, containers, _, _, _ = annotation_primitives(objects, safe_box)
    zones = [(label, padded(label["box"])) for label in labels]
    if containers:
        main = max(containers, key=lambda item: intersection(item["box"], item["box"]))["box"]
        for side in (0, 2):
            rail = [(label, box) for label, box in zones
                    if (box[2] <= main[0] if side == 0 else box[0] >= main[2])]
            if len(rail) >= 2:
                boxes = [box for _, box in rail]
                bounds = [min(box[0] for box in boxes), min(box[1] for box in boxes),
                          max(box[2] for box in boxes), max(box[3] for box in boxes)]
                zones.append(({"name": "left label rail" if side == 0 else "right label rail",
                               "box": bounds}, bounds))
    issues = []
    for marker in markers:
        box = marker["box"]
        for label, expanded in zones:
            if label["name"].endswith(" label rail") and marker.get("active_transit"):
                continue
            overlap = intersection(box, expanded)
            if overlap > 1e-9:
                issues.append({
                    "type": "particle_text_overlap", "time_s": round(time_s, 4),
                    "objects": [marker["name"], label["name"]],
                    "boxes": [box, label["box"]], "padded_text_box": expanded,
                    "particle_intersection_fraction": round(overlap / intersection(box, box), 5),
                    "actionable_fix": "Move the particle and its swept path outside the expanded label box or rail.",
                })
    return issues


def leader_anchor_fills(scene, objects):
    """Include faint fills for anchoring only, below the base probe's visibility cutoff."""
    seen = {id(item.get("object")) for item in objects}
    pending = list(scene.mobjects)
    while pending:
        obj = pending.pop()
        if isinstance(obj, (Text, MarkupText)):
            continue
        pending.extend(obj.submobjects)
        if (id(obj) not in seen and isinstance(obj, VMobject) and obj.has_points()
                and max(obj.get_fill_opacities(), default=0) > .05):
            seen.add(id(obj))
            yield {"kind": "shape", "object": obj, "box": shape_box(obj)}


def filled_anchor_segments(obj):
    """Approximate closed Manim cubic subpaths, retaining their winding directions."""
    from numpy import allclose

    if max(obj.get_fill_opacities(), default=0) <= .05 or not any(obj.get_fill_color().to_rgb() > .01):
        return []
    segments = []
    for path in obj.get_subpaths():
        if not allclose(path[0], path[-1], atol=1e-5, rtol=0):
            continue
        for a, b, c, d in obj.get_cubic_bezier_tuples_from_points(path):
            points = [a[:2]]
            for i in range(1, 8):
                t = i / 8
                u = 1 - t
                points.append((a*u**3 + 3*b*u*u*t + 3*c*u*t*t + d*t**3)[:2])
            points.append(d[:2])
            segments.extend(zip(points, points[1:]))
    return segments


def inside_anchor_fill(point, segments, distance):
    """Nonzero winding, so holes in a compound filled path remain empty."""
    winding = 0
    x, y = point
    for start, end in segments:
        if distance(point, start, end) <= 1e-6:
            return False
        x0, y0 = start
        x1, y1 = end
        side = (x1-x0)*(y-y0) - (y1-y0)*(x-x0)
        if y0 <= y < y1 and side > 0:
            winding += 1
        elif y1 <= y < y0 and side < 0:
            winding -= 1
    return winding != 0


def inspect_annotation_layout(objects, safe_box, time_s, base_issues, faint_fills=()):
    from itertools import combinations
    if __package__:
        from ..canvas_geometry import _segment_intersects, intersection
    else:
        from canvas_geometry import _segment_intersects, intersection

    labels, markers, containers, lines, contains, distance = annotation_primitives(objects, safe_box)
    issues = []

    def issue(kind, owner, line, target, advice, obstacle=None):
        items = [owner, line] + ([obstacle] if obstacle else [])
        issues.append({"type": kind, "time_s": round(time_s, 4),
                       "objects": [item["name"] for item in items],
                       "boxes": [item["box"] for item in items], "target_endpoint": target,
                       "actionable_fix": advice})

    def is_chamber_fill(item):
        obj = item.get("object")
        classes = {cls.__name__ for cls in type(obj).__mro__}
        return ("Rectangle" in classes and "RoundedRectangle" not in classes
                and item["kind"] == "shape" and obj.get_fill_opacity() > 0
                and (obj.get_stroke_width() == 0 or obj.get_stroke_opacity() < .22))

    fills = []
    for container in containers:
        box = container["box"]
        nested = [item for item in objects if is_chamber_fill(item)
                  and all(box[i] < item["box"][i] if i < 2 else box[i] > item["box"][i] for i in range(4))
                  and not any(intersection(item["box"], label["box"]) > 0 for label in labels)]
        for left, right in combinations(nested, 2):
            if intersection(left["box"], right["box"]) <= 1e-8:
                fills.extend((container["name"], item["name"]) for item in (left, right))
    issues.extend(item for item in base_issues
                  if not (item["type"] == "auxiliary_box_border_overlap" and tuple(item["objects"]) in fills))

    leaders = []
    anchor_objects = [*objects, *faint_fills]
    faint_ids = {id(item) for item in faint_fills}
    fill_segments = {}
    line_ids = {id(item) for item, _, _ in lines}
    for line, start, end in lines:
        if line.get("role") != "leader":
            continue
        matches = []
        for label in labels:
            box = label["box"]
            for near, far in ((start, end), (end, start)):
                if contains(box, near, .45) and not contains(box, far, .12):
                    closest = [max(box[0], min(box[2], near[0])), max(box[1], min(box[3], near[1]))]
                    gap = distance(near, closest, closest)
                    matches.append((gap, label, near, far))
        if not matches:
            continue
        _, owner, near, far = min(matches, key=lambda match: match[0])
        leaders.append((line, owner, near, far))
        anchored = False
        for item in anchor_objects:
            if item["kind"] not in {"shape", "arrow"} or id(item) in line_ids:
                continue
            box = item["box"]
            if not contains(box, far, .25):
                continue
            obj = item.get("object")
            if item["kind"] == "arrow":
                if distance(far, item["start"], item["end"]) <= .25:
                    anchored = True
                    break
                continue
            # A canvas-covering backdrop is not a target.
            if box[0] <= safe_box[0] and box[1] <= safe_box[1] and box[2] >= safe_box[2] and box[3] >= safe_box[3]:
                continue
            if id(item) not in fill_segments:
                fill_segments[id(item)] = filled_anchor_segments(obj) if obj is not None else []
            fill_outline = fill_segments[id(item)]
            segments = item.get("outline_segments") or fill_outline or item.get("closed_outline")
            if not segments and obj is not None and id(item) not in faint_ids:
                points = [obj.point_from_proportion(i / 32)[:2] for i in range(33)]
                segments = list(zip(points, points[1:]))
            if (any(distance(far, start, end) <= .25 for start, end in segments or [])
                or (contains(box, far) and inside_anchor_fill(far, fill_outline, distance))):
                anchored = True
                break
        if not anchored:
            issue("dangling_leader_line", owner, line, far, "Attach the target endpoint to visible geometry.")
        for label in labels:
            if label is not owner and _segment_intersects(near, far, label["box"], inset=0):
                issue("leader_line_text_or_cross_overlap", owner, line, far, "Reroute the leader away from other lettering.", label)
        for marker in markers:
            if (not marker.get("active_transit") and not contains(marker["box"], far, .04)
                and _segment_intersects(near, far, marker["box"], inset=0)):
                issue("leader_line_crosscut_container", owner, line, far, "Place the label on the nearest rail and clear the non-target particle.", marker)
        for container in containers:
            box = container["box"]
            middle = (box[0]+box[2])/2
            if ((near[0] <= box[0] and far[0] > middle+.08 or near[0] >= box[2] and far[0] < middle-.08)
                and contains(box, far, .25)):
                issue("leader_line_crosscut_container", owner, line, far, "Place the label on the nearest exterior rail.", container)
    for (line, owner, a, b), (other, _, c, d) in combinations(leaders, 2):
        def turn(p, q, r):
            return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
        if (turn(a,b,c)*turn(a,b,d) <= 0 and turn(c,d,a)*turn(c,d,b) <= 0
            and all(max(min(a[i],b[i]),min(c[i],d[i])) <= min(max(a[i],b[i]),max(c[i],d[i])) for i in (0,1))):
            issue("leader_line_text_or_cross_overlap", owner, line, b, "Route leaders independently without intersecting.", other)
    return issues


def preflight_diagram_contract(ir, scene, *, complete_labels=False, facts=None):
    """Bind verified scene declarations before generation reaches the renderer."""
    from .diagram_ir import identity, numeric_phrases, validate_diagram_ir

    contract = scene.get("observable_contract", {})
    declarations = [contract, scene.get("states", []), scene.get("entity_style_guide", [])]
    rows = [contract, *scene.get("states", []), *scene.get("entity_style_guide", [])]
    clauses = [value for row in rows if isinstance(row, dict) for key, value in row.items()
               if isinstance(value, str) and key not in {"id", "state_id"}]
    signals = r"\b(?:trace|curve|axes|line graph|plot|indicator|bar|meter|gauge|scale|ticks?)\b"
    positive = [clause for clause in clauses if re.search(signals, clause, re.I)
                and not re.search(r"\b(?:no|without)\s+(?:a |any )?" + signals, clause, re.I)]
    # A qualitative moving level marker is an instrument. A free particle or object
    # also called a marker does not, on its own, authorize an extra plot.
    level_marker = any(re.search(r"\bmarker\b.{0,60}\b(?:threshold|level|peak)\b|"
                                 r"\b(?:threshold|level)\b.{0,30}\bmarker\b", clause, re.I)
                       for clause in clauses if not re.search(r"\b(?:no|without)\b.{0,24}\bmarker\b", clause, re.I))
    required_trace = bool(positive) or level_marker
    indicator = level_marker or any(re.search(r"\b(?:indicator|bar|meter|gauge)\b", clause, re.I) for clause in positive)
    claim_ids = set(contract.get("claim_ids", ()))
    claims = [row for row in (facts or {}).get("claims", []) if row.get("id") in claim_ids]
    def texts(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for item in value:
                yield from texts(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key not in {"id", "state_id", "claim_ids", "color", "forbidden_errors"}:
                    yield from texts(item)

    strings = texts([*declarations, scene.get("title", ""), scene.get("diagram_labels", []), claims])
    numbers = set().union(*(numeric_phrases(item) for item in strings))
    if isinstance(ir, dict) and clauses and not required_trace and "state_trace" in ir:
        ir = {key: value for key, value in ir.items() if key != "state_trace"}
    ir = validate_diagram_ir(ir, numbers=numbers)
    if ir["archetype"] == "unsupported":
        return ir
    required_spans = (contract.get("presentation") or {}).get("spanning_entities", [])
    channels = {identity(row[key]) for row in ir.get("channels", []) for key in ("id", "label")}
    missing_spans = [label for label in required_spans if identity(label) not in channels]
    if missing_spans:
        raise ValueError("IR contract preflight: missing divider-spanning channels: " + ", ".join(missing_spans))
    if indicator and "state_trace" in ir:
        ir["state_trace"]["display"] = "indicator"
    structures = [*ir.get("compartments", []), *ir.get("channels", [])]
    if "barrier" in ir:
        structures.append(ir["barrier"])
    declared = {}
    for row in structures:
        name = identity(row["label"])
        if name in declared and any(identity(label) == name for label in scene.get("diagram_labels", ())):
            raise ValueError(f"callouts: ambiguous structural label {row['label']!r}")
        declared[name] = row["id"]
    callouts = ir["callouts"]
    visible = {(row["target_id"], identity(row["text"])) for row in callouts}
    missing = [(declared[name], label) for label in dict.fromkeys(scene.get("diagram_labels", ()))
               if (name := identity(label)) in declared and (declared[name], name) not in visible]
    errors = []
    if required_trace and "state_trace" not in ir:
        errors.append("missing state_trace required by observable contract")
    if missing:
        if complete_labels and not errors and len(callouts)+len(missing) <= 6:
            ir = validate_diagram_ir(ir | {"callouts": [*callouts, *(
                {"target_id": key, "text": label, "appear_frac": 0} for key, label in missing)]}, numbers=numbers)
        else:
            errors.append("missing structure callouts: " + ", ".join(label for _, label in missing))
    scene_labels = {identity(label) for label in scene.get("diagram_labels", ())}
    structural_ids = set(declared.values())
    for callout in ir["callouts"]:
        if (callout["target_id"] in structural_ids and callout["appear_frac"] <= .12
            and identity(callout["text"]) in scene_labels):
            callout["appear_frac"] = 0.
    if errors:
        raise ValueError("IR contract preflight: " + " | ".join(errors))
    return ir


def render_diagram(code, folder, labels=(), facts=None, scene=None):
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "lesson.py"
    original = code
    code = unwrap_code_fence(code)
    if original.strip() != code.strip():
        (folder / "lesson_transport.txt").write_text(original, encoding="utf-8")
    script.write_text(code, encoding="utf-8")
    from .diagram_compiler import CompiledDiagram
    name = validate_manim(original if isinstance(original, CompiledDiagram) else code, labels, facts)
    sandbox = Path(os.environ.get("BIOVIDEO_SANDBOX", "/autodl-tmp/code2biovideo/sandbox_exec.py"))
    if not sandbox.is_file():
        raise RuntimeError("The existing Manim sandbox launcher is required")
    runtime_script = folder / "runtime_lesson.py"
    declaration = original.declaration if isinstance(original, CompiledDiagram) else {}
    relations, leaders = [], {}
    if declaration and scene is not None:
        from ..review.scene_relations import compiled_relations
        relations = getattr(original, "resolved_relations", None)
        if relations is None:
            relations = compiled_relations(scene, declaration)
        leaders = original.leader_bindings
    if scene is not None and isinstance(original, CompiledDiagram) and original.audit_targets:
        # Add stable bindings only to trusted compiler output, after AST validation.
        bindings = ", ".join(f"{key!r}: ({value[0]!r}, {value[1]!r}, {key})"
                             for key, value in original.audit_targets.items())
        code = code.replace("        self.add(", "        self._audit_objects = {" + bindings +
                            "}\n        self.add(", 1)
    if getattr(original, "flow_registry", None):
        shutil.copyfile(Path(__file__).with_name("flow_scene.py"), runtime_script)
    else:
        runtime_script.write_text(STANDARD_IMPORTS + code, encoding="utf-8")
    sandbox_script = runtime_script
    if scene is not None:
        for filename in ("canvas_geometry.py", "canvas_probe.py", "render_relations.py", "paint_overlap.py"):
            source = Path(__file__).parent if filename != "canvas_geometry.py" else Path(__file__).parents[1]
            shutil.copyfile(source / filename, folder / filename)
        # Extend the trusted sandbox probe before the authored scene is imported.
        with (folder / "canvas_probe.py").open("a", encoding="utf-8") as audit_source:
            audit_source.write("\n\n" + "\n\n".join(map(getsource, (
                annotation_primitives, inspect_particle_text, leader_anchor_fills,
                filled_anchor_segments, inside_anchor_fill, inspect_annotation_layout,
            ))) + """
_base_inspect_frame = inspect_frame


_base_drawing_objects = drawing_objects


class AnnotationObjects(list):
    pass


def drawing_objects(scene):
    objects = AnnotationObjects(_base_drawing_objects(scene))
    objects.faint_anchor_fills = list(leader_anchor_fills(scene, objects))
    return objects


def inspect_frame(objects, safe_box, time_s):
    base = _base_inspect_frame(objects, safe_box, time_s)
    return (inspect_annotation_layout(objects, safe_box, time_s, base, objects.faint_anchor_fills)
            + inspect_particle_text(objects, safe_box, time_s))
""")
        # Trusted executor, not part of any untrusted model response.
        sandbox_script = folder / "audited_lesson.py"
        sandbox_script.write_text(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).parent))\n"
            f"from runtime_lesson import {name} as OriginalScene\nfrom canvas_probe import CanvasAuditMixin\n"
            f"class {name}(CanvasAuditMixin, OriginalScene):\n    pass\n", encoding="utf-8")
        (folder / "model_lesson.py").write_text(code, encoding="utf-8")
    for phase, quality, fps, dimensions in (
        ("probe", "-ql", 15, "426,240"), ("render", "-qm", 30, "1280,720")
    ):
        if scene is not None:
            (folder / "canvas_audit_settings.json").write_text(json.dumps({
                "phase": phase, "duration": scene["duration"], "states": scene.get("states", []),
                "structure_palette": scene.get("entity_style_guide", []) if phase == "render" and not declaration else [],
                "allowed_projection": scene.get("observable_contract", {}).get("allowed_projection", []),
                "declaration": declaration if phase == "render" else {},
                "relations": relations if phase == "render" else [],
                "leaders": leaders if phase == "render" else {},
            }), encoding="utf-8")
        try:
            output = subprocess.run(
                [sys.executable, str(sandbox), str(folder), "manim", quality, "--fps", str(fps),
                 "--resolution", dimensions, "--disable_caching", "--media_dir", phase, sandbox_script.name, name],
                capture_output=True, timeout=(75 if isinstance(original, CompiledDiagram) else 30) if phase == "probe" else 150,
            )
        except TimeoutExpired as error:
            (folder / (phase + ".log")).write_bytes((error.stdout or b"") + (error.stderr or b""))
            raise RuntimeError(f"Manim {phase} timed out after {error.timeout} seconds. "
                               "Reduce the number of independent objects, curve vertices and concurrent animations. "
                               "Use standard transforms and reuse visible geometry.") from error
        (folder / (phase + ".log")).write_bytes(output.stdout + output.stderr)
        if output.returncode:
            detail = output.stderr.decode(errors="replace")
            if "PermissionError: [Errno 13]" in detail:
                raise PermissionError(render_error(detail))
            raise RuntimeError(render_error(detail))
        if scene is not None and not (folder / (phase + "_canvas_l0.json")).is_file():
            raise RuntimeError("Manim geometry audit output missing; do not release")
        path = next((folder / phase).rglob(name + ".mp4"), None)
        if path is None:
            raise RuntimeError("Manim produced no MP4 in " + phase)
        probe(path)
    final = folder / "diagram_raw.mp4"
    shutil.copyfile(path, final)
    return final


def diagram_prompt(labels=None):
    nodes = ", ".join(x.__name__ for x in NODES)
    literals = "See the input scene diagram_labels." if labels is None else repr(list(labels))
    return f"""Return exactly one JSON object {{code: string}} with a complete Python scene.
Put raw Python in the string, with no Markdown fences or explanations. Aim for 45–85
lines; prefer simple shapes, bounded loops, and a small number of animations.
TEXT ALLOWLIST for this scene: {literals}
Each Text uses a short declared or directly fact-grounded string. Use a string
literal, a local constant, or a bounded loop over a constant list/tuple or its
constant indices. Use literal labels before placing them. Matching is case-insensitive and permits ordinary singular/plural variations. Do not invent
labels, numbers, units, ratios, rates or numbered axis ticks.
If the planned condition label is needed, it is already a timed overlay; no Text call.
If repairing a reported nonallowlisted Text, replace it with an exact allowed label,
or omit that Text if it repeats a condition or adds no new meaning. Keep the objects
and mechanism visible. Do not re-submit the same rejected syntax or disallowed label.
Use one Scene class with construct(self), beginning with from manim import *.
Start from the standard imports from manim import *, import math, and import numpy as np.
Short pure numeric helpers may be top-level or private Scene methods such as _point.
Private methods have self as their first parameter and never access self or outside
state in their body. A numeric helper may append points to a fresh local list,
must return its computed value or points, and may use up to 40 statements and
55 lines. The same rules allow a pure helper defined directly inside construct
with no captures, external state or object calls. Use bounded loops. Lambdas,
helper classes, file and system operations are blocked. The sandbox preloads pi, sin, cos, tan, sqrt
from math and numpy as np, including sign, clip and linspace from numpy.
For independent particle paths use deterministic coordinate lists or bounded arithmetic indexed by particle and beat.
Keep poses reproducible. The numpy.random API and RandomState are unavailable.
Every point/vector has three numeric coordinates
[x, y, 0], even in a flat 2D scene. If using an array constructor use np.array only
after import numpy as np, or explicitly import the allowed function. Never unpack
**kwargs or *args in a function, method or constructor call. Pass all values as
explicit positional or named arguments. Do not include a trailing token or extra brace.
Optionally use from math import {', '.join(sorted(MATH))} (choose needed names);
numpy may be imported as np or with from numpy import <name> using only
{', '.join(sorted(NUMPY))}. All other imports are blocked.
Draw the observable action directly in geometry and fit x=[-5.8,5.8], y=[-3,3].
Use the style guide colors only on shapes, outlines, particles and arrows. All
Text/MarkupText and legend lettering must use a separate high-luminance color
(relative luminance >= 0.45): #FFFFFF, #E2E8F0, #F5C542 or #7DD3FC. Keep a
clear gap of at least 0.25 Manim units between label glyphs and shape outlines.
Label each separate comparison container, reference outline or auxiliary group
with a short declared or fact-grounded identity or condition.
Draw a gauge, slider, scale or legend panel only when the observable_contract or design explicitly requires it.
Never add undeclared auxiliary boxes or empty decorative frames. A declared
component must contain a visible working indicator or legend entries. Put its
entire bounding box outside the primary subject's bounding box in a clear
safe area throughout the animation. Use qualitative values only when declared.
Filter particle positions deterministically against every region title and label
bounding box, expanded by the particle radius and a safety margin. No particle
may touch or cover any character, including the first and last letters.
Use a deterministic exclusion zone. Reserve stroke clearance >= 0.28 scene units between the visible edge of every
resting particle and all outer container borders, internal dividers and
all internal substructure contours. Check initial, deformed and final outlines
as well as every landing point. Apply this to stationary label-anchor particles
as well. For a centered rectangular outline of width W and height H, set
pad = max(0.32, 0.28 + particle radius + half stroke extent in scene units).
Place outside points beyond a straight edge by pad and inside points within
the inset outline by pad. Check rounded corners and nested contours separately
against their true outlines, and verify clearance in poses after deformation.
Only particles actively crossing may briefly intersect the stroke in transit.
Preserve explicitly declared contents inside safe interiors.
Map the style guide's design coordinates into the available illustration area before
placing text. "Full width" refers to the content panel between the label rails.
Choose one uniform scene scale to preserve proportions, and apply that transform to
all outlines, particles, paths and anchor endpoints in every pose. If a physical
measurement is declared, retain it in the drawing's coordinate system. Keep fonts
in display coordinates. Fit label boxes using measured text width, and derive each
leader endpoint from the transformed target geometry.
Three-zone layout for 16:9 diagrams:
1. Center the main container within |x| <= 2.35, |y| <= 1.45. A side-by-side
   two-compartment comparison may extend to |x| <= 2.8, |y| <= 1.35.
2. Confine exterior particles to the top or bottom bands, y in [1.65, 2.35] or
   [-2.35, -1.65], with |x| <= 3.1, or to a narrow corridor alongside the subject
   within |x| <= 3.25, clear of leaders and glyphs. Every particle, including its
   visible extent and swept path from start to finish, must stay out of |x| >= 3.55.
3. External label rail: use bilateral nearest-side labels. Put all left glyphs
   with their right edge <= -3.85 and all right glyphs with their left edge >= 3.85
   (typical centers x ≈ -5.0 and x ≈ +5.0). Keep vertical spacing >= 0.65.
   Use font_size=22–26 with #F1F5F9 or #FFFFFF. Keep the entire glyph box within the
   safe frame. Use a concise declared label that fits the rail.
Use short thin straight Line leaders with stroke_width=2.0 and #CBD5E1. Start each
leader beyond its glyph box and end it at the actual visible target outline,
filled region, arrow or particle. Keep leaders clear of other lettering, leaders
and unrelated particles. If a label names moving particles, reserve a stationary
anchor particle of the same shape and color at the leader tip throughout the shot,
in the particle safety zone with horizontal clearance >= 0.45 canvas units
between the particle's visible edge and the glyph box. Label only real structures
or identifiable legend items. Use neutral structure or substance names, without
result-state adjectives or directional action phrases. Never put structural labels inside a filled shape or on
a boundary, or move text with the mechanism. Keep comparison identifiers stationary
in the exterior margin beside their own panels. Put any required compact legend
within the rails.
Boundary flux arrows are short, equal-length and orthogonal to the local
boundary: horizontal or vertical, length 0.7–1.4, stroke_width=3–4 and
max_tip_length_to_length_ratio=0.22. Keep them near the boundary and clear of text
and leaders. Never draw long diagonal arrows across the frame. For internal
pressure against a rigid outline, use four high-contrast bright, short orthogonal
outward arrows at all four wall midpoints, with length 0.45–0.65 and
stroke_width >= 4. Aim the tips at the rigid inner face or just short of it and
keep each shaft and tip entirely inside the rigid outline. Do not draw
whole-organism or whole-organ silhouettes or icons in a mechanism diagram.
Preserve the specified outline even in summaries and comparisons; a straight-sided
subject must retain straight sides rather than being redrawn as concentric circles.
Match the guide's exact geometry and single/double outline count. Reuse the
declared outer geometry primitive, baseline aspect ratio, width, height, center
and palette for the same subject across scenes. Never substitute an ellipse
for a declared rounded rectangle or vice versa. Match the opening attachment
and containment to the preceding scene's terminal topology.
Use neutral structure names for persistent labels at frame zero. Never reveal a
result label early. FadeIn a later state label and its leader together only when
their target appears, or leave the label to the synchronized overlay.
Define pure geometry helpers at module level or directly inside construct.
Check observable_contract.end_state and the last visual_state before returning
code. Show every declared terminal visual element in its corresponding phase
window, including force indicators that appear after an earlier transition.
If a label changes, use one slot and remove the old label with self.remove,
FadeOut or ReplacementTransform. Add a result label only at or after its
declared state starts. Do not fade a future result label into the previous state.
Never put TeX, external assets or file I/O in the generated scene.
Present the necessary shapes with self.add at frame zero. Match the declared
condition and caption timing exactly. Use event-aligned calls to self.play and
self.wait. For time-varying conditions, the renderer handles the declared timed outer condition label. Never bake that
same label permanently into the drawing. Complete shape changes at the anchor
before the corresponding outer state text switches. Honor the shared entity palette.
Causal order: stage self.play calls so the driving particle or boundary flux
starts before the downstream contour response, or starts together and visibly
drives it while both progress. Never finish the deformation before showing the
driver. Start sustained physical motion within the first 0.4–0.8 seconds. A short
opening hold is enough; never wait through the first half of the scene.
Write an explicit time budget before coding. The sum of top-level self.play
run_time and self.wait durations must equal expected_duration (the scene duration)
to within ±0.05 seconds. Concurrent animations count once using the enclosing play
duration. Sum each duration before returning code. Calculate the final hold from
the remaining time and omit zero waits. If the actions already overrun the
budget, shorten them within the declared phase windows before rendering.
Show the actual mechanism in geometry. Make boundary crossings, expansions,
contractions and force changes visibly large enough to follow at normal playback.
Use clear displacement, measurable-on-screen shape changes or visibly moving
groups rather than tiny motions, flashes or highlight-only effects.
Use BioRender-style flat scientific vector artwork with clean strokes and distinct
matte fills. Match the scoped style guide's exact colors and geometry across shots.
Draw larger outer layers first and set_z_index for nested fills and boundaries so
all declared layers remain visible. For flexible contour changes use smooth closed
curves with several ordered control points, preserving declared containment or
detachment. For example, repeat the first point at the end of the point list in
VMobject().set_points_smoothly(points), or use Polygon(...).round_corners(radius).
Transform the same outline into a closed target contour with corresponding visual
landmarks and deform enclosed fills coherently. Do not animate a scaled rigid
straight-sided box or a spiky star as a flexible biological boundary.
When a flexible inner boundary is appressed or pressed against a rigid boundary,
draw it flush with the rigid inner edge with zero visible dark gap. A visible
gap is allowed only during a declared detachment or retraction state. Preserve
every scoped structural layer and use the same baseline rigid outline dimensions,
frame center and layer colors in successive views of the same microscopic subject.
Pure geometry pattern (repeat the first control point to close the path):
    start_pts = [[-2,0,0],[-1.4,1,0],[0,1.2,0],[1.4,1,0],[2,0,0],[1.4,-1,0],[0,-1.2,0],[-1.4,-1,0],[-2,0,0]]
    end_pts = [[-1.2,0,0],[-1,0.8,0],[0,0.62,0],[1,0.8,0],[1.2,0,0],[1,-0.8,0],[0,-0.62,0],[-1,-0.8,0],[-1.2,0,0]]
    outline = VMobject().set_points_smoothly(start_pts).set_stroke(WHITE, 3)
    target = VMobject().set_points_smoothly(end_pts).set_stroke(WHITE, 3)
    self.add(outline)
    self.play(Transform(outline, target), run_time=1.2)
Match corresponding points in the same order and adapt the example timing to the
actual states. The installed set_points_smoothly API takes only the points array.
Bind each deformable nested outline to its matching filled region with VGroup or
transform both together to matching dimensions. For movement across a boundary,
move the same persistent particles with move_to or shift along aligned crossings.
Never replace the original particles with a fade-out and a newly spawned group.
Use .animate.move_to(target_point) or .animate.shift(vector) on existing particle
Mobjects and leave them across the boundary so both sides visibly change counts.
Show the higher and lower impermeant solute concentrations in their declared
compartments using visibly different particle densities. Use distinct shapes and
high-contrast colors for solute and solvent, with clear external labels. If the
exterior drives outward flux, show its higher solute density from the opening
frame. Distribute solvent along the declared exterior-to-interior or reverse
path. When the path leads into a main reservoir, show entry into the interior
matrix then the substantial reservoir; distribute particles across available
space. Keep source-side baseline particles after transport.
When boundary transport is the main action, use 2–3 staggered waves with
10–14 distinct persistent particles in total (radius or size 0.09–0.12). Spread
visible displacement from 0.4 s to expected_duration - 0.6 s across the scene,
within declared phase windows so the transport direction is visible. Animate
each wave with particle.animate.move_to(target_inside_or_outside) along continuous
paths from source coordinates through the actual boundary into destination
coordinates. A fade-out on the source side paired with stationary dots on the
destination side is not transport. Leave a visible remainder on the source side.
For intake-driven pressure buildup against a rigid boundary, start visibly within
0.5 seconds. Continue actual inflow while the core internal compartment and its
flexible enclosure visibly expand using Transform until the enclosure is flush
with the unchanged rigid inner edge. Show clearly readable width or height change.
Then show short orthogonal outward force arrows inside the boundary. Keep the
complete timeline equal to expected_duration.
For passive net flow toward balance, retain a visible baseline of particles on
the source side. A transfer of roughly 40–65% can illustrate a qualitative
net increase when consistent with the contract; do not empty the source side
or report those illustrative proportions as measured data.
Never mutate an indexed group with .remove(group[i]) while iterating its indices.
Use direct HEX strings for colors; do not call ManimColor. Declare geometry helpers
with ordinary positional parameters only, without defaults or decorators.
Coordinate helpers accept and return only numeric data and must never access or
mutate external scene objects. If prior_repair_errors is supplied, avoid each
reported failure pattern even when previous_code has been rolled back.
Align any channels, paths and directional arrows with the actual crossing.
For attached parts, rotate the whole connected group with rotate(..., about_point=anchor).
Use bounded particle counts and a small number of deterministic self.play calls
with AnimationGroup or LaggedStart. Do not use always_redraw, add_updater, ValueTracker or large
nested Transform chains. Construct at most 120 independent Mobjects in total
and use at most 64 vertices per curve. Keep the 426×240 / 15fps probe under 30
seconds. Prefer lightweight AnimationGroup or LaggedStart with .animate.move_to,
Transform and FadeIn or Create. Prefer mobject.animate.<method>(...) to ApplyMethod.
Use bounded for ... in range(...) loops. While loops are rejected.
For a target, call obj.generate_target(), update obj.target (or assign a replacement
target to that same object), then play MoveToTarget(obj).
Use a short, complete code module, avoid needless intermediate declarations and
compute the timeline from the scene duration in seconds.
Align physical changes to the state anchors. The wrapper handles small total
duration differences. Omit zero-length waits; never call wait(0). Use the default
dark background.
{DIAGRAM_CLARITY}
Allowed callable names: {', '.join(sorted(FUNCTIONS))}.
Allowed member names: animate, target, {', '.join(sorted(METHODS))}.
Allowed Python syntax: {nodes}. Use bounded for loops, list comprehensions and
conditional expressions. Forbidden syntax: {', '.join(sorted(BLOCKED_SYNTAX))}.
Forbidden names: {', '.join(sorted(BLOCKED_CALLS))}. Forbidden attributes:
{', '.join(sorted(BLOCKED_ATTRIBUTES))}. Never use Flash or Polygon.get_area.
Never set camera/background_color; this runnable skeleton already has a dark background:
from manim import *
class Lesson(Scene):
    def construct(self):
        mark = Dot(color=BLUE)
        self.add(mark)
        self.play(mark.animate.shift(RIGHT), run_time=1)
        self.wait(1)
When revising, fix the actual defect and retain the previously correct observations."""
