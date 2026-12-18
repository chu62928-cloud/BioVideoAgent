"""Validate the code supplied by an untrusted primitive author."""
import ast
import re

LEGACY_HOST_PRELUDE_CODE = """import math
import numpy
import numpy as np
from PIL import Image, ImageDraw
from biovideoagent.ir_fields import ValidationCollector
from biovideoagent.parametric_scene import Samples, check, compile_scene, fraction, identities, mask, windows
"""
HOST_PRELUDE_CODE = LEGACY_HOST_PRELUDE_CODE + "from biovideoagent.parametric_scene import allocate_label_slots\n"
# Previously registered modules are hash-pinned. Match only exact host headers.
SUPPORTED_PRELUDES = tuple(
    header.replace("biovideoagent.", package + ".")
    for package in ("biovideoagent", "biology_expert")
    for header in (HOST_PRELUDE_CODE, LEGACY_HOST_PRELUDE_CODE)
)
HOST_PRELUDE_SYMBOLS = frozenset(
    alias.asname or alias.name for node in ast.parse(HOST_PRELUDE_CODE).body for alias in node.names
)
DISALLOWED_MODULES = {
    "os", "sys", "subprocess", "shutil", "socket", "http", "urllib", "requests",
    "pathlib", "importlib", "ctypes", "pickle", "builtins",
}

SAFE = {"math", "typing", "dataclasses", "numpy", "PIL", "PIL.ImageDraw"}
SDK = {"ir_fields", "parametric_scene", "canvas_geometry"}
DANGEROUS = {"eval", "exec", "compile", "__import__", "open", "getattr", "setattr", "delattr",
             "globals", "locals", "vars", "input", "breakpoint", "help", "print", "load", "save",
             "savez", "savez_compressed", "memmap", "fromfile", "tofile", "ctypeslib", "DataSource",
             "loadtxt", "genfromtxt", "fromregex", "dump", "dumps", "system", "f2py"}
BASE_EXPORTS = {"NAME", "SUMMARY", "VISUAL_CONVENTIONS", "PROMPT", "EXAMPLE_SPEC", "ALLOWED_FIELDS"}
BEHAVIOR_EXPORTS = {"CAPABILITIES", "BEHAVIOR_PROBES"}
EXPORTS = BASE_EXPORTS | BEHAVIOR_EXPORTS | {"VISUAL_LIMITS"}
REQUIRED = {"compile_ir": 4, "draw_frame": 3, "audit": 2}
DEFAULT_BANNED_TOPIC_TOKENS = frozenset({
    "dna","rna","mrna","trna","rrna","helix","replication","transcription","pollen","bee","stigma",
    "polymerase","helicase","nucleotide","chromosome","gene","protein","ribosome",
})


def words(value):
    return set(re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", value).lower()))


def parse_source(source):
    if not isinstance(source, str) or len(source.encode("utf-8")) > 65_536:
        raise ValueError("Expected source text within 64 KiB")
    return ast.parse(source)


def _import_allowed(module, relative):
    if relative:
        return relative <= 2 and module in SDK
    return module in SAFE or module in {pkg + "." + name for pkg in ("biovideoagent", "biology_expert") for name in SDK}


def _bindings(node):
    return [member.asname or member.name.split(".")[0] for member in node.names]


def _calls(node):
    return {n.func.id if isinstance(n.func, ast.Name) else n.func.attr
            for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))}


def uses_host_labels(function):
    return function.name == "validate_payload" and not function.args.kwonlyargs


def _check_signature(function, count):
    args = function.args
    positional = args.posonlyargs + args.args
    is_validator = function.name in {"validate", "validate_payload"}
    has_label_flag = is_validator and not uses_host_labels(function)
    if (len(positional) != count or args.defaults or args.vararg or args.kwarg
            or has_label_flag and (
                [arg.arg for arg in args.kwonlyargs] != ["labels_required"]
                or not isinstance(args.kw_defaults[0], ast.Constant)
                or args.kw_defaults[0].value is not False)
            or not is_validator and args.kwonlyargs):
        raise ValueError(f"{function.name} has an incompatible plugin signature")


class _ReplaceNestedImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return ast.copy_location(ast.Pass(), node)

    visit_ImportFrom = visit_Import


def prepare_host_logic(source, banned_topic_tokens=()):
    tree = parse_source(source)
    nodes = sorted((node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))),
                   key=lambda node: (node.lineno, node.col_offset))
    stripped = []
    banned = set(banned_topic_tokens)
    for node in nodes:
        modules = [member.name for member in node.names] if isinstance(node, ast.Import) else [node.module or ""]
        statement = ast.unparse(node)
        if (any(set(module.lower().split(".")) & DISALLOWED_MODULES for module in modules)
                or any(member.name not in HOST_PRELUDE_SYMBOLS for member in node.names)
                or any(name not in HOST_PRELUDE_SYMBOLS for name in _bindings(node))):
            raise ValueError(f"Remove all import statements. Disallowed import {statement} at line {node.lineno}. "
                             f"Already pre-bound symbols: {', '.join(sorted(HOST_PRELUDE_SYMBOLS))}")
        if any(words(name) & banned for name in modules + [a.name for a in node.names] + _bindings(node)):
            raise ValueError(f"Topic-specific token in redundant import at line {node.lineno}: {statement}")
        stripped.append(statement)
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    _ReplaceNestedImports().visit(tree)
    validate_logic(tree, banned_topic_tokens)
    return tree, stripped


def ast_security_and_hygiene_gate(logic_code, banned_topic_tokens=()):
    prepare_host_logic(logic_code, banned_topic_tokens)


def validate_logic(tree, banned_topic_tokens=(), *, legacy_imports=False):
    """Validate generated logic or inspect a pre-prelude registry artifact."""
    banned = set(banned_topic_tokens)
    functions = {}
    bindings = set() if legacy_imports else set(HOST_PRELUDE_SYMBOLS)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names = [node.name]
            functions[node.name] = node
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
            names = [target.id for target in node.targets]
            try:
                ast.literal_eval(node.value)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Top-level constants must be literals at line {node.lineno}") from exc
        elif legacy_imports and isinstance(node, (ast.Import, ast.ImportFrom)):
            names = _bindings(node)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        else:
            raise ValueError(f"Unsupported module statement at line {node.lineno}")
        for name in names:
            if name in EXPORTS or name in bindings:
                raise ValueError(f"Reserved or duplicate module binding: {name}")
            bindings.add(name)

    # Human-facing prose and labels may name a subject. Program keys and bindings may not.
    strings_as_keys = {id(x) for node in ast.walk(tree)
                       for x in (node.keys if isinstance(node, ast.Dict) else
                                 [node.slice] if isinstance(node, ast.Subscript) else
                                 node.args[:1] if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                                 and node.func.attr in {"get", "pop", "setdefault"} else [])}
    literal_labels = {id(value) for node in ast.walk(tree) if isinstance(node, ast.Dict)
                      for key, value in zip(node.keys, node.values)
                      if isinstance(key, ast.Constant) and key.value in ("label", "text")}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if not legacy_imports:
                raise ValueError(f"Unexpected import in assembled logic at line {node.lineno}")
            imports = ([(a.name, 0) for a in node.names] if isinstance(node, ast.Import)
                       else [(node.module or "", node.level)])
            if any(not _import_allowed(module, level) for module, level in imports):
                raise ValueError(f"Import denied at line {node.lineno}: {node.module if isinstance(node, ast.ImportFrom) else imports}")
            if any(a.name == "*" or a.name in DANGEROUS or a.name.startswith("_") for a in node.names):
                raise ValueError(f"Unsafe import member at line {node.lineno}")
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef)):
            raise ValueError(f"Unsupported logic statement at line {node.lineno}")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise ValueError(f"Decorators are unsupported at line {node.lineno}")
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            raise ValueError(f"Attribute mutation is unsupported at line {node.lineno}")

        identifier = (node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute)
                      else node.name if isinstance(node, ast.FunctionDef) else node.arg if isinstance(node, ast.arg)
                      else node.asname or node.name if isinstance(node, ast.alias)
                      else node.arg if isinstance(node, ast.keyword) else None)
        if identifier and (identifier.startswith("__") or identifier in DANGEROUS):
            raise ValueError(f"Unsafe name at line {node.lineno}: {identifier}")
        # Keep the former restriction on identifier-like strings, including field lists and comparisons.
        string = (node.value if isinstance(node, ast.Constant) and isinstance(node.value, str)
                  and id(node) not in literal_labels
                  and (id(node) in strings_as_keys or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", node.value))
                  else None)
        for value in (identifier, string):
            if value and words(value) & banned:
                raise ValueError(f"Topic-specific token at line {node.lineno}: {sorted(words(value) & banned)}")

    validators = {"validate", "validate_payload"} & functions.keys()
    if "validate_payload" in validators and "validate" in bindings:
        raise ValueError("validate is reserved for the host when validate_payload is defined")
    if not validators:
        raise ValueError("Define validate_payload for host-managed validation, or validate for a legacy module")
    validator = functions[next(iter(validators))]
    _check_signature(validator, 1)
    if uses_host_labels(validator) and any(
            isinstance(node, ast.Constant) and node.value == "label_events" for node in ast.walk(validator)):
        raise ValueError("The host validates label_events; keep it out of validate_payload")
    if REQUIRED.keys() - functions.keys():
        raise ValueError(f"Missing plugin functions: {sorted(REQUIRED.keys() - functions.keys())}")
    for name, count in REQUIRED.items():
        _check_signature(functions[name], count)
    compiler_calls = _calls(functions["compile_ir"])
    if "compile_scene" not in compiler_calls:
        raise ValueError("compile_ir must use compile_scene")
    if "validate_payload" in validators and "validate" not in compiler_calls:
        raise ValueError("compile_ir must call the host-generated validate wrapper")
    if uses_host_labels(validator) and "allocate_label_slots" not in compiler_calls:
        raise ValueError("compile_ir must use allocate_label_slots for host-managed labels")
    audit = functions["audit"]
    if not {"Samples", "frame", "mask"} <= _calls(audit):
        raise ValueError("audit must decode video with Samples.frame and measure pixels with mask")
    if any(isinstance(n, ast.Return) and (
        isinstance(n.value, ast.Constant) and n.value.value is True
        or isinstance(n.value, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "passed"
            and isinstance(v, ast.Constant) and v.value is True for k, v in zip(n.value.keys, n.value.values)))
           for n in ast.walk(audit)):
        raise ValueError("audit cannot return a literal pass")
