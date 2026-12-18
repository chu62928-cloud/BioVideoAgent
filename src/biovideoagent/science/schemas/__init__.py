"""Shared definitions for validating science facts, contracts and repair requests."""
import json
from importlib.resources import files

from jsonschema import Draft202012Validator


def load_schema(kind):
    if not kind.isidentifier():
        raise ValueError("Expected a schema name")
    return json.loads(files(__package__).joinpath(f"{kind}.schema.json").read_text(encoding="utf-8"))


def validate(kind, data):
    Draft202012Validator(load_schema(kind)).validate(data)
    return data
