"""The same assets must be available to an installed CLI and the offline evaluator."""
from importlib.resources import files
import json

from jsonschema import Draft202012Validator

from biovideoagent.retrieval.passage_search import teaching_sources
from biovideoagent.science.schemas import load_schema


def test_retrieval_resources_are_readable():
    entries = teaching_sources()
    assert entries and all(row['text'] and row['url'] for row in entries)
    resources = files("biovideoagent.retrieval") / "resources"
    for name in ("figure_phases.json", "figure_stage_vocabulary.json"):
        assert json.loads((resources / name).read_text(encoding="utf-8"))


def test_science_definitions_are_packaged():
    for name in ("fact", "knowledge_pack", "repair_task", "review", "scientific_contract", "typed_science_model"):
        Draft202012Validator.check_schema(load_schema(name))
    assert (files("biovideoagent.science.scene") / "schemas").is_dir()
