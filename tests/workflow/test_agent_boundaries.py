"""Regression checks at the boundaries between agents, artifacts and plugins."""
from hashlib import sha256
import json

import pytest

from biology_expert.agents import planner
from biology_expert.agents.researcher import Researcher
from biology_expert.evolution.evolved_runtime import DEFAULT_PRIMITIVES
from biology_expert.state import digest
from biology_expert.workflows.artifacts import save


def unexpected_call(*args, **kwargs):
    pytest.fail("A verified cached result should not make a model call")


def test_verified_research_feeds_resumed_planner_without_model_calls(tmp_path):
    facts = {"verified": True, "claims": [{"id": "c1", "statement": "A changes."}]}
    intent = {"focus": "direction"}
    board = {"fact_sheet_sha256": digest(facts), "visual_intent": intent, "scenes": []}
    save(tmp_path / "fact_sheet.json", facts)
    save(tmp_path / "storyboard.json", board)

    frozen = Researcher().run(tmp_path, {}, unexpected_call, unexpected_call)
    agent = planner.Planner(unexpected_call, unexpected_call)
    assert agent.run(tmp_path, {}, frozen, intent, {}) == board
    with pytest.raises(ValueError, match="frozen facts"):
        agent.run(tmp_path, {}, {**frozen, "claims": []}, intent, {})


def test_planner_saves_first_plan_once_and_rechecks_event_binding(tmp_path, monkeypatch):
    facts = {"claims": []}
    intent = {"focus": "motion"}
    board = {"fact_sheet_sha256": digest(facts), "visual_intent": intent, "scenes": []}
    calls = []

    def plan(task, claims, ask, event, **context):
        assert context["visual_intent"] == intent
        assert claims == facts
        return board

    monkeypatch.setattr(planner, "plan", plan)
    agent = planner.Planner(unexpected_call, lambda *args: calls.append(args))
    assert agent.run(tmp_path, {}, facts, intent, {}) == board
    monkeypatch.setattr(planner, "plan", unexpected_call)
    assert agent.run(tmp_path, {}, facts, intent, {}) == board
    assert calls == [("scene_plan", "PLANNED", board)]
    save(tmp_path / "storyboard.json", {**board, "verified_events_sha256": "stale"})
    with pytest.raises(ValueError, match="event evidence changed"):
        agent.run(tmp_path, {}, facts, intent, {})


def test_frozen_plugin_sources_retain_registered_hashes():
    manifest = json.loads((DEFAULT_PRIMITIVES / "registry_manifest.json").read_text())
    for record in manifest["primitives"]:
        source = DEFAULT_PRIMITIVES / record["module_file"]
        assert sha256(source.read_bytes()).hexdigest() == record["sha256"], source.name
