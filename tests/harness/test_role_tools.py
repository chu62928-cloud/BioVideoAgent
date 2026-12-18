"""Role-specific tools, state changes, and shared renderer discovery. No provider calls."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from biovideoagent.agents import planner, reviewer
from biovideoagent.agents.researcher import Researcher, ResearchTools, eligible_context
from biovideoagent.harness import archetypes
from biovideoagent.harness.tool_registry import RESEARCH_TOOLS, TOOL_SCHEMAS
from biovideoagent.models.research_protocol import request_options, valid_action
from biovideoagent.workflows.artifacts import save
from biovideoagent.workflows.lesson import LessonRun
from biovideoagent.workflows.production import LessonServices
from evals.research.routing import scenarios, STAGE
from tests.planning.test_plan_normalization import FACTS, TASK, proposal
from tests.workflow.test_harness_loop import Fixture


@pytest.mark.parametrize("protocol", ["system", "native"])
def test_research_prompt_matches_executable_actions(monkeypatch, protocol):
    monkeypatch.setenv("BIOVIDEO_RESEARCH_PROTOCOL", protocol)
    assert RESEARCH_TOOLS.keys().isdisjoint(TOOL_SCHEMAS)
    for name in RESEARCH_TOOLS:
        assert callable(getattr(ResearchTools, name))
    for _, raw, *_ in scenarios():
        ctx = eligible_context(raw)
        payload = request_options("research_action", STAGE, ctx)
        shown = json.loads(payload["messages"][-1]["content"].split("Input JSON:\n", 1)[1])
        if protocol == "native":
            assert [t["function"]["name"] for t in payload["tools"]] == shown["tools"]
        for name in (*RESEARCH_TOOLS, *TOOL_SCHEMAS):
            action = {"tool": name, "query": "reference"}
            if name == "search_within_evidence":
                action["evidence_id"] = next(iter(ctx["downloaded"]), "unknown")
            assert valid_action(action, ctx) == (name in shown["tools"])


def test_empty_research_view_stops_before_model(tmp_path):
    steps = [dict(args=dict(tool=name), status="UNREACHABLE_SOURCE", sources=[])
             for name in RESEARCH_TOOLS if name != "search_within_evidence"]
    save(tmp_path / "research_agent.json", dict(steps=steps, accepted=[], reviewed=[], gap={}, lesson_scope={}))
    events = []
    with pytest.raises(ValueError, match="exhausted"):
        Researcher(object()).run(tmp_path, {"request": "topic"}, lambda *_: pytest.fail("empty view"),
                                 lambda *row: events.append(row))
    assert events[-1][:2] == ("research_action", "EXHAUSTED")


def test_production_rechecks_after_a_contract_change(tmp_path):
    fx = Fixture(tmp_path)
    runner = fx.runner
    runner.services = LessonServices(fx, {}, registry=fx.registry)
    def visible():
        return set(runner.tools.available(runner.inspect("a")))
    first = visible()
    assert first == {"inspect_scene_state", "update_scene_spec", "declare_gap_and_stop", "escalate_to_director"}
    assert fx.tool("a", "update_scene_spec", archetype="mock_aperture", spec={"nodes": [{"id": "x"}]})["ok"]
    assert visible() == first | {"render_and_check_l0", "manage_sprite"}
    runner.ledger.sync({"scene_id": "a", "duration": 9})
    assert visible() == first
    for name in ["render_and_check_l0", "request_l1_review", "search_textbook"]:
        assert not fx.tool("a", name)["ok"]
    assert not runner.invoke("a", "manage_sprite", {"entity_id": "x", "mode": "fetch"})["ok"]
    assert runner.ledger.db.execute("SELECT count(*) FROM tool_invocations").fetchone()[0] == 1


def test_rejected_draft_needs_a_change_before_another_render(tmp_path):
    fx = Fixture(tmp_path)
    fx.ingest("a", fx.candidate(), "REVISE")
    runner = fx.runner
    assert "render_and_check_l0" not in runner.tools.available(runner.inspect("a"))
    assert fx.tool("a", "render_and_check_l0")["error"] == "NO_OP_IDENTICAL_TO_REJECTED_CANDIDATE"
    assert fx.tool("a", "update_scene_spec", archetype="mock_aperture", spec={"version": 2})["ok"]
    assert "render_and_check_l0" in runner.tools.available(runner.inspect("a"))


def test_resume_waits_for_review_budget_without_rerendering(tmp_path):
    fx = Fixture(tmp_path)
    fx.candidate()
    fx.ingest("b", fx.candidate("b"), "PASS")
    fx.trace.clear()
    fx.ledger.remaining = lambda provider, *args: int(provider != "qwen")
    assert not fx.runner.run()["release_approved"]
    assert not fx.trace and fx.runner.ledger.scene("a")["status"] == "RENDERED_L0_PASS"
    fx.ledger.remaining = lambda *_: 1
    fx.verdicts = ["PASS"]
    assert fx.runner.run()["release_approved"]
    assert fx.trace == [("review", "a"), ("cuts", 2)]


def test_plan_validation_and_review_use_the_lesson_registry(tmp_path, monkeypatch):
    lesson = LessonRun(tmp_path, TASK, models=SimpleNamespace(ledger=object()))
    registry = lesson.renderers
    registry.plugins["flow_chain"] = replace(registry.plugins["flow_chain"], visual_conventions="lesson-specific")
    monkeypatch.setattr(archetypes, "ArchetypeRegistry", lambda: pytest.fail("rediscovered renderers"))
    def ask(stage, *_):
        return proposal() if stage == "scene_plan" else {"blocker_issues": [], "minor_notes": []}
    board = planner.plan(TASK, FACTS, ask, registry=lesson.renderers)
    service = LessonServices(lesson, FACTS, registry=lesson.renderers)
    monkeypatch.setattr(reviewer, "sample_sheet", lambda *_: None)
    monkeypatch.setattr(reviewer, "scoped_references", lambda *_: [])
    def critic(*args, supplement, **kwargs):
        assert supplement["visual_conventions"] == "lesson-specific"
        return {"verdict": "PASS"}
    monkeypatch.setattr(reviewer, "critic", critic)
    candidate = dict(video_path=str(tmp_path / "scene.mp4"), l0_report_json='{"metrics":{}}')
    assert service.review({"contract": board["scenes"][0]}, candidate)["verdict"] == "PASS"
