"""Offline production contract across CLI, workers, benchmarks and saved tasks."""
import json
from types import SimpleNamespace

import pytest

from biovideoagent import cli
from biovideoagent.agents.planner import plan
from biovideoagent.agents.researcher import Researcher
from biovideoagent.workflows import lesson, preflight
from biovideoagent.workflows.task import DEFAULTS, read_task, validate_board_routes
from evals.agent import lessons
from web.jobs import production_command


@pytest.mark.parametrize("options", [
    ["--duration", "14"], ["--duration", "41"], ["--budget", "151"],
    ["--backend", "manim", "--require-mixed"],
    ["--render-strategy", "grounded_schematic", "--require-mixed"],
    ["--backend", "manim", "--render-strategy", "natural_motion"],
    ["--workflow", "fixed"], ["--engine", "unknown"],
])
def test_invalid_task_stops_before_writes_or_models(tmp_path, options):
    with pytest.raises(SystemExit) as err:
        cli.main(["--request", "Show a change", "--output", str(tmp_path), *options])
    assert err.value.code == 2
    assert not list(tmp_path.iterdir())


def test_web_cli_and_benchmark_enter_same_workflow(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(preflight, "preflight_env_check", lambda *_: None)

    def capture(self):
        seen.append(self.task)
        assert json.loads((self.root / "task.json").read_text()) == self.task
        return {"release_approved": False}

    monkeypatch.setattr(lesson.LessonRun, "run", capture)
    topic = json.loads(lessons.DEFAULT_SUITE.read_text())["topics"][0]
    payload = dict(request=topic["request"], duration=15, backend="auto")
    cli.main(production_command(tmp_path / "web", payload, False)[3:])
    cli.main(["--request", payload["request"], "--duration", "15", "--budget", "30",
              "--output", str(tmp_path / "cli")])

    def invoke(args, **kwargs):
        assert args[1:3] == ["-m", "biovideoagent"]
        cli.main(args[3:])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(lessons.subprocess, "run", invoke)
    lessons.main(["--out", str(tmp_path / "bench"), "--topics", topic["id"], "--budget", "30"])
    assert seen == [DEFAULTS | payload | {"budget": 30}] * 3


def test_checkpoint_inherits_strategy_and_only_increases_budget(tmp_path, monkeypatch):
    path = tmp_path / "task.json"
    task = DEFAULTS | {"request": "Show a change", "render_strategy": "grounded_schematic"}
    original = task | {"workflow": "agent", "engine": "archived"}
    path.write_text(json.dumps(original))
    args = ["--resume", "--output", str(tmp_path)]
    cli.main(args + ["--dry-run"])
    assert json.loads(path.read_text()) == original
    for opts in (["--budget", "39"], ["--render-strategy", "auto"]):
        with pytest.raises(SystemExit):
            cli.main(args + opts)
    monkeypatch.setattr(preflight, "preflight_env_check", lambda *_: None)
    monkeypatch.setattr(lesson.LessonRun, "run", lambda self: {})
    cli.main(args + ["--budget", "50"])
    assert json.loads(path.read_text()) == task | {"budget": 50}
    assert json.loads((tmp_path / "budget_updates.jsonl").read_text())["before"] == task
    with pytest.raises(ValueError):
        read_task(original | {"workflow": "fixed"})


def test_research_starts_from_textbooks_without_dispatch_metadata(tmp_path):
    class Stop(Exception):
        pass

    def ask(purpose, prompt, context):
        assert purpose == "research_action" and context["tools"] == ["search_textbook"]
        assert "A general REVISE" in prompt and "lookup_state" in context
        raise Stop

    with pytest.raises(Stop):
        Researcher(object()).run(tmp_path, {"request": "Explain motion"}, ask, lambda *_: None)


@pytest.mark.parametrize("options", [
    {"backend": "manim"}, {"render_strategy": "grounded_schematic"},
    {"budget_overrides": {"wan_i2v_limit": 1}},
])
def test_diagram_only_excludes_footage_during_selection(tmp_path, options):
    def ask(stage, prompt, context):
        assert stage == "lesson_archetype"
        for key in ("capabilities", "plugin_support", "visual_limits"):
            assert "natural_motion" not in context[key]
        return {"archetype": None}

    report = plan(DEFAULTS | {"request": "Show a change", "duration": 15} | options,
                  {}, ask, preflight_only=True)
    assert report["eligible_plugins"] and "natural_motion" not in report["eligible_plugins"]


def test_explicit_routes_are_enforced_on_repairs_and_resume():
    natural = {"modality_route": "GENERATIVE_VISUAL"}
    diagram = {"modality_route": "PROGRAMMATIC_DIAGRAM"}
    for settings, valid, invalid in (
        ({"render_strategy": "natural_motion"}, [natural], [diagram]),
        ({"render_strategy": "grounded_schematic"}, [diagram], [natural]),
        ({"backend": "manim"}, [diagram], [natural, diagram]),
        ({"require_mixed": True}, [natural, diagram], [diagram]),
    ):
        validate_board_routes(settings, {"scenes": valid})
        with pytest.raises(ValueError):
            validate_board_routes(settings, {"scenes": invalid})


@pytest.mark.parametrize("duration,counts", [(15, [2, 3, 4]), (40, [5])])
def test_observation_reserves_opening_and_allocates_realistic_diagram_slots(duration, counts):
    class Planned(Exception):
        pass

    def ask(purpose, prompt, context):
        if purpose == "lesson_archetype":
            return {"archetype": "observation_then_mechanism", "explicit_external_macro_observation": True}
        assert purpose == "scene_plan"
        assert context["timing"]["allowed_scene_counts"] == counts
        assert context["timing"]["max_generative_scenes"] == dict.fromkeys(counts, 1)
        raise Planned

    with pytest.raises(Planned):
        plan(DEFAULTS | {"duration": duration, "request": "Show the response then explain the mechanism."}, {}, ask)


def test_explicit_natural_strategy_filters_diagrams_and_reserves_a_retry():
    def select(purpose, prompt, context):
        assert list(context["capabilities"]) == ["natural_motion"]
        return {"archetype": "natural_motion"}

    task = DEFAULTS | {"duration": 15, "request": "Show movement.", "render_strategy": "natural_motion"}
    assert plan(task, {}, select, preflight_only=True)["eligible_plugins"] == ["natural_motion"]
    with pytest.raises(ValueError, match="generation budget"):
        plan(task | {"budget_overrides": {"wan_i2v_limit": 2}}, {}, select, preflight_only=True)
