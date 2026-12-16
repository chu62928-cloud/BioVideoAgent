import runpy
from pathlib import Path

import pytest

from biology_expert.retrieval import sources as research
from biology_expert.rendering.diagram_compiler import DiagramCompiler
from biology_expert.rendering.diagram_ir import validate_diagram_ir
from biology_expert.rendering.diagram_renderer import preflight_diagram_contract
from biology_expert.retrieval.textbook_discovery import chapter_groups

EXPERIMENTS = Path(__file__).resolve().parent
fixtures = runpy.run_path(str(EXPERIMENTS.parent / "rendering/test_geometry_alignment.py"))
split, audit = fixtures["split"], fixtures["audit"]


def test_research_replan_excludes_exhausted_parents_and_exposes_parent_catalog():
    catalog = [{"id": str(i), "canonical_url": f"https://example.org/{i}", "book_title": "General Biology",
                "parent_chapter_title": name}
               for i, name in enumerate(("Seasonal Growth", "Seasonal Growth", "Energy Conversion",
                                         "Energy Conversion", "Light Harvesting"))]
    groups = chapter_groups(catalog)
    old, new, other = groups
    attempted = {catalog[0]["canonical_url"], catalog[4]["canonical_url"]}
    history = [{"source_route": research.TEXTBOOK, "filters": [{"url": catalog[0]["canonical_url"],
                                                                 "accepted": False}]}]
    retriever = type("Retriever", (), {"textbook_catalog": lambda self: (catalog, [])})()
    available, directory, exhausted, excluded = research._textbook_gap_groups(retriever, attempted, history)
    assert {old, other} == set(exhausted)
    assert catalog[1]["canonical_url"] in excluded
    assert [(row["parent_id"], row["untried_sections"]) for row in directory] == [(new, 2)]
    _, expanded = research.expand_textbook_gap(available, attempted, [old, new])
    assert expanded == catalog[2:4]


def includes_trace(ir, start):
    ir["state_trace"] = {"label": "Proton gradient", "color": "#FFEEA8", "baseline_level": .2,
                         "segments": [{"start_frac": .2, "end_frac": .9,
                                       "start_level": start, "end_level": .2 if start > .5 else .9}]}
    return ir


def test_state_trace_renders_visible_opening_segment_at_high_and_low_starts_pass_real_l0():
    for start, height in ((.95, 3.134), (.2, 2.744)):
        with audit(includes_trace(split(), start)) as (code, report, _):
            opening = next(line for line in code.splitlines() if "trace_opening =" in line)
            assert f"[-1.35, {height}, 0], [-0.9, {height}, 0]" in opening
            assert "trace_opening" in next(line for line in code.splitlines() if "self.add(" in line)
            assert report["passed"], report["in_canvas"]["issues"]


def test_split_membrane_balances_five_callouts_across_both_rails_and_anchors_channels_strictly():
    ir = split()
    ir["callouts"] = [{"target_id": row["id"], "text": row["label"]}
                      for row in [*ir["compartments"], *ir["channels"], ir["barrier"]]]
    compiler = DiagramCompiler(validate_diagram_ir(ir), 4)
    compiler.prepare()
    compiler.build_callouts()
    assert sum(near[0] > 0 for near, _ in compiler.leaders) in (2, 3)
    for _, label, _, near, far in compiler.solution:
        if label["target_id"] in compiler.slots:
            slot = compiler.slots[label["target_id"]]
            assert near[0]*slot > 0 and abs(abs(far[0]-slot)-.3) < .01
    with audit(ir) as (_, report, _):
        assert report["passed"], report["in_canvas"]["issues"]


def test_late_callout_reaches_full_opacity_before_scene_end():
    ir = split()
    ir["callouts"] = [{"target_id": "side_a", "text": "Duct lumen", "appear_frac": .92}]
    compiler = DiagramCompiler(validate_diagram_ir(ir), 4)
    compiler.prepare()
    compiler.build_callouts()
    start, end, animation = compiler.actions["callout_0"][0]
    assert 0 < start < end <= .85*compiler.frames
    assert animation == "FadeIn(callout_0)"


def test_ir_contract_preflight_catches_missing_trace_and_required_region_labels_before_render(tmp_path, monkeypatch):
    scene = {"observable_contract": {"claim_ids": [], "visible_action": "A curve falls on shared axes"},
             "diagram_labels": ["Duct lumen", "Basal region"]}
    with pytest.raises(ValueError, match="missing state_trace.*missing structure callouts"):
        preflight_diagram_contract(validate_diagram_ir(split()), scene)
    from biology_expert.workflows.lesson import LessonRun

    scene.update(scene_id="scene_01", duration=4, modality_route="PROGRAMMATIC_DIAGRAM")
    run = LessonRun(tmp_path, {"budget": 45})
    calls = []

    def ask(purpose, _, context):
        calls.append(purpose)
        if len(calls) == 1:
            return split()
        assert "missing state_trace" in context["validation_errors"][0]
        assert "missing structure callouts" in context["validation_errors"][0]
        return includes_trace(split(), .95)

    monkeypatch.setattr(run, "ask", ask)
    folder = tmp_path / "scenes/scene_01/initial"
    folder.mkdir(parents=True)
    code = run.generate_diagram_ir(scene, {"claims": []}, folder, None)
    assert calls == ["bio_diagram_ir", "bio_diagram_ir_repair"]
    assert "trace_opening" in code and set(scene["diagram_labels"]) <= set(code.labels)


def test_no_topic_hardcoding_in_prompts_and_code():
    previous = runpy.run_path(str(EXPERIMENTS.parent / "rendering/test_diagram_ir.py"))
    previous["test_no_topic_hardcoding_in_prompts_and_code"]()
    import re
    root = EXPERIMENTS.parents[1] / "src" / "biology_expert"
    for name in ("retrieval/sources.py", "rendering/diagram_compiler.py", "rendering/diagram_renderer.py"):
        assert not re.search(r"\bChapter +5\b|5\.2 Passive Transport", (root / name).read_text(), re.I)


def test_freeform_repair_reuses_capability_until_contract_changes(tmp_path, monkeypatch):
    from biology_expert.workflows.lesson import LessonRun
    from biology_expert.workflows.artifacts import load

    run = LessonRun(tmp_path, {"budget": 45})
    scene = {"scene_id": "scene_01", "duration": 4, "modality_route": "PROGRAMMATIC_DIAGRAM",
             "observable_contract": {"claim_ids": [], "visible_action": "Show a moving shape"}}
    facts = {"claims": []}
    calls = []
    def ask(purpose, prompt, inputs):
        calls.append(purpose)
        return {"archetype": "unsupported"}

    monkeypatch.setattr(run, "ask", ask)
    before = None
    for index in range(3):
        folder = tmp_path / "scenes/scene_01" / str(index)
        folder.mkdir(parents=True)
        if index == 2:
            scene["observable_contract"]["visible_action"] = "Show two structures joining"
        assert run.generate_diagram_ir(scene, facts, folder, before) is None
        info = load(folder / "diagram_pipeline.json")
        assert bool(info.get("inherited_from")) == (index == 1)
        before = {"attempt": run.relative(folder), "raw": "render.mp4"}
    assert calls == ["bio_diagram_ir", "bio_diagram_ir_repair"]
