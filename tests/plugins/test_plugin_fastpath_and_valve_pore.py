import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import ImageColor
from biovideoagent.rendering.plugins import hinge_valve_aperture as hinge, spatial_gradient
from biovideoagent.agents import planner as scene_plan
from biovideoagent.harness.archetypes import ArchetypeRegistry
from biovideoagent.workflows.production import LessonServices
from biovideoagent.rendering.overlay_composer import OverlayComposer
from biovideoagent.parametric_scene import Samples, mask
from biovideoagent.models.gateway import PhaseModels
from tests.plugins.test_phase2b_plugins import aperture, compile_case, field


@pytest.mark.parametrize("choice,flag,route", [
    ("observation_then_mechanism", True, "observation_then_mechanism"),
    ("observation_then_mechanism", False, hinge.NAME),
    ("natural_motion", "true", hinge.NAME),
    (hinge.NAME, False, hinge.NAME),
    (None, False, None),
])
def test_director_and_plan_prompt(choice, flag, route):
    selections = []

    class Captured(Exception):
        pass

    def ask(purpose, prompt, context):
        if purpose == "lesson_archetype":
            selections.append(context)
            if len(selections) == 2:
                assert "natural_motion" not in context["capabilities"]
                return {"archetype": hinge.NAME}
            return {"archetype": choice, "explicit_external_macro_observation": flag}
        assert purpose == "scene_plan"
        assert prompt == scene_plan.PLUGIN_PLAN_PROMPT
        assert context["selected_route"] == (route or "compiled_plugins")
        assert all(token not in prompt for token in (
            "conduit_flow", "relative_width", "allowed_projection", "visible_relations",
            "non-plugin scenes", "freeform Manim"))
        assert len(prompt) < 9000  # Keep the shared instruction compact as plugins are added.
        raise Captured

    task = dict(backend="auto", duration=15, request="Explain the change.")
    with pytest.raises(Captured):
        scene_plan.plan(task, {"claims":[]}, ask)
    assert len(selections) == (2 if choice != route else 1)


def test_auxiliary_and_transition_validation():
    ir = aperture("paired_pore")
    dot = dict(id="driver", label="Driver", role="context", side="left", color="#A3B524")
    with pytest.raises(ValueError, match="driver"):
        hinge.validate(ir | {"auxiliary_structures":[dot]})
    with pytest.raises(ValueError, match="empty transitions"):
        hinge.validate(ir | {"static_contrast":True})
    for delta in (0, .14):
        with pytest.raises(ValueError, match="observable change"):
            hinge.validate(ir | {"transitions":[ir["transitions"][0] | {"to_value":delta}]})
    hinge.validate(ir | {"transitions":[], "static_contrast":True})


@pytest.mark.parametrize("mode", ["paired_pore", "hinged_valve"])
def test_composed_geometry(tmp_path, mode):
    plugin, scene, code = compile_case(mode, tmp_path)
    if mode == "paired_pore":
        moving = code.registry["ir"]["moving_structure"]
        obj = next(obj for obj in code.registry["objects"] if obj["id"] == moving["id"])
        anchor = tuple(obj["leader"][-2:])
        for t in (0, .2, .35, .5, 1):
            assert code.image(t).getpixel(anchor) == ImageColor.getrgb(moving["color"])
    else:
        frame = code.image(.5)
        for x in (588, 640, 692):
            pixels = list(frame.crop((x-10, 246, x+11, 470)).getdata())
            assert pixels.count((255,57,226)) >= 140
            assert pixels.count((255,255,255)) >= 20
    services = LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    movie, report = services.render(code, {"contract":scene}, tmp_path, plugin)
    assert report["passed"] and plugin.audit_l0(movie, code.registry)["passed"]


@pytest.mark.parametrize("tracer_color", [None, "#C0392B"])
def test_hinged_valve_tracers_preserve_decoded_open_gap(tmp_path, tracer_color):
    ir = aperture("hinged_valve")
    ir["moving_structure"]["color"] = "#8E44AD"
    ir["transitions"] = [dict(id="open",start_frac=0,end_frac=.5,to_value=1)]
    ir["flow_cue"].update(start_frac=.5,end_frac=1)
    if tracer_color:
        ir["flow_cue"]["color"] = tracer_color
    hinge.validate(ir)
    scene = dict(scene_id="valve",duration=3,title="Valve opening",captions=[])
    code = hinge.compile_ir(ir,scene,tmp_path,SimpleNamespace(relative=str))
    frame = code.image(.5)
    assert frame.getpixel((640,456)) == ImageColor.getrgb(tracer_color or hinge.DEFAULT_TRACER_COLOR)
    assert frame.getpixel((640,446)) == frame.getpixel((639,446))
    assert frame.getpixel((640,446)) != frame.getpixel((640,444))
    services = LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    movie, report = services.render(code,{"contract":scene},tmp_path,None)
    measured = hinge.audit(movie,code.registry)
    opening = next(row for row in measured["events"] if row["id"] == "open")
    assert opening["measured"][-1] > .90
    assert report["passed"] and measured["passed"], (report, measured)


def test_valve_closed_arch_and_active_open_hold(tmp_path):
    ir = aperture("hinged_valve")
    ir["moving_structure"]["color"] = "#8E44AD"
    ir["auxiliary_structures"] = [
        dict(id="driver",label="Pressure",color="#4D9AE8",role="context",side="top"),
    ]
    ir["label_events"].append(dict(target_id="driver",text="Pressure",start_frac=0))
    ir["transitions"] = [
        dict(id="open",start_frac=.25,end_frac=.5,to_value=1),
        dict(id="hold_open",start_frac=.5,end_frac=1,to_value=1,active_auxiliary_ids=["driver"]),
    ]
    ir["flow_cue"].update(start_frac=.5,end_frac=1,color="#C0392B")
    scene = dict(scene_id="valve",duration=3,title="Valve opening",captions=[])
    code = hinge.compile_ir(ir,scene,tmp_path,SimpleNamespace(relative=str))
    closed = np.asarray(code.image(0))
    moving = ImageColor.getrgb(ir["moving_structure"]["color"])
    for x in (578,702):
        ys = np.flatnonzero(np.all(closed[330:380,x] == moving, axis=1)) + 330
        assert len(ys) and np.median(ys) < 354

    services = LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    movie, report = services.render(code,{"contract":scene},tmp_path,None)
    measured = hinge.audit(movie,code.registry)
    events = {row["id"]: row for row in measured["events"]}
    assert 0 <= events["open"]["measured"][0] < .05
    assert events["open"]["measured"][-1] > .90 and events["hold_open"]["measured"][-1] > .90
    assert events["valve_flow"]["passed"] and all(
        len(lanes) == 3 and all(position is not None for position in lanes)
        for lanes in events["valve_flow"]["lane_positions"])
    assert report["passed"] and measured["passed"], (report, measured)

    samples = Samples(movie)
    try:
        for x in (588,640,692):
            assert not mask(samples.frame(.35)[235:485,x-8:x+9],"#C0392B",28).any()
            assert mask(samples.frame(.75)[235:485,x-8:x+9],"#C0392B",28).sum() > 50
        assert np.min(samples.frame(.75)[192:212,628:653],axis=2).max() > 235
        assert np.min(samples.frame(.35)[192:212,628:653],axis=2).max() < 230
    finally:
        samples.cap.release()


@pytest.mark.parametrize("color,reason", [("red","#RRGGBB"), ("#8f45ae","channel difference")])
def test_tracer_color_validation(color, reason):
    ir = aperture("hinged_valve")
    ir["moving_structure"]["color"] = "#8E44AD"
    ir["flow_cue"]["color"] = color
    with pytest.raises(ValueError, match=reason):
        hinge.validate(ir)


def test_director_auditor_and_registry_agree_on_aperture_limits():
    plugin = ArchetypeRegistry().plugins[hinge.NAME]
    grammar = " ".join(plugin.visual_limits["grammar_constraints"])
    for text in ("Do not promise nested organelles", "particle migration across a wall",
                 "macroscopic net-flow arrow", "Do not add an auxiliary dot as a tracer legend",
                 "paired_pore has a dark opening"):
        assert text in grammar
    for prompt in (scene_plan.PLUGIN_PLAN_PROMPT, scene_plan.PLUGIN_AUDIT_PROMPT):
        assert "visual_limits" in prompt
        assert "return REVISE when design" in prompt
        assert "paired_pore has a dark opening" not in prompt


def test_paired_pore_decoded_endpoints(tmp_path):
    ir = aperture("paired_pore")
    ir["reference_structure"]["color"] = "#3E7D4C"
    ir["moving_structure"]["color"] = "#5DBB63"
    ir["transitions"][0].update(start_frac=0, end_frac=1)
    for label in ir["label_events"]:
        label["start_frac"] = 0
    scene = dict(scene_id="pore",duration=2,title="Central aperture",captions=[])
    code = hinge.compile_ir(ir,scene,tmp_path,SimpleNamespace(relative=str))
    services = LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    movie, report = services.render(code,{"contract":scene},tmp_path,None)
    measured = hinge.audit(movie,code.registry)
    transition = next(row for row in measured["events"] if row["id"] == "open_or_close")
    assert 0 <= transition["measured"][0] < .05
    assert transition["measured"][-1] > .90
    assert report["passed"] and measured["passed"], (report, measured)


def test_gradient_small_arrow(tmp_path):
    ir = field("selective_membrane")
    normal = ir["phases"][0]
    normal["end_frac"] = .6
    small = normal | dict(id="weaker",start_frac=.6,end_frac=1,arrow_scale="small")
    ir["phases"].append(small)
    with pytest.raises(ValueError, match="arrow_scale"):
        spatial_gradient.validate(ir | {"phases":[normal,small | {"arrow_scale":"large"}]})
    spatial_gradient.validate(ir)
    scene = dict(scene_id="gradient",duration=2,title="Net flux",captions=[])
    code = spatial_gradient.compile_ir(ir,scene,tmp_path,SimpleNamespace(relative=str))
    services = LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    movie, report = services.render(code,{"contract":scene},tmp_path,None)
    assert report["passed"] and spatial_gradient.audit(movie,code.registry)["passed"]
    samples = Samples(movie)
    try:
        def span(t):
            arrow_pixels = mask(samples.frame(t)[197:212,637:706],"#DEE7EB",32)
            _, x = np.where(arrow_pixels)
            return np.ptp(x) if x.size else 0
        assert 25 <= span(.8) < span(.3)
        assert span(.8) == span(1)
    finally:
        samples.cap.release()


@pytest.mark.parametrize("mode", ["paired_pore","hinged_valve"])
def test_aperture_examples_validate(mode):
    plugin = ArchetypeRegistry().plugins[hinge.NAME]
    example = plugin.example_specs[mode]
    assert example["mechanism_mode"] == mode
    assert plugin.validate(example) == example


def test_l1_two_format_retries(tmp_path, monkeypatch):
    for key in ("DASHSCOPE_API_KEY","QWEN_BASE_URL","QWEN_MODEL"):
        monkeypatch.setenv(key, "offline")
    model = PhaseModels(tmp_path, 10, {"video_review_limit":1})
    valid = dict(verdict="PASS", morphology_pass=True, mechanism_pass=True,
                 visual_clarity_pass=True, findings=[], actionable_fix="")
    responses = iter([("length", '{"verdict":'), ("stop", "{}"), ("stop", json.dumps(valid))])
    def create(**params):
        assert params["extra_body"]["thinking_budget"] == 512
        assert params["max_completion_tokens"] >= 2048
        finish, content = next(responses)
        system, user = params["messages"]
        assert system["role"] == "system" and user["role"] == "user"
        assert "SPECIAL_DATA" not in system["content"] and "SPECIAL_DATA" in user["content"][0]["text"]
        assert system["content"].count("Repair only") == int(finish == "stop")
        return SimpleNamespace(model="offline",usage=None,model_dump_json=lambda **kw:"{}",
                               choices=[SimpleNamespace(finish_reason=finish,message=SimpleNamespace(content=content))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openai.OpenAI", lambda **kw:client)
    image = tmp_path/"sheet.jpg"
    image.write_bytes(b"mock")
    assert model.vision("l1_review", '{"label":"SPECIAL_DATA"}', image, "scene_01",
                        system_prompt="Check clarity.", diagram=True) == valid
    assert [row["format_retry"] for row in model.ledger.rows] == [False, True, True]
    assert model.ledger.remaining("qwen","scene_01","l1_review") == 0
