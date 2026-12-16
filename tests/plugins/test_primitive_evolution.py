import ast
import hashlib
import inspect
import json
import os
import runpy
import sys
from itertools import combinations
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from biology_expert.rendering.diagram_ir import plugin_presentation
from biology_expert.harness import archetypes
from biology_expert.evolution import conformance, evolution, evolved_runtime
from biology_expert.evolution.sdk_exemplar import EXEMPLAR_LOGIC_CODE, EXEMPLAR_MANIFEST
from biology_expert.evolution.sdk_reference import sdk_error_hint
from biology_expert.ir_fields import ValidationCollector
from biology_expert.parametric_scene import Samples, allocate_label_slots, compile_scene, mask
from biology_expert.evolution.primitive_module import assemble_primitive_module, normalize_manifest, read_primitive_metadata
from biology_expert.evolution.evolution_gate import HOST_PRELUDE_CODE, HOST_PRELUDE_SYMBOLS, ast_security_and_hygiene_gate

# Test-only moving geometry. Tracked plugin logic is authored by the evolution CLI.
NAME = "test_rect_motion"
MANIFEST = dict(name=NAME, summary="A colored rectangle translates.", prompt="Provide color and labels.",
                visual_conventions="One rectangle moving left to right.",
                example_spec={"color":"#FF8833","label_events":[{"target_id":"shape","text":"Moving shape","start_frac":0}]})
LOGIC = """

def validate(ir, *, labels_required=False):
    if not isinstance(ir, dict) or set(ir) != set(ALLOWED_FIELDS):
        raise ValueError("Expected archetype, color and label events")
    if labels_required and not ir["label_events"]:
        raise ValueError("Missing label")
    return ir

def compile_ir(ir, scene, folder, ctx):
    objects = [{"id":"shape","role":"moving","slot":[220,470,520,530]}]
    return compile_scene(validate(ir),scene,folder,ctx,{"objects":objects,"ink":ir["color"]},draw_frame)

def draw_frame(draw, r, t):
    x = 300 + 500*t
    draw.rectangle((x,320,x+40,360), fill=r["ink"])

def audit(video, r):
    samples = Samples(video)
    try:
        a = np.where(mask(samples.frame(0),r["ink"]))[1]
        b = np.where(mask(samples.frame(1),r["ink"]))[1]
        passed = bool(a.size and b.size and np.mean(b)-np.mean(a)>400)
        return {"passed":passed,"events":[{"id":"displacement","passed":passed,
                                          "initial_pixels":int(a.size),"final_pixels":int(b.size)}]}
    finally:
        samples.cap.release()
"""
SOURCE = assemble_primitive_module(MANIFEST, LOGIC)
SHA = hashlib.sha256(SOURCE.encode()).hexdigest()


@pytest.mark.parametrize("bad",["import subprocess","from numpy import ctypeslib","def bad():\n    eval('1')",
                                "def bad():\n    getattr(1,'x')","def bad():\n    open('a')",
                                "def bad(x):\n    return x.__subclasses__()"])
def test_ast_rejects_unsafe_constructs(bad):
    with pytest.raises(ValueError):
        ast_security_and_hygiene_gate(LOGIC+"\n"+bad)


@pytest.mark.parametrize("changed",[
    LOGIC.replace('x = 300', 'dna_strand = 300'), LOGIC.replace('"color"','"dna_strand"'),
    LOGIC.replace('"passed":passed','"passed":True'),
    LOGIC.replace('samples = Samples(video)','samples = video'),
    LOGIC.replace('*, labels_required=False', 'labels_required=False'),
])
def test_ast_rejects_topic_bound_or_empty_audit(changed):
    with pytest.raises(ValueError):
        ast_security_and_hygiene_gate(changed,{"dna","replication"})


def successful_report():
    return {"passed":True,"checks":{name:{"passed":True} for name in conformance.CHECKS}}


def stage(directory, status="staging"):
    (directory/(NAME+".py")).write_text(SOURCE)
    (directory/"registry_manifest.json").write_text(json.dumps({"version":1,"max_core_plugins":8,
        "primitives":[dict(name=NAME,module_file=NAME+".py",sha256=SHA,status=status,
                          telemetry={"uses":0,"l1_pass_rate":None})]}))


def test_registry_integrity_and_visibility(tmp_path,caplog):
    stage(tmp_path)
    assert NAME not in archetypes.ArchetypeRegistry(primitive_dir=tmp_path).plugin_names()
    assert NAME in archetypes.ArchetypeRegistry(True,primitive_dir=tmp_path).compiled_plugins()
    with (tmp_path/(NAME+".py")).open("a") as f:
        f.write("\n")
    (tmp_path/"stray.py").write_text(SOURCE)
    assert NAME not in archetypes.ArchetypeRegistry(True,primitive_dir=tmp_path).compiled_plugins()
    assert "SHA-256 integrity mismatch" in caplog.text and "Unregistered primitive file" in caplog.text


def make_published(root, topic):
    root.mkdir()
    def write(name,value):
        (root/name).write_text(json.dumps(value))
    media = topic.encode()
    (root/"final_video.mp4").write_bytes(media)
    write("result.json",dict(release_approved=True,release_status="VIDEO_APPROVED",video_sha256=hashlib.sha256(media).hexdigest()))
    write("task.json",{"request":topic})
    write("evolved_primitive_binding.json",{NAME:SHA})
    from biology_expert.review.blind_fidelity import PROTOCOL
    from biology_expert.state import digest
    identity = {"video_sha256": hashlib.sha256(media).hexdigest(), "review_input_sha256": digest(topic)}
    result = {"verdict": "PASS", "failure_types": [], "findings": [], "summary": "Visible"}
    motion = {"summary": "Observation", "findings": [
        {"time_s": 1, "frame_evidence": "two paths visible", "explanation": "distinct paths"}]}
    visible, masked = digest("visible"), digest("masked")
    report = identity | result | {"duration": 5, "protocol": PROTOCOL, "contact_sheet_sha256": visible,
                                  "motion": identity | motion | {"contact_sheet_sha256": masked},
                                  "comparison": identity | result | {"contact_sheet_sha256": visible}}
    write("blind_fidelity_report.json", report | {"report_sha256": digest(report)})
    with sqlite3.connect(root/"harness_state.sqlite") as db:
        db.executescript("""
        CREATE TABLE scenes(contract,status,approved_candidate_id);
        CREATE TABLE candidates(candidate_id,l0_passed,l1_verdict);
        INSERT INTO candidates VALUES ('1',1,'PASS');
        """)
        db.execute("INSERT INTO scenes VALUES (?,'APPROVED','1')",(json.dumps({"archetype":NAME}),))


def test_mocked_evolution_repair_and_promotion(tmp_path,monkeypatch):
    gap = tmp_path/"gap.json"
    gap.write_text(json.dumps({"tool_errors":["LAYOUT_CONFLICT"],"trigger_topic":"DNA replication",
                               "missing_topology":"Two aligned paths with changing links"}))
    steps = []
    calls = []
    def ask(purpose, prompt, context):
        if purpose == "primitive_match":
            return dict(decision="CREATE_NEW",closest="flow_chain",reason="Requires paired paths")
        calls.append(context)
        return dict(manifest=MANIFEST,logic_code=LOGIC)

    attempts = []
    def sandbox(source, op, **kwargs):
        assert source == SOURCE.encode() and op == "verify" and kwargs["primitive_name"] == NAME
        attempts.append(op)
        report = successful_report()
        if len(attempts) == 1:
            report["passed"] = False
            report["failed_stage"] = "stage_a"
            report["checks"]["contract"] = {"passed":False,"check":1,"error":"invalid example"}
        elif len(attempts) == 2:
            report["passed"] = False
            report["failed_stage"] = "stage_b"
            report["checks"]["reversed"] = {"passed":False,"check":4,"error":"accepted reverse",
                                            "audit_events":[{"id":"direction","passed":True}]}
        return report
    monkeypatch.setattr(evolution,"sandbox_call",sandbox)
    directory=tmp_path/"registry"
    result=evolution.evolve_primitive(gap,evolution.PrimitiveArchitect(ask),directory=directory,
                                      log=lambda event,payload:steps.append((event,payload)))
    assert result["status"]=="staging" and result["repair_rounds"]==2 and result["sha256"]==SHA
    assert result["stage_repairs"] == {"stage_a": 1, "stage_b": 1}
    assert calls[1]["feedback"]["report"]["checks"]["contract"]["error"] == "invalid example"
    assert calls[2]["feedback"]["report"]["checks"]["reversed"]["error"] == "accepted reverse"
    assert [r["stage_repairs"] for event,r in steps if event=="synthesis_attempt"] == [
        {"stage_a":0,"stage_b":0},{"stage_a":1,"stage_b":0},{"stage_a":1,"stage_b":1}]
    assert archetypes.ArchetypeRegistry(True,primitive_dir=directory).plugins[NAME].source_sha256 == SHA
    make_published(tmp_path/"one","Topic A")
    make_published(tmp_path/"two","Topic B")
    with pytest.raises(ValueError, match="two distinct"):
        evolution.promote_primitive(NAME,[tmp_path/"one",tmp_path/"one"],directory=directory)
    assert evolution.promote_primitive(NAME,[tmp_path/"one",tmp_path/"two"],directory=directory)["status"]=="core"
    assert NAME in archetypes.ArchetypeRegistry(primitive_dir=directory).compiled_plugins()


def test_dynamic_plugin_uses_standard_scene_and_tool_routes(tmp_path,monkeypatch):
    from biology_expert.workflows import production
    from biology_expert.agents.reviewer import FIXED_LAYOUT_SCOPE
    from biology_expert.agents import planner as scene_plan
    from tests.workflow.test_harness_loop import Fixture
    from tests.planning.test_scope_calibration import FACTS, TASK, proposal

    directory=tmp_path/"registry"
    directory.mkdir()
    stage(directory,"core")
    monkeypatch.setattr(archetypes,"DEFAULT_PRIMITIVES",directory)
    plugin=archetypes.ArchetypeRegistry().plugins[NAME]
    assert plugin_presentation({"archetype":NAME})["renderer"]=="compiled"
    board=proposal()
    for shot in board["scenes"]:
        shot["archetype"]=NAME
        shot.pop("unsupported_reason")
    def ask(purpose, prompt, context):
        if purpose=="lesson_archetype":
            assert NAME in context["capabilities"]
            return {"archetype":NAME}
        if purpose=="scene_plan":
            return board
        assert purpose=="scene_plan_review"
        return {"decision":"PASS","blocker_issues":[]}
    assert scene_plan.plan(TASK | {"engine":"v6"},FACTS,ask)["scenes"][0]["archetype"]==NAME

    fxroot=tmp_path/"fixture"
    fxroot.mkdir()
    fx=Fixture(fxroot)
    fx.registry.plugins[NAME]=plugin
    monkeypatch.setattr(evolved_runtime,"sandbox_call",lambda source,op,payload:payload["ir"])
    out=fx.tool("a","update_scene_spec",archetype=NAME,spec=plugin.example_specs["default"] | {"states":[]})
    assert out["ok"] and out["stripped_envelope_keys"]==["states"]
    (fxroot/"object_registry.json").write_text(json.dumps({"objects":[{"id":"test_leader","role":"leader"}]}))
    def critic(*args,supplement,**kwargs):
        assert supplement["compiler_layout"]["target_ids"]==["test_leader"]
        return {"verdict":"REVISE","defect_category":"LAYOUT","morphology_pass":True,"mechanism_pass":True,
                "findings":[{"blocking":True,"target_ids":["test_leader"],"layout_scope":FIXED_LAYOUT_SCOPE}]}
    monkeypatch.setattr("biology_expert.agents.reviewer.sample_sheet",lambda *_:None)
    monkeypatch.setattr("biology_expert.agents.reviewer.scoped_references",lambda *_:[])
    monkeypatch.setattr("biology_expert.agents.reviewer.critic",critic)
    service=production.LessonServices(SimpleNamespace(root=fxroot,models=None,morphology_report={}),{})
    result=service.review({"contract":{"archetype":NAME}},{"video_path":str(fxroot/"test.mp4"),
        "l0_report_json":json.dumps(dict(passed=True,overlap_count=0,out_of_bounds_count=0,metrics={}))})
    assert result["verdict"]=="PASS" and not result["findings"][0]["blocking"]


def test_governance_and_merge_regression(tmp_path,monkeypatch):
    from dataclasses import replace
    stage(tmp_path,"core")
    path = tmp_path/"registry_manifest.json"
    data=json.loads(path.read_text())
    data["max_core_plugins"]=4
    path.write_text(json.dumps(data))
    registry=archetypes.ArchetypeRegistry(primitive_dir=tmp_path)
    registry.register(replace(registry.plugins[NAME],name="test_rect_other"))
    bench=tmp_path/"summary.json"
    bench.write_text(json.dumps({"topics":{"test":{"route":[{"plugin":NAME,"l0_passed":True,"l1_passed":False}],
                                                   "total_tokens":20}}}))
    audit=evolution.audit_registry_governance(registry,[bench],directory=tmp_path)
    assert audit["telemetry"][NAME]["average_topic_tokens"]==20
    assert [x["action"] for x in audit["suggestions"]].count("MERGE_CANDIDATE")>=2
    assert "ARCHIVE_CANDIDATE" in [x["action"] for x in audit["suggestions"]]
    suite=tmp_path/"legacy_fixture.json"
    suite.write_text(json.dumps(MANIFEST["example_spec"]))
    monkeypatch.setattr(evolution,"sandbox_call",lambda *_ ,**__ :{"passed":False})
    with pytest.raises(evolution.SandboxError,match="Merge regression failed"):
        evolution.validate_merge_regression(tmp_path/(NAME+".py"),[suite])
    monkeypatch.setattr(evolution,"sandbox_call",lambda *_ ,**__ :successful_report())
    assert evolution.validate_merge_regression(tmp_path/(NAME+".py"),[suite])


@pytest.mark.skipif(not Path("/root/autodl-tmp/code2biovideo/env").is_dir(),reason="Requires renderer sandbox host")
@pytest.mark.parametrize("weak",[False,True])
def test_real_sandbox_verifies_encoded_positive_and_negative_fixtures(tmp_path,weak):
    logic = LOGIC.replace('np.mean(b)-np.mean(a)>400','a.size > 100') if weak else LOGIC
    source = assemble_primitive_module(MANIFEST,logic)
    artifacts = tmp_path/"verification"
    report=evolved_runtime.sandbox_call(source.encode(),"verify",destination=artifacts,primitive_name=NAME)
    checks = report["checks"]
    assert set(checks) == set(conformance.CHECKS)
    assert checks["contract"]["passed"] and checks["positive"]["passed"], json.dumps(report, indent=2)
    assert checks["positive"]["l0"]["passed"] and checks["positive"]["audit_passed"] is True
    for name in ("positive","frozen","reversed","blank"):
        assert (artifacts/(name+".mp4")).stat().st_size > 0
    if weak:
        assert not conformance.conformance_passed(report)
        assert checks["frozen"]["audit_passed"] is True and not checks["frozen"]["passed"]
        assert checks["reversed"]["check"] == 4 and checks["reversed"]["audit_passed"] is True
    else:
        assert conformance.conformance_passed(report), report
        assert all(checks[name]["audit_passed"] is False for name in ("frozen","reversed","blank"))


@pytest.mark.parametrize("conventions", [{"timing":"  left to right ","look":"Orange rectangle"},
                                          ["  Orange rectangle ", " left to right "]])
def test_typed_manifest_flattens_and_assembles_deterministically(conventions):
    raw = MANIFEST | {"visual_conventions":conventions}
    normalized = normalize_manifest(raw)
    assert normalized.example_spec["archetype"] == NAME
    assert "archetype" not in raw["example_spec"]
    assert "Orange rectangle" in normalized.visual_conventions
    source = assemble_primitive_module(normalized,LOGIC)
    assert source == assemble_primitive_module(dict(reversed(list(raw.items()))),LOGIC)
    assert source.count("import numpy as np") == 1
    assert source.startswith(HOST_PRELUDE_CODE)
    assert not any(isinstance(node,(ast.Import, ast.ImportFrom))
                   for node in ast.walk(ast.parse(source[len(HOST_PRELUDE_CODE):])))
    assert read_primitive_metadata(source)["VISUAL_CONVENTIONS"] == normalized.visual_conventions


def test_manifest_checks_name_and_preserves_nonmechanical_errors():
    with pytest.raises(ValueError,match="Topic-specific"):
        normalize_manifest(MANIFEST | {"name":"dna_tracks"},{"dna"})
    with pytest.raises(ValueError,match="registered"):
        normalize_manifest(MANIFEST,registered_names={NAME})
    with pytest.raises(ValueError,match="nonempty text"):
        normalize_manifest(MANIFEST | {"visual_conventions":{"look":["  "]}})
    with pytest.raises(ValueError,match="nonempty JSON object"):
        normalize_manifest(MANIFEST | {"example_spec":{}})
    assert normalize_manifest(MANIFEST | {"example_spec":{"archetype":"older_name"}}).example_spec["archetype"] == NAME


def test_evolution_ignores_outer_envelope_keys(tmp_path, monkeypatch):
    gap = tmp_path/"gap.json"
    gap.write_text(json.dumps({"failure_mode": "CAPABILITY_GAP", "trigger_topic": "Two visible paths"}))
    seen = []
    events = []

    def ask(purpose, prompt, context):
        if purpose == "primitive_match":
            return dict(decision="CREATE_NEW", closest="flow_chain", reason="Requires moving paths")
        assert HOST_PRELUDE_CODE in prompt and "ZERO import statements" in prompt
        assert not any(isinstance(node, (ast.Import, ast.ImportFrom))
                       for node in ast.walk(ast.parse(EXEMPLAR_LOGIC_CODE)))
        seen.append(context["previous"])
        return dict(type="proposal", notes="Ignored", manifest=MANIFEST, logic_code=LOGIC)

    def sandbox(source, operation, **kwargs):
        assert source == SOURCE.encode() and operation == "verify"
        return successful_report() if len(seen) > 1 else {"passed": False, "checks": {}}

    monkeypatch.setattr(evolution, "sandbox_call", sandbox)
    result = evolution.evolve_primitive(gap, evolution.PrimitiveArchitect(ask), directory=tmp_path/"registry",
                                        log=lambda event, payload: events.append((event, payload)))
    assert result["status"] == "staging"
    assert seen == [None, {"manifest": MANIFEST, "logic_code": LOGIC}]
    assert [p for e, p in events if e == "ignored_envelope_keys"] == [
        {"attempt": index, "keys": ["notes", "type"]} for index in range(2)]


@pytest.mark.skipif(not Path("/root/autodl-tmp/code2biovideo/env").is_dir(), reason="Requires renderer sandbox host")
def test_redundant_imports_removed_before_real_conformance():
    imports = ["from .validation import ValidationCollector", "from .scene import compile_scene",
               "import numpy as np", "from imaginary_sdk import ImageDraw as ImageDraw"]
    logic = "\n".join(imports) + "\n" + LOGIC
    stripped = []
    ast_security_and_hygiene_gate(logic)
    source = assemble_primitive_module(MANIFEST, logic, record_stripped=stripped.extend)
    assert stripped == imports
    assert source == SOURCE
    assert read_primitive_metadata(source)["NAME"] == NAME
    report = evolved_runtime.sandbox_call(source.encode(), "verify", primitive_name=NAME)
    assert conformance.conformance_passed(report), report


def test_unsafe_imports_report_the_complete_host_symbol_list():
    expected = ", ".join(sorted(HOST_PRELUDE_SYMBOLS))
    rejected = ["import subprocess", "from os import path", "from .validation import nonexistent_fn",
                "import subprocess as np", "from builtins import check",
                "from .scene import compile_scene as unknown_alias", "from .scene import *",
                "import numpy.linalg as np", "def _inner():\n    import os"]
    for statement in rejected:
        with pytest.raises(ValueError, match="Remove all import statements. Disallowed import") as error:
            ast_security_and_hygiene_gate(LOGIC + "\n" + statement)
        assert f"Already pre-bound symbols: {expected}" in str(error.value)


def test_live_sdk_exemplar_passes_all_five_checks():
    ast_security_and_hygiene_gate(EXEMPLAR_LOGIC_CODE)
    source = assemble_primitive_module(EXEMPLAR_MANIFEST, EXEMPLAR_LOGIC_CODE)
    report = evolved_runtime.sandbox_call(source.encode(), "verify", primitive_name=EXEMPLAR_MANIFEST["name"])
    assert conformance.conformance_passed(report), json.dumps(report, indent=2)
    assert report["checks"]["contract"]["dry_run_frames"] == [0.0, 1.0]
    assert report["checks"]["contract"]["wrong_archetype_rejected"] is True
    assert report["checks"]["positive"]["audit_passed"] is True
    assert all(report["checks"][name]["audit_passed"] is False for name in ("frozen","reversed","blank"))


def test_sdk_card_uses_live_signatures():
    card = evolution.build_sdk_reference().splitlines()
    for name, callable in (("ValidationCollector.check_fields", ValidationCollector.check_fields),
                           ("compile_scene", compile_scene), ("allocate_label_slots", allocate_label_slots),
                           ("Samples", Samples), ("mask", mask),
                           ("Samples.frame", Samples.frame)):
        assert f"{name}{inspect.signature(callable)}" in card


@pytest.mark.skipif(not Path("/root/autodl-tmp/code2biovideo/env").is_dir(), reason="Requires renderer sandbox host")
def test_missing_helper_fails_fast_and_returns_exact_method_signature(tmp_path):
    logic = LOGIC.replace("    if not isinstance(ir, dict)", "    check_fields(ir, NAME, 'archetype')\n    if not isinstance(ir, dict)")
    source = assemble_primitive_module(MANIFEST, logic)
    out = tmp_path/"verification"
    report = evolved_runtime.sandbox_call(source.encode(), "verify", destination=out, primitive_name=NAME)
    assert report["failed_stage"] == "stage_a"
    check = report["checks"]["contract"]
    assert f"ValidationCollector.check_fields{inspect.signature(ValidationCollector.check_fields)}" in check["error"]
    assert check["elapsed_s"] < 0.5
    assert all(report["checks"][name]["skipped"] for name in conformance.CHECKS[1:])
    assert not list(out.glob("*.mp4"))


@pytest.mark.parametrize("failures, expected_repairs", [
    (["stage_a"] * 5, {"stage_a":4,"stage_b":0}),
    (["stage_b"] * 5, {"stage_a":0,"stage_b":4}),
    (["stage_a","stage_b"] * 4, {"stage_a":4,"stage_b":4}),
])
def test_stage_retry_caps_are_independent_and_bounded(tmp_path, monkeypatch, failures, expected_repairs):
    gap = tmp_path/"gap.json"
    gap.write_text(json.dumps({"failure_mode": "CAPABILITY_GAP", "trigger_topic": "Two colored moving paths"}))
    calls = []
    def ask(purpose, prompt, context):
        if purpose == "primitive_match":
            return dict(decision="CREATE_NEW", closest="flow_chain", reason="Requires paths")
        calls.append(purpose)
        return dict(manifest=MANIFEST, logic_code=LOGIC)

    outcomes = iter(failures)
    def sandbox(*args, **kwargs):
        failed_stage = next(outcomes, None)
        return successful_report() if failed_stage is None else {
            "passed": False, "failed_stage": failed_stage, "checks": {}}
    monkeypatch.setattr(evolution, "sandbox_call", sandbox)
    events = []
    evolve = lambda: evolution.evolve_primitive(
        gap, evolution.PrimitiveArchitect(ask), directory=tmp_path/"registry",
        log=lambda name,payload: events.append((name,payload)))
    if len(failures) == 5:
        with pytest.raises(ValueError, match=f"budget exhausted for {failures[0]}"):
            evolve()
        assert len(calls) == 5
        assert events[-1][1]["stage_repairs"] == expected_repairs
    else:
        assert evolve()["stage_repairs"] == expected_repairs
        assert len(calls) == 9


@pytest.mark.parametrize("method, error_type", [
    ("check_fields", TypeError),
    ("rows", AttributeError),
])
def test_sdk_hint_recovers_signature_from_call_or_traceback(method, error_type):
    collector = ValidationCollector()
    with pytest.raises(error_type) as error:
        if method == "check_fields":
            collector.check_fields({}, "shape")
        else:
            list(collector.rows([], "shape"))
    assert f"ValidationCollector.{method}{inspect.signature(getattr(ValidationCollector, method))}" in sdk_error_hint(error.value)


def test_host_owns_archetype_and_payload_validator_receives_only_business_fields():
    source = assemble_primitive_module(EXEMPLAR_MANIFEST, EXEMPLAR_LOGIC_CODE)
    metadata = read_primitive_metadata(source)
    scope = {}
    # The exemplar is checked-in trusted test code, never model output.
    exec(source, scope)
    validate = scope["validate"]
    assert str(inspect.signature(validate)) == "(ir, *, labels_required=False)"
    assert "archetype" not in metadata["ALLOWED_FIELDS"]
    assert "label_events" not in metadata["ALLOWED_FIELDS"]
    assert scope["validate_payload"]({"tracks": metadata["EXAMPLE_SPEC"]["tracks"]}) == {"upper", "lower"}
    expected = EXEMPLAR_MANIFEST["example_spec"]
    assert validate(metadata["EXAMPLE_SPEC"], labels_required=True) == expected
    assert metadata["EXAMPLE_SPEC"] == expected | {"archetype": metadata["NAME"]}
    with pytest.raises(ValueError, match="archetype='wrong'"):
        validate({"archetype": "wrong"})
    with pytest.raises(ValueError, match="archetype=None"):
        validate({})
    with pytest.raises(ValueError, match="expected dict"):
        validate([])
    no_labels = metadata["EXAMPLE_SPEC"] | {"label_events": []}
    assert validate(no_labels)["label_events"] == []
    with pytest.raises(ValueError, match="missing required target"):
        validate(no_labels, labels_required=True)
    unlabeled = {key: value for key, value in metadata["EXAMPLE_SPEC"].items() if key != "label_events"}
    assert "label_events" not in validate(unlabeled)
    with pytest.raises(ValueError, match="missing required target"):
        validate(unlabeled, labels_required=True)
    with pytest.raises(ValueError, match="target_id='ghost'"):
        validate(unlabeled | {"label_events": [{"target_id":"ghost", "text":"Missing", "start_frac":0}]})
    with pytest.raises(ValueError, match="start_frac"):
        validate(unlabeled | {"label_events": [{"target_id":"upper", "text":"Upper"}]})


def test_payload_module_cannot_replace_the_host_validate_binding():
    with pytest.raises(ValueError, match="validate is reserved for the host"):
        assemble_primitive_module(EXEMPLAR_MANIFEST, EXEMPLAR_LOGIC_CODE + "\nvalidate = None")
    source = assemble_primitive_module(EXEMPLAR_MANIFEST, EXEMPLAR_LOGIC_CODE)
    modified = source.replace('c.check_choice(ir, NAME, "archetype", [NAME])',
                              'c.check_choice(ir, NAME, "archetype", [NAME, "wrong"])')
    assert modified != source
    with pytest.raises(ValueError, match="host-generated validate wrapper"):
        read_primitive_metadata(modified)


def test_check_fields_accepts_string_iterables_and_preserves_legacy_diagnostics():
    for obj in ({"a": 1, "b": 2, "c": 3}, {"a": 1, "extra": 2}):
        legacy = ValidationCollector()
        expected = legacy.check_fields(obj, "root", "a b", "c")
        for required, optional in ((["a", "b"], ["c"]), (("a", "b"), {"c"}), (iter(["a", "b"]), iter(["c"]))):
            current = ValidationCollector()
            assert current.check_fields(obj, "root", required, optional) is expected
            assert current.errors == legacy.errors
    with pytest.raises(TypeError, match="only strings"):
        ValidationCollector().check_fields({}, "root", ["a", 2])


def test_payload_round_trips_through_persisted_ir_and_production_sandbox(tmp_path):
    source = assemble_primitive_module(EXEMPLAR_MANIFEST, EXEMPLAR_LOGIC_CODE).encode()
    name = EXEMPLAR_MANIFEST["name"]
    spec = EXEMPLAR_MANIFEST["example_spec"] | {"archetype": name}
    persisted = evolved_runtime.sandbox_call(source, "validate", {"ir": spec})
    assert persisted == spec
    scene = {"duration": 1, "diagram_labels": ["Upper track", "Lower track"]}
    result = evolved_runtime.sandbox_call(source, "render", {"scene": scene, "ir": persisted}, destination=tmp_path)
    assert result["archetype"] == name
    assert json.loads((tmp_path/"diagram_ir.json").read_text()) == spec
    assert (tmp_path/"diagram_raw.mp4").stat().st_size > 0


def test_legacy_payload_validator_can_return_none():
    logic = EXEMPLAR_LOGIC_CODE.replace("validate_payload(payload):", "validate_payload(payload, *, labels_required=False):")
    logic = logic.replace('["tracks"]):', '["tracks"], ["label_events"]):', 1).replace("    return ids", "    return None")
    source = assemble_primitive_module(EXEMPLAR_MANIFEST, logic)
    scope = {}
    exec(source, scope)
    metadata = read_primitive_metadata(source)
    assert scope["validate"](metadata["EXAMPLE_SPEC"]) == EXEMPLAR_MANIFEST["example_spec"]


@pytest.mark.parametrize("count", [2, 4, 6, 8])
def test_managed_label_slots_pass_compiler_and_l0(tmp_path, count):
    from biology_expert.rendering.overlay_composer import TITLE_HEIGHT, STAGE_HEIGHT, WIDTH, OverlayComposer
    from biology_expert.agents.reviewer import l0_check

    labels = [dict(id=f"object_{i}", text=("W"*120 if i == 0 else f"Track {i}"),
                   target=(480+15*i, 190+41*i), side="left") for i in range(count)]
    slots = allocate_label_slots(labels)
    assert slots == allocate_label_slots(list(reversed(labels)))
    rectangles = [row["slot"] for row in slots.values()]
    for x1,y1,x2,y2 in rectangles:
        assert 0 < x1 < x2 < WIDTH and TITLE_HEIGHT < y1 < y2 < (TITLE_HEIGHT + STAGE_HEIGHT)
        assert x2 <= 300 or x1 >= 980 or y2 <= 184 or y1 >= 536
    assert all(min(a[2],b[2]) <= max(a[0],b[0]) or min(a[3],b[3]) <= max(a[1],b[1])
               for a,b in combinations(rectangles,2))
    assert sum(box[2] <= 300 for box in rectangles) == min(count,4)

    ir = {"archetype":"fixture", "label_events":[dict(target_id=row["id"], text=row["text"], start_frac=0)
                                                for row in labels]}
    objects = [dict(id=row["id"], role="track", **slots[row["id"]]) for row in labels]
    scene = dict(duration=1, title="Managed labels", captions=[], measured_diagram=True, flow_layout=True)
    def frame(draw, registry, t):
        draw.rectangle((350+90*t,250,520+90*t,330), fill="#C14632")
    compiled = compile_scene(ir, scene, tmp_path, SimpleNamespace(relative=str), {"objects":objects}, frame)
    raw = compiled.render(tmp_path)
    video, layout = OverlayComposer().compose(scene, raw, 1, tmp_path)
    audit = lambda *_: {"passed":True}
    check = l0_check(video, raw, 1, layout, registered_audit=audit)
    assert check["passed"], check
    assert check["overlap_count"] == check["out_of_bounds_count"] == 0
    registry_path = tmp_path/"object_registry.json"
    registry = json.loads(registry_path.read_text())
    registry["events"][1]["box"] = registry["events"][0]["box"]
    registry_path.write_text(json.dumps(registry))
    overlap = l0_check(video, raw, 1, layout, registered_audit=audit)
    assert not overlap["passed"] and overlap["overlap_count"] == 1


def test_architect_model_cli_routes_only_synthesis_and_records_actual_usage(tmp_path, monkeypatch):
    import video_generation.client as gpt_request

    for key, value in (("DEEPSEEK_MODEL", "online-model"), ("DEEPSEEK_BASE_URL", "https://example.invalid"),
                       ("DEEPSEEK_API_KEY", "test-key")):
        monkeypatch.setenv(key, value)
    sent = []
    def request(prompt, **kwargs):
        sent.append(kwargs.get("model"))
        model = "architect-revision" if kwargs.get("model") else "online-model"
        return SimpleNamespace(model=model, choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))]), {
            "completion_tokens": 42, "completion_tokens_details": {"reasoning_tokens": 18}, "total_tokens": 62}
    monkeypatch.setattr(gpt_request, "request_deepseek_token", request)
    script = Path(__file__).resolve().parents[2]/"scripts/evolve_primitive.py"
    cli = runpy.run_path(str(script))
    def evolve(gap, architect, **kwargs):
        assert architect.ask("primitive_match", "choose", {}) == {"ok": True}
        ticket = evolution.GapTicket("Two paths", "CAPABILITY_GAP", None, "Pair", (), ())
        assert architect.synthesize(ticket, {}, None, {"stage":"stage_a"}) == {"ok": True}
        return {"status":"mock"}
    monkeypatch.setitem(cli["main"].__globals__, "evolve_primitive", evolve)
    destination = tmp_path/"run"
    monkeypatch.setattr(sys, "argv", [str(script), "--gap", "fixture.json", "--out", str(destination),
                                     "--architect-model", "offline-test-model"])
    cli["main"]()
    assert sent == [None, "offline-test-model"]
    ledger = json.loads((destination/"calls/model_calls.json").read_text())
    events = [json.loads(line)["payload"] for line in (destination/"evolution.jsonl").read_text().splitlines()]
    for record in (ledger[1], events[1]):
        assert record["requested_architect_model"] == "offline-test-model"
        assert record["architect_model"] == "architect-revision"
        assert record["reasoning_tokens"] == 18 and record["output_tokens"] == 42 and record["answer_tokens"] == 24
    assert "architect_model" not in ledger[0] and "architect_model" not in events[0]


@pytest.mark.skipif(not Path("/root/autodl-tmp/code2biovideo/env").is_dir(), reason="Requires renderer sandbox host")
def test_controlled_sdk_exemplar_passes_all_thirteen_checks(tmp_path):
    from biology_expert.evolution.sdk_exemplar import CONTROLLED_EXEMPLAR_LOGIC, CONTROLLED_EXEMPLAR_MANIFEST

    manifest = CONTROLLED_EXEMPLAR_MANIFEST
    source = assemble_primitive_module(manifest, CONTROLLED_EXEMPLAR_LOGIC)
    out = tmp_path / "all-checks"
    report = evolved_runtime.sandbox_call(source.encode(), "verify", destination=out, primitive_name=manifest["name"])
    assert conformance.conformance_passed(report, require_behavior=True), {k: v for k,v in report["checks"].items() if not v["passed"]}
    assert len(report["checks"]) == 13
    confinement = report["checks"]["local_output_confinement"]
    assert confinement["check"] == 13 and len(confinement["measurements"]) == 9
    assert all(row["passed"] for row in confinement["measurements"])
    if folder := os.getenv("BIOVIDEO_CHECK13_REPORT_DIR"):
        (Path(folder)/"check13-exemplar.json").write_text(json.dumps(report, indent=2))
    assert report["checks"]["connector_integrity"]["measurements"]
    assert all(row["passed"] for row in report["checks"]["delayed_onset_gating"]["measurements"])
    assert len(list((out/"behavior_probes").glob("*/scene.mp4"))) == 7
    assert set(read_primitive_metadata(source)["CAPABILITIES"]) == set(manifest["capabilities"])
    assert not conformance.conformance_passed(successful_report(), require_behavior=True)
    example = manifest["example_spec"]
    ir = example | {"archetype":manifest["name"], "colors":example["colors"] | {"connector":"#A8A8A8"}}
    with pytest.raises(ValueError, match=r"colors.reference \(#A8A8A8\) and colors.connector \(#A8A8A8\).*RGB channel diff >= 60"):
        evolved_runtime.sandbox_call(source.encode(),"validate",{"ir":ir},primitive_name=manifest["name"])


def test_controlled_manifest_does_not_publish_unverified_claims():
    from biology_expert.evolution.sdk_exemplar import CONTROLLED_EXEMPLAR_MANIFEST

    manifest = CONTROLLED_EXEMPLAR_MANIFEST
    probes = manifest["behavior_probes"]
    with_extra = manifest | {
        "capabilities": manifest["capabilities"] + ["unverified_extra"],
    }
    normalized = normalize_manifest(with_extra)
    assert set(normalized.capabilities) == set(manifest["capabilities"])
    auxiliary_counts = probes["disjoint_color_counts"] | {"#EA7712": 3}
    with pytest.raises(ValueError, match="Exclude connector, rung"):
        normalize_manifest(manifest | {"behavior_probes": probes | {"disjoint_color_counts": auxiliary_counts}})


def test_reserved_names_include_archived_and_staging_but_redundancy_excludes_them(tmp_path, monkeypatch):
    directory = tmp_path/"registry"
    directory.mkdir()
    stage(directory)
    manifest = directory/"registry_manifest.json"
    contents = json.loads(manifest.read_text())
    contents["primitives"].append({"name":"prior_shape", "module_file":"prior_shape.py", "status":"archived"})
    manifest.write_text(json.dumps(contents))
    gap = tmp_path/"gap.json"
    gap.write_text(json.dumps({"trigger_topic":"A track changes", "failure_mode":"L1_UNEXPRESSIBLE",
                               "missing_topology":"Hold, then open"}))

    def ask(purpose, instruction, context):
        if purpose == "primitive_match":
            assert NAME not in context["installed"] and "prior_shape" not in context["installed"]
            return {"decision":"CREATE_NEW","closest":"flow_chain","reason":"Timed motion"}
        assert NAME in context["reserved_names"] and "prior_shape" in context["reserved_names"]
        assert "reserved_names" in instruction
        # Valid model payload with an unoccupied name, using the ordinary assembler.
        return {"manifest": MANIFEST | {"name":"timed_track_motion"}, "logic_code": LOGIC}

    monkeypatch.setattr(evolution,"sandbox_call",lambda *args,**kwargs: successful_report())
    result = evolution.evolve_primitive(gap, evolution.PrimitiveArchitect(ask), directory=directory, replaces=NAME)
    assert result["name"] == "timed_track_motion"
    assert result["status"] == "staging"
    assert [row["status"] for row in json.loads(manifest.read_text())["primitives"]] == ["archived","archived","staging"]


def test_evolution_persists_measured_single_channel_side(tmp_path, monkeypatch):
    from biology_expert.evolution.sdk_exemplar import CONTROLLED_EXEMPLAR_LOGIC, CONTROLLED_EXEMPLAR_MANIFEST

    gap = tmp_path/"gap.json"
    gap.write_text(json.dumps({"trigger_topic":"Show paired tracks", "failure_mode":"L1_UNEXPRESSIBLE"}))
    def ask(purpose, prompt, context):
        if purpose == "primitive_match":
            return {"decision":"CREATE_NEW","closest":"flow_chain","reason":"Continuous tracks"}
        return {"manifest":CONTROLLED_EXEMPLAR_MANIFEST,"logic_code":CONTROLLED_EXEMPLAR_LOGIC}
    report = {"passed":True,"checks":{name:{"passed":True}
              for name in (*conformance.CHECKS,*conformance.BEHAVIOR_CHECKS)}}
    report["checks"]["single_side_exclusivity"]["single_channel_side"] = "lower"
    monkeypatch.setattr(evolution,"sandbox_call",lambda *args,**kwargs:report)
    directory = tmp_path/"registry"
    entry = evolution.evolve_primitive(gap,evolution.PrimitiveArchitect(ask,require_behavior=True),directory=directory)
    persisted = json.loads((directory/"registry_manifest.json").read_text())["primitives"][0]
    assert "single_channel_side" not in CONTROLLED_EXEMPLAR_MANIFEST["visual_limits"]
    assert persisted["visual_limits"]["single_channel_side"] == "lower"
    assert archetypes.ArchetypeRegistry(True,primitive_dir=directory).plugins[entry["name"]].visual_limits["single_channel_side"] == "lower"


def test_staged_local_span_loads_measured_single_channel_side(frozen_local_span_plugin):
    plugin = frozen_local_span_plugin
    assert plugin.source_sha256 == "0dbe77e5abade063176ae5cda9c09207736cb19e6d6d27b0a3f9cc73e7802358"
    assert plugin.visual_limits["single_channel_side"] == "upper"
