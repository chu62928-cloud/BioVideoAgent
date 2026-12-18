"""Offline contract tests with real validators, gateway, cache and ledger."""
import json
from types import SimpleNamespace

import pytest

from biovideoagent.models.clients import client
from biovideoagent.models.gateway import PhaseModels
from biovideoagent.models.research_outputs import draft_facts, review_facts
from biovideoagent.models.research_protocol import action_issues
from biovideoagent.models.structured import OutputError, decode_object
from biovideoagent.review.evidence_review import EvidenceHold, verify
from biovideoagent.review.science_output import locate
from tests.review.test_science_review import CHECK, EVENT, FACTS, QUOTE, SHOT, intent


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"):
        monkeypatch.setenv(key, "offline")
    replies, calls = [], []

    def send(prompt, **options):
        calls.append((prompt, options))
        value = replies.pop(0)
        raw = value if isinstance(value, str) else json.dumps(value)
        return SimpleNamespace(model="offline", choices=[SimpleNamespace(
            message=SimpleNamespace(content=raw))]), {}

    monkeypatch.setattr(client, "request_deepseek_token", send)
    return PhaseModels(tmp_path, 8), replies, calls


@pytest.mark.parametrize("raw", ['{"a":1,"a":2}', '[]', '{"a":NaN}', '{} {}', '{"a":1e500}'])
def test_ambiguous_or_nonfinite_json_rejected(raw):
    with pytest.raises(OutputError):
        decode_object(raw)


def test_all_fields_and_bindings_reported_together(tmp_path, gateway):
    models, replies, calls = gateway
    broken = {"checks": [CHECK | {"scope": "SUPPORTED in part", "timing": True,
        "citations": [{"source_id": "x:0", "quote": "An invented assertion."}]}]}
    replies.extend([broken, {"checks": [CHECK]}])
    assert intent(tmp_path, models.ask)["status"] == "PASS"
    system, user = calls[1][1]["chat_options"]["messages"]
    assert system["content"].startswith(calls[0][1]["chat_options"]["messages"][0]["content"])
    assert "SUPPORTED in part" not in system["content"]
    prompt = user["content"]
    correction = json.loads(prompt.split("Input JSON:\n")[-1])["format_repair"]
    assert correction["previous_output"] == broken
    errors = {item["path"]: item for item in correction["errors"]}
    assert set(errors) == {"checks[0].scope", "checks[0].timing", "checks[0].citations[0].quote"}
    assert "NOT_ASSERTED" in errors["checks[0].scope"]["expected"]
    assert errors["checks[0].scope"]["received"] == "SUPPORTED in part"
    assert models.ledger.rows[-1]["format_retry"]
    assert intent(tmp_path, models.ask)["status"] == "PASS" and len(calls) == 2


def test_invalid_scientific_data_never_replayed_as_cache(tmp_path, gateway):
    models, replies, calls = gateway
    wrong = {"checks": [CHECK | {"scope": "SUPPORTED with qualifications"}]}
    replies.extend([wrong, wrong, {"checks": [CHECK]}])
    with pytest.raises(EvidenceHold) as failure:
        intent(tmp_path, models.ask)
    assert failure.value.report["status"] == "EVIDENCE_FORMAT_REQUIRED"
    assert failure.value.report["issues"][0]["path"] == "checks[0].scope"
    assert not list(models.root.glob("text_*.json"))
    assert intent(tmp_path, PhaseModels(tmp_path, 8).ask)["status"] == "PASS"
    assert len(calls) == 3


def test_corrupted_gateway_hit_is_rechecked(tmp_path, gateway):
    models, replies, calls = gateway
    args = ("scene_plan_review", "Plan", {})
    ok = {"decision": "PASS", "blocker_issues": []}
    replies.extend([ok, ok])
    assert models.ask(*args) == ok
    cached, = models.root.glob("text_*.json")
    cached.write_text('{"decision":"PASS","blocker_issues":false}')
    assert models.ask(*args) == ok and len(calls) == 2


@pytest.mark.parametrize("change", [{"decision": "REVIEW"}, {"direction": "UNSUPPORTED"}])
def test_repair_cannot_promote_prior_negative(tmp_path, change):
    answers = iter([CHECK | change | {"scope": "invalid"}, CHECK])
    with pytest.raises(EvidenceHold):
        intent(tmp_path, lambda *_: {"checks": [next(answers)]})


def test_second_stage_reuses_the_same_contract(tmp_path):
    calls = []
    def ask(purpose, prompt, context):
        calls.append((purpose, context))
        row = CHECK | {"unit_id": "a/one"}
        return {"checks": [row if len(calls) == 2 else row | {"direction": "text"}]}
    result = verify(tmp_path, "Question", FACTS, {"scenes": [SHOT]}, ask, None, phase="storyboard")
    assert result["status"] == "PASS"
    assert calls[1][0] == "science_storyboard"
    assert calls[1][1]["format_repair"]["errors"][0]["path"] == "checks[0].direction"


def test_quote_is_recovered_from_the_original_source(tmp_path):
    original = QUOTE[:-1] + " ."
    facts = {"claims": [FACTS["claims"][0] | {"support": "Start. " + original}]}
    result = intent(tmp_path, lambda *_: {"checks": [CHECK]}, facts=facts)
    quote = result["checks"][0]["citations"][0]
    assert quote["offset"] == 7 and quote["quote"] == original


@pytest.mark.parametrize("source,quote", [
    ("An example 2 .5 degrees.", "An example 2.5 degrees."),
    ("A statement . A statement .", "A statement."),
    ("Not moving left .", "Not moving right."),
    ("The mass is 11 .", "The mass is 11."),
    ("A statement .More", "A statement."),
])
def test_quote_mismatch_is_not_fuzzy_matched(source, quote):
    assert locate(source, quote) is None


def test_budget_interruption_is_not_a_format_retry(tmp_path, gateway):
    _, replies, calls = gateway
    replies.append({"checks": []})
    with pytest.raises(EvidenceHold) as failure:
        intent(tmp_path, PhaseModels(tmp_path, 1).ask)
    assert failure.value.report["status"] == "EVIDENCE_UNMEASURED"
    assert len(calls) == 1


def test_research_action_collects_dynamic_parameter_errors():
    errors = action_issues({"tool": "search_within_evidence", "query": "  ", "evidence_id": "X"},
                           {"tools": ["search_within_evidence"], "downloaded": {"E1": "Book"}})
    assert {e["path"] for e in errors} == {"query", "evidence_id"}


def test_repair_draft_with_original_passages():
    row = dict(id="c1", tier="mechanism", passage_id="1", statement="A statement.")
    calls = []
    def ask(purpose, instruction, context):
        calls.append(context)
        return {"claims": [row if len(calls) == 2 else row | {"passage_id": "9"}],
                "learning_objectives": ["An objective"]}
    answer = draft_facts(ask, "Draft", {"passages": {"1": {}}}, lambda draft: draft)
    assert answer["claims"] == [row]
    assert calls[1]["format_repair"]["errors"][0]["path"] == "claims[0].passage_id"


def test_substantive_fact_rejection_does_not_trigger_format_repair():
    rejected = {"coverage": False, "missing_mechanisms": ["missing movement"], "checks": []}
    replies = iter([rejected])
    assert review_facts(lambda *_: next(replies), "Review", {"facts": FACTS}) == rejected


def test_vision_repair_remembers_rejection_across_invalid_middle_response(tmp_path, monkeypatch):
    for name in ("QWEN_BASE_URL", "DASHSCOPE_API_KEY", "QWEN_MODEL"):
        monkeypatch.setenv(name, "offline")
    models = PhaseModels(tmp_path, 3)
    image = tmp_path / "sample.png"
    image.write_bytes(b"offline")
    outputs = iter([{"verdict": "REVISE", "morphology_pass": False}, {},
                    {"verdict": "PASS", "morphology_pass": True, "mechanism_pass": True,
                     "findings": [], "actionable_fix": "", "visual_clarity_pass": True}])
    monkeypatch.setattr(models.ledger, "call", lambda *args: json.dumps(next(outputs)))
    with pytest.raises(OutputError, match="Preserve prior rejection"):
        models.vision("l1_review", "visual_clarity_pass", image, "scene", diagram=True)
    assert not list(models.root.glob("vision_checked_*"))


def test_invalid_fact_verdict_cannot_override_negative_findings():
    replies = iter([
        {"coverage": "True", "missing_mechanisms": [], "checks": [{"id": "x", "status": "contradicted"}]},
        {"coverage": True, "missing_mechanisms": [], "checks": [{"id": "x", "status": "supported"}]},
    ])
    with pytest.raises(OutputError, match="negative finding"):
        review_facts(lambda *_: next(replies), "Review", {"facts": FACTS})


def test_invalid_evidence_shape_and_nested_source_ids(tmp_path):
    def ask(*args):
        return {"checks": [CHECK | {"scope": [], "citations": [{"source_id": [], "quote": QUOTE}]}]}
    with pytest.raises(EvidenceHold) as failure:
        intent(tmp_path, ask)
    paths = {e["path"] for e in failure.value.report["issues"]}
    assert paths == {"checks[0].scope", "checks[0].citations[0].source_id"}


def test_missing_tool_arguments_named():
    errors = action_issues({"tool": "search_within_evidence"},
                           {"tools": ["search_within_evidence"], "downloaded": {"E1": "Book"}})
    assert {e["path"] for e in errors} == {"query", "evidence_id"}


def test_retry_includes_unparsed_response_and_paths(tmp_path, gateway):
    models, replies, calls = gateway
    malformed = '{"checks": ["' + ("a" * 360)
    replies.extend([malformed, {"checks": [CHECK]}])
    assert intent(tmp_path, models.ask)["status"] == "PASS"
    retry = json.loads(calls[1][1]["chat_options"]["messages"][1]["content"].split("Input JSON:\n")[-1])["format_repair"]
    assert retry["previous_output"] == malformed
    assert retry["errors"][0]["code"] == "json"


def test_blank_blocker_does_not_enter_cache(tmp_path, gateway):
    models, replies, _ = gateway
    bad = {"decision": "REVISE", "blocker_issues": [" "]}
    replies.extend([bad, bad])
    with pytest.raises(ValueError, match=r"blocker_issues\[0\]"):
        models.ask("scene_plan_review", "Review", {})
    assert not list(models.root.glob("text_*.json"))


@pytest.mark.parametrize("field,decoy", [
    ("visual_clarity_pass", "no_embedded_text_pass"),
    ("no_embedded_text_pass", "visual_clarity_pass"),
])
def test_review_contract_ignores_untrusted_fields(tmp_path, monkeypatch, field, decoy):
    for name in ("QWEN_BASE_URL", "DASHSCOPE_API_KEY", "QWEN_MODEL"):
        monkeypatch.setenv(name, "offline")
    models = PhaseModels(tmp_path, 3)
    image = tmp_path / "sample.png"
    image.write_bytes(b"offline")
    valid = {"verdict": "PASS", "morphology_pass": True, "mechanism_pass": True,
             "findings": [], "actionable_fix": "", field: True}
    monkeypatch.setattr(models.ledger, "call", lambda *args: json.dumps(valid))
    result = models.vision("l1_review", json.dumps({"label": decoy}), image, "scene",
                           system_prompt="Review the observed motion.", diagram=field == "visual_clarity_pass")
    assert result[field] is True
