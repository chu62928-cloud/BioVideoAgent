"""Offline checks for the two independent fidelity gates."""
import json
from types import SimpleNamespace

import pytest

from biovideoagent.review import blind_fidelity
from biovideoagent.evolution import evolution
from biovideoagent.harness.archetypes import ArchetypeRegistry
from biovideoagent.workflows.production import LessonServices
from biovideoagent.planning.visual_limits import CapabilityGap
from biovideoagent.agents.planner import plan
from biovideoagent.state import digest
from biovideoagent.workflows.artifacts import save
from biovideoagent.planning.visual_intent import freeze_visual_intent, omission_blockers
from tests.plugins.test_primitive_evolution import NAME, SHA, make_published, stage

INTENT = {
    "non_negotiable_visual_events": [
        {"event_id": "guide_binding", "subject_or_action": "guide binding",
         "visual_requirement": "Show a distinct guide attaching to each path.",
         "required_capabilities": ["independent_attachment"]},
    ],
    "omittable_details": ["Surface texture"],
}
PASS = {"verdict": "PASS", "failure_types": [], "findings": [], "summary": "Visible guide attachment."}
FAIL = {"verdict": "FAIL", "failure_types": ["TEXT_ONLY_SUBSTITUTION"], "summary": "Guide only in text.",
        "findings": [{"time_s": 2, "frame_evidence": "Caption names a guide; canvas only has two paths.",
                      "explanation": "No guide binds on screen."}]}


def test_blind_review_uses_only_media_request_and_retrieved_excerpts(tmp_path, monkeypatch):
    video = tmp_path / "final_video.mp4"
    video.write_bytes(b"video")
    request = "Show the guide attaching to its path."
    excerpts = [{"source":"https://textbook.example/lesson", "excerpt":"The guide attaches to a path."}]
    (tmp_path / "storyboard.json").write_text('{"archetype":"paired_local_span_growth","allowed_simplifications":[]}')
    monkeypatch.setattr(blind_fidelity, "probe", lambda _: {"duration":6, "fps":"30/1"})
    calls = []

    def sheet(frames, output, **options):
        assert len(frames) == 8
        assert all(row[0] == video and row[2].endswith(" s") for row in frames)
        assert frames[0][1] < .1 and frames[-1][1] > 5.9
        from PIL import Image
        Image.new("RGB", (1280, 392 * 4), "white").save(output)

    def vision(purpose, prompt, image, scene, *, context):
        from PIL import Image
        assert scene is None and context["video_sha256"] == digest(video)
        with Image.open(image) as board:
            assert board.getpixel((15, 100)) == (255, 255, 255)
            if purpose == "blind_motion_description":
                assert board.getpixel((15, 33)) == board.getpixel((15, 390)) == (8, 13, 21)
                assert set(context) == {"video_sha256"}
                assert request not in prompt and excerpts[0]["source"] not in prompt
                calls.append(purpose)
                return {"summary": "Two paths.", "findings": FAIL["findings"]}
            assert board.getpixel((15, 33)) == (255, 255, 255)
        assert purpose == "blind_fidelity_review"
        inputs = dict(context)
        inputs.pop("video_sha256")
        assert inputs.pop("masked_observations")["summary"] == "Two paths."
        assert inputs == {"user_prompt":request, "evidence_excerpts":excerpts}
        for key in ("allowed_simplifications", "visual_limits", "entity_style_guide", "observable_contract",
                    "visual_conventions", "paired_local_span_growth"):
            assert key not in prompt
        calls.append(purpose)
        return PASS

    monkeypatch.setattr(blind_fidelity, "contact_sheet", sheet)
    models = SimpleNamespace(vision=vision)
    result = blind_fidelity.run_blind_fidelity_review(models, video, request, excerpts, tmp_path)
    assert result["video_sha256"] == digest(video) and result["verdict"] == "PASS"
    assert json.loads((tmp_path / "blind_fidelity_report.json").read_text()) == result
    assert blind_fidelity.run_blind_fidelity_review(models, video, request, excerpts, tmp_path) == result
    assert calls == ["blind_motion_description", "blind_fidelity_review"]
    assert blind_fidelity.bound_pass(result, digest(video))


def test_non_negotiable_visual_event_is_frozen_before_routing(tmp_path):
    request = "Show a guide binding to each path."
    facts = {"claims":[{"id":"c1", "source_url":"https://textbook.example/process",
                        "support":"A guide attaches to each path.", "statement":"A claim"}]}
    calls = []

    def ask(purpose, prompt, context):
        calls.append(purpose)
        assert purpose == "non_negotiable_visual_events"
        assert set(context) == {"user_prompt", "evidence_excerpts", "known_visual_requirements"}
        assert "The guide" not in context.get("visual_limits", ())
        return INTENT

    locked = freeze_visual_intent(tmp_path, request, facts, ask)
    assert locked == INTENT
    with pytest.raises(CapabilityGap) as exc:
        plan({"request":request, "duration":15, "backend":"auto"}, facts, ask,
             visual_intent=locked, preflight_only=True)
    assert exc.value.details["non_negotiable_visual_events"][0]["event_id"] == "guide_binding"
    assert exc.value.details["required_capabilities"] == ["independent_attachment"]
    assert freeze_visual_intent(tmp_path, request, facts, ask) == locked
    assert calls == ["non_negotiable_visual_events"]


def test_anti_omission_blocks_caption_substitution_and_allows_auxiliary_detail():
    shot = {"scene_id":"scene_01",
            "observable_contract":{"allowed_simplifications":["Guide binding is conveyed by label."]},
            "states":[{"visual_state":"Guide binding is omitted and shown in text only."}]}
    issues = omission_blockers({"scenes":[shot]}, INTENT)
    assert len(issues) == 2 and all("SPECIFICATION_GAMING_OMISSION guide_binding" in x for x in issues)
    shot["observable_contract"]["allowed_simplifications"] = ["Surface texture is omitted."]
    shot["states"][0]["visual_state"] = "A small marker attaches to each path."
    assert omission_blockers({"scenes":[shot]}, INTENT) == []


def test_blind_failure_blocks_release_after_a_passing_cut(tmp_path, monkeypatch):
    video = tmp_path / "assembled.mp4"
    video.write_bytes(b"fixture")
    save(tmp_path/"storyboard.json", {"scenes":[]})
    lesson = SimpleNamespace(root=tmp_path, task={}, stitch=lambda *_, **__: (video, {"continuity":{"passed":True}}))
    services = LessonServices(lesson,{})
    monkeypatch.setattr("biovideoagent.workflows.production.review_lesson_fidelity",
                        lambda _,facts,movie,**kwargs: FAIL | {"video_sha256":digest(movie)})
    result = services.continuity([])
    assert result["passed"] is False and result["cut_continuity_passed"] is True
    assert result["release_blocker"] == "BLIND_FIDELITY_FAILED"
    assert not (tmp_path/"final_video.mp4").exists()


@pytest.mark.parametrize("bad", ["missing", "unbound", "fail"])
def test_promotion_rejects_missing_unbound_or_failed_blind_review(tmp_path, bad):
    registry = tmp_path / "registry"
    registry.mkdir()
    stage(registry)
    a, b = tmp_path/"a", tmp_path/"b"
    make_published(a,"Topic A")
    make_published(b,"Topic B")
    filename = b / "blind_fidelity_report.json"
    if bad == "missing":
        filename.unlink()
    elif bad == "unbound":
        save(filename, PASS | {"video_sha256":"f"*64})
    else:
        save(filename, FAIL | {"video_sha256":digest(b/"final_video.mp4")})
    with pytest.raises(ValueError, match="blind_fidelity_report"):
        evolution.promote_primitive(NAME, [a,b], directory=registry)
    assert NAME not in ArchetypeRegistry(primitive_dir=registry).plugins


def test_audit_core_demotes_without_rewriting_a_module(tmp_path):
    registry = tmp_path / "registry"
    registry.mkdir()
    stage(registry)
    a, b = tmp_path/"a", tmp_path/"b"
    make_published(a,"Topic A")
    make_published(b,"Topic B")
    evolution.promote_primitive(NAME,[a,b],directory=registry)
    assert evolution.audit_core_primitives(NAME,directory=registry)["results"][0]["status"] == "core"
    save(b/"blind_fidelity_report.json", FAIL | {"video_sha256":digest(b/"final_video.mp4")})
    result = evolution.audit_core_primitives(NAME,directory=registry)["results"][0]
    assert result["status"] == "staging"
    assert len(result["accepted_evidence"]) == 1
    assert result["blind_reviews"][1]["verdict"] == "FAIL"
    assert NAME not in ArchetypeRegistry(primitive_dir=registry).plugins
    assert digest(registry/(NAME+".py")) == SHA



def test_extractor_retries_unrequested_per_unit_cadence(tmp_path):
    import copy

    calls = []
    first = copy.deepcopy(INTENT)
    item = first["non_negotiable_visual_events"][0]
    item["visual_requirement"] = "Show one advancing path by adding elements one-by-one."
    item["required_capabilities"] = ["template_guided_growth"]
    final = copy.deepcopy(first)
    final["non_negotiable_visual_events"][0]["visual_requirement"] = "Show the output trace extending along its reference."

    def ask(purpose, prompt, context):
        calls.append(context)
        return first if len(calls) == 1 else final

    assert freeze_visual_intent(tmp_path, "Show a trace forming along its reference.", {}, ask) == final
    assert len(calls) == 2
    repair = calls[-1]["format_repair"]
    assert repair["previous_output"] == first
    assert "per-unit cadence" in repair["errors"][0]["expected"]
