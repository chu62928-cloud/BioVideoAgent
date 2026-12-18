import json
from pathlib import Path

import pytest
from PIL import Image

from biovideoagent.rendering.diagram_compiler import presentation_callouts
from biovideoagent.rendering.overlay_composer import content_crop, ffmpeg, measure_layout, symbol_legend
from biovideoagent.workflows.video_continuity import DIMENSIONS, review_cuts, verdict


def test_identity_legend_and_timed_structural_leaders_preserve_bound_callouts():
    rows = [{"id": key, "label": key} for key in ("west", "inner", "center", "outer")]
    pop = {"id": "moving", "label": "Moving", "shape": "diamond", "color": "#CC3355"}
    labels = [{"target_id": row["id"], "text": row["label"], "appear_frac": 0} for row in [*rows, pop]]
    ir = {"compartments": rows, "particle_populations": [pop], "callouts": labels}
    shown = presentation_callouts(ir, [], 6)
    assert len(shown) == 4 and max(sum(row["appear_frac"] <= t < row["stop_frac"] for row in shown)
                                   for t in (0, .49, .5, .99)) == 2
    assert symbol_legend([pop]) == [pop]
    kept = presentation_callouts(ir, [{"kind": "leader", "entities": ["moving"]}], 6)
    assert labels[-1] in kept and "stop_frac" not in labels[0]


def test_crop_keeps_even_a_single_frame_edge_excursion(tmp_path):
    raw = tmp_path / "edge.mp4"
    ffmpeg("-y", "-f", "lavfi", "-i", "color=black:s=240x160:r=10:d=1", "-vf",
           "drawbox=x=80:y=70:w=20:h=20:color=white:t=fill,"
           "drawbox=x=204:y=42:w=12:h=12:color=white:t=fill:enable='eq(n,7)'",
           "-threads", 1, raw)
    x, y, w, h = content_crop(raw)
    assert 0 < x <= 80 and 0 < y <= 42 and x+w >= 216 and y+h >= 90


def test_transition_visible_at_first_frame_with_original_timed_condition():
    scene = {"duration": 4, "title": "Observation", "captions": [],
             "states": [{"state_id": "s", "start": 0, "end": 4, "condition_label": "At rest"}],
             "observable_contract": {"transition": {"kind": "replay", "cue": "Replay",
                                                    "allowed_change": "Return to opening"}}}
    layout = measure_layout(scene)
    conditions = [el for el in layout["elements"] if el["zone"] == "condition"]
    assert not layout["unplaced"] and not layout["overlap_count"]
    assert [(el["start"], el["end"], el["text"]) for el in conditions] == [
        (0, 2, "Replay  ·  At rest".replace("  ", " ")), (2, 4, "At rest")]



@pytest.mark.parametrize(("identity", "expected"), [
    ({"scene_id": "scene_01"}, [(0, 3, "s1", False), (3, 5, "s2", True), (5, 8, "s2", False)]),
    ({"scene_index": 0}, [(0, 3, "s1", False), (3, 5, "s2", True), (5, 8, "s2", False)]),
    ({"scene_id": "scene_02"}, [(0, 2, "s1", True), (2, 3, "s1", False), (3, 8, "s2", False)]),
])
def test_multistate_transition_cue_follows_first_or_incoming_change(identity, expected):
    scene = {
        **identity, "duration": 8, "title": "Local opening", "captions": [],
        "states": [
            {"state_id":"s1", "start":0, "end":3, "condition_label":"Intact paired DNA with closed flanks"},
            {"state_id":"s2", "start":3, "end":8, "condition_label":"Heat opens a fixed local span symmetrically"},
        ],
        "observable_contract":{"transition":{"kind":"condition_change", "cue":"Heat opens DNA span"}},
    }
    layout = measure_layout(scene)
    assert not layout["unplaced"] and not layout["overlap_count"]
    conditions = [el for el in layout["elements"] if el["zone"] == "condition"]
    assert [(el["start"], el["end"], el["state_id"], el["text"].startswith("Heat opens DNA span ·"))
            for el in conditions] == expected
    if expected[0][-1] is False:
        assert conditions[0]["text"] == "Intact paired DNA with closed flanks"


def reviewed():
    return {"checks": {name: {"before": "left evidence", "after": "right evidence",
                              "status": "PASS"} for name in DIMENSIONS}}


@pytest.mark.parametrize("status,expected", [("PASS", "PASS"), ("FAIL", "REVISE"), ("UNCERTAIN", "UNMEASURED")])
def test_cut_verdict_requires_complete_observations(status, expected):
    review = reviewed()
    review["checks"]["distribution"]["status"] = status
    review["fix"] = "Return the blue marker to its opening region."
    assert verdict(review) == expected
    del review["checks"]["indicator"]["before"]
    assert verdict(review) == "UNMEASURED"


@pytest.fixture
def cut_media(tmp_path):
    clips = []
    for name in ("red", "blue"):
        clip = tmp_path / (name+".mp4")
        ffmpeg("-y", "-f", "lavfi", "-i", f"color={name}:s=160x96:r=10:d=0.4", "-threads", 1, clip)
        clips.append(clip)
    movie = tmp_path / "movie.mp4"
    ffmpeg("-y", "-i", clips[0], "-i", clips[1], "-filter_complex",
           "[0:v][1:v]concat=n=2:v=1:a=0", "-threads", 1, movie)
    return movie, [{"scene_id": name} for name in ("first", "second")], clips


@pytest.mark.parametrize("mode,expected", [("continuous", "PASS"), ("cue", "PASS"), ("missing_cue", "REVISE"),
                                           ("incomplete", "UNMEASURED"), ("reversed", "UNMEASURED"), ("error", "UNMEASURED"),
                                           ("instrument_reset", "REVISE")])
def test_encoded_boundary_and_fail_closed(cut_media, tmp_path, mode, expected):
    movie, scenes, clips = cut_media
    if mode in ("cue", "missing_cue"):
        scenes[-1]["observable_contract"] = {"transition": {"kind": "time_jump", "allowed_change": "Advance",
                                                            "cue": "Later"}}
    class Reviewer:
        def vision(self, purpose, prompt, image, scene, *, references, context):
            board = Image.open(image)
            assert not references and board.getpixel((20, 68))[0] > 245
            assert board.getpixel((180, 68))[2] > 245
            review = reviewed()
            from biovideoagent.state import digest
            review["frame_tags"] = [f"{role}-{n}-{digest(image.parent / f'frame_{n:06}.png')[:5]}"
                                    for role, n in (("BEFORE", 3), ("AFTER", 4))]
            if mode == "reversed":
                review["frame_tags"].reverse()
            if mode == "error":
                raise ConnectionError("offline")
            if mode == "incomplete":
                del review["checks"]["distribution"]
            if mode == "missing_cue":
                review["checks"]["transition_cue"]["status"] = "FAIL"
                review["fix"] = "Show the transition on the incoming frame."
            return review
    marker = {"id": "level", "y": 2, "height": .1}
    indicators = [(None, marker), (marker | {"y": 1}, None)] if mode == "instrument_reset" else None
    report = review_cuts(movie, scenes, clips, tmp_path/"cuts", Reviewer(), indicators=indicators)
    assert report["cuts"][0]["frames"] == [3, 4]
    assert report["cuts"][0]["status"] == expected and report["passed"] == (expected == "PASS")


@pytest.mark.parametrize("bad_attempts", [1, 2, 3])
def test_cut_format_retry_preserves_candidate_and_repair_budget(cut_media,tmp_path,monkeypatch,bad_attempts):
    from types import SimpleNamespace
    from biovideoagent.workflows.production import LessonServices
    from biovideoagent.state import digest
    from tests.workflow.test_cross_scene_loop_and_gradient import approved_pair

    movie, _, clips = cut_media
    folder = tmp_path/"cut_review"
    root = tmp_path/"harness"
    root.mkdir()
    fx = approved_pair(root)
    scenes = [{"scene_id": sid} for sid in ("a","b")]
    calls = []
    def vision(purpose,prompt,board,scene,*,references, context):
        assert purpose == "cut_continuity"
        calls.append((digest(board),tuple(references)))
        if len(calls) > 1:
            assert "complete JSON cut review" in prompt
        if len(calls) <= bad_attempts:
            if len(calls) == 1:
                raise ValueError("Non-JSON response")
            return "Unstructured text"
        tags = [f"{role}-{n}-{digest(folder / f'frame_{n:06}.png')[:5]}"
                for role,n in (("BEFORE",3),("AFTER",4))]
        return reviewed() | {"frame_tags":tags,"fix":""}

    def stitch(*args,**kwargs):
        outcome = review_cuts(movie,scenes,clips,folder,SimpleNamespace(vision=vision))
        path = root/"cut.json"
        path.write_text(json.dumps(outcome))
        return movie, {"continuity":{"passed":outcome["passed"],"report":"cut.json"}}

    services = LessonServices(SimpleNamespace(root=root,stitch=stitch,relative=str),{})
    monkeypatch.setattr(services,"prepare",lambda _:{"scenes":scenes})
    blind_calls = []
    def review_fidelity(lesson, facts, assembly, *, scenes):
        blind_calls.append(assembly)
        return {"verdict":"PASS","video_sha256":digest(assembly)}
    monkeypatch.setattr("biovideoagent.workflows.production.review_lesson_fidelity", review_fidelity)
    fx.continuity = services.continuity
    result = fx.runner.run()
    assert result["release_status"] == ("CUT_REVIEW_REQUIRED" if bad_attempts == 3 else "VIDEO_APPROVED")
    assert len(calls) == min(bad_attempts+1,3) and len(set(calls)) == 1
    assert blind_calls == ([movie] if bad_attempts < 3 else [])
    assert fx.runner.ledger.db.execute("SELECT COUNT(*) FROM cut_repairs").fetchone()[0] == 0
    assert all(fx.runner.ledger.scene(sid)["status"] == "APPROVED" for sid in ("a","b"))


def test_symbol_style_persists_without_a_scoped_guide():
    from biovideoagent.rendering.diagram_ir import SharedDiagramRegistry

    registry = SharedDiagramRegistry()
    pop = {"id": "marker", "label": "Marker", "shape": "diamond", "color": "#1AA4CC"}
    ir = {"archetype": "molecular_interaction", "particle_populations": [pop.copy()]}
    registry.lock(ir, [])
    ir["particle_populations"] = [pop | {"shape": "circle", "color": "#FFFFFF"}]
    registry.lock(ir, [])
    assert symbol_legend(ir["particle_populations"]) == [pop]


@pytest.mark.parametrize("neighbor", ["PASS", "REVISE", "UNMEASURED"])
def test_repair_commits_only_after_target_and_neighbors_pass(tmp_path, monkeypatch, neighbor):
    from types import SimpleNamespace
    from biovideoagent.workflows.lesson import LessonRun
    from biovideoagent.workflows.artifacts import save

    run = LessonRun(tmp_path, {"duration": 6, "budget": 45})
    scenes = [{"scene_id": key, "modality_route": "PROGRAMMATIC_DIAGRAM"} for key in ("a", "b", "c")]
    baseline = {"video_sha256": "original"}
    run.state.data["scenes"]["b"] = baseline
    run.state.data["scenes"]["c"] = baseline
    media = {"continuity": {"report": "old.json", "passed": False}}
    def cut(left, right, status):
        return {"scenes": [left, right], "status": status}
    save(tmp_path/"old.json", {"cuts": [cut("a", "b", "REVISE"), cut("b", "c", "PASS")]})
    save(tmp_path/"trial.json", {"cuts": [cut("a", "b", "PASS"), cut("b", "c", neighbor)]})
    candidate = {"passed": True, "video_sha256": "corrected"}
    monkeypatch.setattr(run, "evaluate", lambda *args: candidate)
    monkeypatch.setattr(run, "stitch", lambda *args, **kwargs: (Path("candidate.mp4"),
                        {"continuity": {"passed": neighbor == "PASS", "report": "trial.json"}}))
    run.repair_cuts(scenes, {}, {}, Path("original.mp4"), media)
    assert run.state.data["scenes"]["b"] == (candidate if neighbor == "PASS" else baseline)


def test_cut_review_uses_incoming_action_and_preserves_both_legal_modes(cut_media, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from biovideoagent.agents import reviewer as scene_critic
    from biovideoagent.state import digest

    movie, scenes, clips = cut_media
    scenes[-1].update(modality_route="PROGRAMMATIC_DIAGRAM", duration=.4,
                     states=[{"start":0,"end":.4,"visual_state":"Held start, then advances"}],
                     observable_contract={
                         "initial_state":"Guide in the inherited pose",
                         "visible_action":"Guide advances after the boundary",
                         "transition":{"kind":"condition_change","allowed_change":"Guide advances","cue":"Advance"},
                     })

    def sample(clip, context, destination):
        assert clip == clips[-1] and context["review_state_midpoints"]
        destination.write_bytes(b"offline progression evidence")

    monkeypatch.setattr(scene_critic,"sample_sheet",sample)

    def vision(purpose,prompt,board,scene,*,references, context):
        assert purpose == "cut_continuity" and len(references) == 1
        assert "structure and transition_cue must both be PASS" in prompt
        assert "Never demand an instant completion in the first frame" in prompt
        assert "structural reset at the cut must be FAIL" in prompt
        assert "Guide in the inherited pose" in str(context) and "Guide advances after the boundary" in str(context)
        assert "Held start, then advances" in str(context)
        tags = [f"{role}-{n}-{digest(board.parent / f'frame_{n:06}.png')[:5]}"
                for role,n in (("BEFORE",3),("AFTER",4))]
        return reviewed() | {"frame_tags":tags,"fix":""}

    report = review_cuts(movie,scenes,clips,tmp_path/"progression",SimpleNamespace(vision=vision))
    assert report["passed"]
    context = report["cuts"][0]["context"]["opening"]
    assert context["initial_state"] == "Guide in the inherited pose"
    assert context["visible_action"] == "Guide advances after the boundary"
