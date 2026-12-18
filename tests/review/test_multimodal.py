import io
import json
from pathlib import Path
import re
from types import SimpleNamespace

from PIL import Image
import pytest

from biovideoagent.workflows import lesson as lesson_module
from biovideoagent.agents import reviewer as scene_critic
from biovideoagent.canvas_geometry import inspect_frame
from biovideoagent.planning.style import scene_context
from biovideoagent.retrieval.textbook_figures import build_morphology_reference, extract_figures, rank_figures, scoped_references
from biovideoagent.workflows.artifacts import save
from biovideoagent.state import digest

FACTS = {"claims": [{"id": "C1", "statement": "An enzyme binds its substrate."}]}


def test_openstax_figure_extraction_and_ranking_across_unseen_topics():
    html = """<figure><img src="../synapse.png" alt="Synaptic terminals">
    <figcaption>Figure 1. Transmission at a synapse.</figcaption></figure>
    <figure><img data-src="/images/enzyme.png" alt="Enzyme active site">
    <figcaption>An enzyme binds a substrate during catalysis.</figcaption></figure>
    <figure><img src="/images/nephron.png" alt="Nephron"><figcaption>Flow through a nephron.</figcaption></figure>
    <figure><img src="logo.png" alt="decorative logo"><figcaption>Decorative logo</figcaption></figure>
    <figure><img src="unlabeled.png"></figure>"""
    figures = extract_figures(html, "https://openstax.org/books/topic/page", "E01")
    assert len(figures) == 3
    assert figures[0]["image_url"] == "https://openstax.org/books/synapse.png"
    assert rank_figures(figures, "enzyme catalysis substrate", FACTS)[0]["image_url"].endswith("enzyme.png")
    assert rank_figures(figures, "synapse transmission", {"claims":[]})[0]["image_url"].endswith("synapse.png")
    assert rank_figures(figures, "flow nephron", {"claims":[]})[0]["image_url"].endswith("nephron.png")


def test_multimodal_morphology_blueprint_distillation_and_no_raw_figure_to_wan(tmp_path):
    saved = tmp_path / "chapter.txt"
    saved.with_suffix(".html").write_text('<figure><img src="/pic.png"><figcaption>Enzyme substrate binding</figcaption></figure>')
    save(tmp_path/"evidence.json", [{"url":"https://openstax.org/chapter", "evidence_id":"E1","saved_text":str(saved)}])
    save(tmp_path/"research_rounds.json", [{"filters":[{"accepted":True,"evidence_id":"E1"}]}])
    image = io.BytesIO()
    Image.new("RGB", (30,30), "blue").save(image, "PNG")

    class Models:
        def vision(self, role, prompt, path, scene, *, references, context):
            assert role == "visual_morphology_reference" and path.is_file()
            return {"entities":[{"entity":"enzyme", "geometry":"concave", "figure_index":1}]}

    class Retriever:
        def get(self, url, **kwargs):
            assert kwargs["kind"] == "visual"
            return SimpleNamespace(content=image.getvalue())

    task = {"request": "enzyme substrate binding"}
    report = build_morphology_reference(tmp_path, task, FACTS, Models(), lambda *args:None, Retriever())
    scene = {"title":"Binding by an enzyme", "observable_contract":{"claim_ids":["C1"]},
             "visual_morphology_reference":report["visual_morphology_reference"]}
    assert scene_context(scene, FACTS)["visual_morphology_reference"][0]["geometry"] == "concave"
    assert scoped_references(scene, report, tmp_path)
    assert "https://" not in json.dumps(scene_context(scene, FACTS)["visual_morphology_reference"])
    other = scene | {"title":"Whole organ"}
    assert not scoped_references(other, report, tmp_path)
    assert not scene_context(other, FACTS)["visual_morphology_reference"]
    from biovideoagent.rendering.plugins.wan_visual_engine import WanVisualEngine
    spec = {"entity_morphology":"A translucent enzyme", "single_motion_action":"It turns",
            "camera_and_lighting":"Side view", "negative_constraints":[]}
    engine = WanVisualEngine(None)
    assert str(scoped_references(scene, report, tmp_path)[0]) not in json.dumps(engine.image_request(scene, spec))
    with pytest.raises(ValueError, match="approved keyframe"):
        engine.motion(scene, spec, scoped_references(scene, report, tmp_path)[0], {}, tmp_path)
    empty = build_morphology_reference(tmp_path/"empty", task, FACTS, Models(), lambda *args:None, Retriever())
    assert not empty["visual_morphology_reference"]
    (tmp_path/"evidence/textbook_figures.json").unlink()
    class BadRetriever:
        def get(self, url, **kwargs):
            raise OSError("no image")
    assert not build_morphology_reference(tmp_path, task, FACTS, Models(), lambda *args:None, BadRetriever())["visual_morphology_reference"]


def label(name, box, order=0):
    return {"kind":"text", "name":name, "box":box, "colors":[[1,1,1]], "draw_order":order}


def test_l0_padded_text_overlap_catches_near_collision(monkeypatch):
    safe = [-7,-4,7,4]
    issues = inspect_frame([label("A",[0,0,1,1]),label("B",[.98,0,2,1])],safe,2)
    assert issues[0]["type"] == "text_overlap"
    assert issues[0]["time_s"] == 2
    monkeypatch.setattr(scene_critic, "probe", lambda _: dict(duration=5,width=1280,height=720,fps="30/1"))
    monkeypatch.setattr(scene_critic, "media_metrics", lambda _: dict(motion_score=1,jump_times=[]))
    assert not scene_critic.l0_check("", "", 5, {"elements":[]},
              {"pass":False,"sampling_times":[2],"issues":issues})["checks"]["in_canvas_layout"]


def test_l0_text_vs_foreground_shape_and_border_occlusion_without_container_false_positive():
    safe = [-7,-4,7,4]
    text = label("Inside",[-1,-.2,1,.2])
    small = {"kind":"shape","name":"slider","box":[-.6,-.3,.7,.3],"filled":True,"draw_order":1}
    large = {"kind":"shape","name":"container","box":[-5,-3,5,3],"filled":True,"draw_order":1,
             "border_segments":[([-5,3],[5,3])]}
    assert inspect_frame([text, small],safe,1)[0]["type"] == "text_shape_overlap"
    assert not inspect_frame([text, large],safe,1)
    assert inspect_frame([label("Border",[-1,2.8,1,3.2]), large],safe,1)[0]["type"] == "text_border_overlap"
    assert not inspect_frame([text,small | {"draw_order":-1}],safe,1)


def test_cross_scene_continuity_reuses_approved_end_frame_and_falls_back_on_reject(tmp_path, monkeypatch):
    raw = tmp_path/"wan_raw.mp4"
    raw.write_bytes(b"clean raw")
    save(tmp_path/"video_asset.json",{"sha256":digest(raw)})
    scene = {"scene_id":"scene_02","continuity_from_scene_id":"scene_01",
             "observable_contract":{"initial_state":"A resting subject"}}

    def ffmpeg(*args):
        assert raw in args
        args[-1].write_bytes(b"end frame")

    def review(models, scene, spec, path, **kwargs):
        return {"passed": passes, "spatial_topology_pass": passes, "keyframe_sha256":digest(path)}

    def stop_at_motion(scene, spec, key, approval, folder):
        assert key.name == ("continuity_keyframe.png" if passes else "keyframe.png")
        raise StopIteration

    monkeypatch.setattr("biovideoagent.workflows.visuals.review_keyframe",review)
    monkeypatch.setattr("biovideoagent.workflows.visuals.ffmpeg",ffmpeg)
    for passes in (True, False):
        run = lesson_module.LessonRun(tmp_path, {"budget":10})
        run.state.data["scenes"]["scene_01"] = {"passed":True, "render_mode":"WAN_I2V","raw":raw.name}
        monkeypatch.setattr(run.compiler,"compile",lambda *args, **kwargs: {})
        calls = []
        def first(scene, spec, folder):
            calls.append("t2i")
            key = folder/"keyframe.png"
            key.parent.mkdir(parents=True,exist_ok=True)
            key.write_bytes(b"new frame")
            return key
        def reviewed(models, scene, spec, path, **kwargs):
            passed = passes or path.name == "keyframe.png"
            return {"passed":passed, "spatial_topology_pass":passed,"keyframe_sha256":digest(path)}
        monkeypatch.setattr("biovideoagent.workflows.visuals.review_keyframe",reviewed)
        monkeypatch.setattr(run.wan,"keyframe",first)
        monkeypatch.setattr(run.wan,"motion",stop_at_motion)
        with pytest.raises(StopIteration):
            run.generate_visual(scene, FACTS, tmp_path/str(passes), None)
        assert calls == ([] if passes else ["t2i"])


def test_no_topic_hardcoding_in_prompts_and_code():
    root = Path(__file__).resolve().parents[2]
    banned = re.compile(r"\b(?:erythrocyte|red blood cells?|plant cells?|plasmolysis|wilting|turgor|chloroplast|semipermeable membrane|water potential bar)\b|https://openstax\.org/[^\s'\"]+\.(?:png|jpg|svg)\b",re.I)
    assert not [p for p in (root/"src/biovideoagent").rglob("*.py") if banned.search(p.read_text())]
