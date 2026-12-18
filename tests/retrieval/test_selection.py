import json
from biovideoagent.retrieval.textbook_figures import rank_state_figures, scene_phases
from biovideoagent.retrieval.textbook_figures import scoped_references, reference_guidance, select_scene_figures
from biovideoagent.state import digest
from biovideoagent.models.gateway import PhaseModels
import base64
from types import SimpleNamespace


def test_morphology_excludes_chart_wrong_view_and_opposite_stage():
    scene = {"design": "frontal section", "states": [
        {"state_id": "a", "condition_label": "inhalation", "visual_state": "Lung during inhalation"},
        {"state_id": "b", "condition_label": "exhalation", "visual_state": "Lung during exhalation"}]}
    captions = ["Lung during exhalation, frontal view", "Lung during inhalation, lateral view",
                "Chart of lung volume during inhalation", "Lung during inhalation, frontal view"]
    figures = [{"figure_id": str(i), "caption": text, "alt_text": text} for i, text in enumerate(captions)]
    states = scene_phases(scene)
    assert rank_state_figures(states[0], states, scene, figures, set()) == [figures[3]]
    assert rank_state_figures(states[0], states, scene, figures[:3], set()) == []
    assert rank_state_figures(states[1], states, scene, figures, set()) == [figures[0]]


def test_review_request_contains_each_phase_image_and_assignment(tmp_path, monkeypatch):
    scene = {"scene_id": "s1", "states": [
        {"state_id": state, "condition_label": state, "visual_state": state + " of the diaphragm"}
        for state in ("inhalation", "exhalation")]}
    figures = []
    for i, state in enumerate(scene["states"]):
        file = tmp_path / f"{i}.jpg"
        file.write_bytes(bytes([i + 1]))
        figures.append({"figure_id": str(i), "caption": state["visual_state"], "alt_text": "",
                        "path": file.name, "sha256": digest(file)})
    paths = scoped_references(scene, {"downloaded_figures": figures}, tmp_path)
    sheet = tmp_path / "candidate.jpg"
    sheet.write_bytes(b"candidate")
    review = dict(verdict="PASS", morphology_pass=True,mechanism_pass=True,no_embedded_text_pass=True,findings=[],actionable_fix="")
    def send(**kwargs):
        blocks = kwargs["messages"][1]["content"]
        assert [base64.b64decode(b["image_url"]["url"].split(",")[1]) for b in blocks[1:]] == [
            b"candidate", b"\x01", b"\x02"]
        assert '"state_id": "inhalation"' in blocks[0]["text"] and '"image": 3' in blocks[0]["text"]
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                               message=SimpleNamespace(content=json.dumps(review)))], usage=None,
                               model="mock", model_dump_json=lambda **kwargs: "{}")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send)))
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: client)
    for name in ("DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL"):
        monkeypatch.setenv(name, "mock")
    assert PhaseModels(tmp_path, 5).vision("l1_review", "Check reference assignments.", sheet, "s1",
                                          references=paths, context={"source_assignments": paths.assignments}) == review


def test_explicitly_paired_plate_is_sent_once(tmp_path):
    scene = {"states": [{"state_id": s, "condition_label": s} for s in ("inhalation", "exhalation")]}
    file = tmp_path / "plate.jpg"
    file.write_bytes(b"fixture")
    report = {"downloaded_figures": [{"figure_id": "A", "caption": "Inhalation (a); exhalation (b)",
              "alt_text": "Paired diagram of the lungs", "path": file.name, "sha256": digest(file)}]}
    refs = scoped_references(scene, report, tmp_path)
    assert list(refs) == [file]
    assert [r["image"] for r in refs.assignments] == [2, 2]


def test_download_failure_is_retryable_and_separate_from_no_evidence(tmp_path):
    scene = {"states": [{"state_id": s, "condition_label": s} for s in ("larva", "egg")]}
    report = {"textbook_figures": [{"figure_id": "B", "caption": "Caterpillar on leaf",
              "alt_text": "Black and yellow caterpillar", "image_url": "https://www.nps.gov/example.jpg"}]}
    class Offline:
        calls = 0
        def get(self, *args, **kwargs):
            self.calls += 1
            raise OSError("offline")
    downloader = Offline()
    for _ in range(2):
        before = downloader.calls
        result = select_scene_figures(tmp_path, scene, report, downloader)
        assert [r["reason"] for r in result["selections"]] == ["download_failed", "no_depicted_state"]
        assert downloader.calls > before
