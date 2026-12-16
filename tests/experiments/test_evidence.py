import pytest

from biology_expert.retrieval import sources as source_module
from biology_expert.retrieval.passage_search import curated_sources
from biology_expert.state import digest
from biology_expert.retrieval.textbook_figures import phase_compatible, scoped_references


@pytest.mark.parametrize("topic,expected", [
    ("breathing diaphragm", {"inhale", "exhale"}),
    ("动作电位", {"sodium", "potassium"}),
    ("plant cell plasmolysis", {"turgor", "separation"}),
])
def test_curated_entries_pass_body_gate(topic, expected):
    sources = curated_sources(topic)
    passages = source_module._select_passages(sources, topic, None)
    assert expected <= {s["evidence_id"] for s, p in passages.values() if p["text"] and s["url"]}


def test_outside_corpus():
    assert curated_sources("plate tectonics") == []


@pytest.mark.parametrize("topic,caption,expected", [
    ("lung inhalation", "exhalation of air", False),
    ("depolarizing membrane", "repolarization phase", False),
    ("deplasmolysis", "plasmolysis in a plant cell", False),
    ("lung inhalation", "inspiration and expiration are compared", True),
    ("breathing cycle", "expiration", True),
])
def test_figure_phase(topic, caption, expected):
    assert phase_compatible(topic, caption) == expected


def test_select_specific_figure_and_abstain(tmp_path):
    path = tmp_path / "image"
    path.write_bytes(b"image fixture")
    def figure(key, alt):
        return {"figure_id": key, "path": path.name, "sha256": digest(path), "alt_text": alt, "caption": ""}
    scene = {"title": "diaphragm during inhalation"}
    report = {"visual_morphology_reference": [{"entity": "diaphragm", "figure_id": "out"}],
              "downloaded_figures": [figure("out", "Diaphragm during expiration")]}
    assert scoped_references(scene, report, tmp_path) == []
    report["visual_morphology_reference"].append({"entity": "diaphragm", "figure_id": "in"})
    report["downloaded_figures"].append(figure("in", "Diaphragm during inhalation"))
    assert scoped_references(scene, report, tmp_path) == [path]
