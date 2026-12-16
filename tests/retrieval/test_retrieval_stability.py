import re
from pathlib import Path

import pytest
import requests

from biology_expert.retrieval import sources as research
from biology_expert.science.contract_builder import ScientificEvidenceRetriever
from biology_expert.retrieval.textbook_discovery import chapter_groups, rank_chapters


def chapter(index, name, parent="Nervous System Signaling", book="Introductory Science"):
    return {"id": str(index), "chapter_title": name, "parent_chapter_title": parent,
            "book_title": book, "canonical_url": f"https://example.org/section-{index}"}


def test_textbook_gap_replan_expands_selected_parent_chapters_and_adjacent_siblings(tmp_path):
    rows = [chapter(1, "Membrane Structure"), chapter(2, "Ion Channel Gating"),
            chapter(3, "Signal Transfer"), chapter(4, "Integration"),
            chapter(5, "Motor Outputs", "Sensory Integration"),
            chapter(6, "Reflexes", "Sensory Integration"),
            chapter(7, "Different book", book="Comparative Science")]
    by_parent = {items[0]["parent_chapter_title"]: key for key, items in chapter_groups(rows[:6]).items()}

    class Retriever:
        def textbook_catalog(self):
            return rows, []

        def textbook_candidates(self, queries, *, excluded):
            return [], []

        def fetch(self, url, _):
            assert url in {rows[1]["canonical_url"], rows[4]["canonical_url"]}
            return {"url": url, "evidence_id": url, "title": "Mechanisms", "content_sha256": url,
                    "passages": [{"location": "text", "text": "Channel gating controls saltatory conduction in some axons, allowing the signal to propagate from one exposed segment to the next across insulated intervals along the same fiber."}]}

    from biology_expert.workflows.artifacts import save
    save(tmp_path / "research_rounds.json", [{"source_route": research.TEXTBOOK, "round": 0,
         "attempts": [rows[0]["canonical_url"]], "filters": [{"evidence_id": "old", "accepted": False}],
         "research_gap": {"missing_mechanisms": ["saltatory conduction"]}}])

    def ask(stage, _, context):
        if stage == "research_replan":
            assert "Signal Transfer" in {item["chapter_title"] for item in context["adjacent_textbook_candidates"]}
            assert {item["parent_id"] for item in context["textbook_parent_chapters"]} >= set(by_parent.values())
            return {"action": "rewrite_query", "source_route": research.TEXTBOOK,
                    "search_queries": ["saltatory conduction"], "parent_chapter_ids": list(by_parent.values())}
        if stage == "textbook_select":
            candidates = {row["id"]: row for row in context["candidates"]}
            assert set(candidates) == {"2", "3", "4", "5", "6"}
            assert candidates["2"]["gap_recall"] == "adjacent_sibling"
            assert candidates["4"]["gap_recall"] == "selected_parent"
            return {"candidate_ids": ["2", "5"]}
        if stage == "source_relevance":
            return {"sources": [{"id": key, "accepted": True} for key in context["sources"]]}
        if stage == "fact_sheet":
            passage = next(iter(context["passages"]))
            return {"claims": [{"id": f"C{i}", "statement": "Channels govern saltatory conduction.",
                                "passage_id": passage} for i in range(3)],
                    "learning_objectives": ["Explain saltatory conduction."]}
        assert stage == "fact_review"
        return {"decision": "PASS", "passed_ids": ["C0", "C1", "C2"]}

    events = []
    facts = research.freeze_facts(tmp_path, {"request": "Explain saltatory conduction."},
                                  ask, lambda *row: events.append(row), Retriever())
    assert facts["verified"]
    assert any(row[1] == "TEXTBOOK_GAP_EXPANDED" for row in events)


def test_gap_priority_queries_strip_long_sentences_and_idf_downweights_generic_terms():
    long = "Explain how wall pressure can alter the signal and cause the ligand binding affinity to change"
    gap = {"missing_mechanisms": [long]}
    result = research.prioritize_textbook_gap(
        {"search_queries": [long, "enzyme allostery"]}, [{}], gap)
    assert result["search_queries"][0] == "enzyme allostery"
    assert long not in result["search_queries"]
    assert all(len(query.split()) <= 5 for query in result["search_queries"])
    rows = [chapter(i, "Wall pressure", "") for i in range(20)] + [chapter(21, "Allostery", "")]
    assert rank_chapters(rows, ["wall allostery"])[0]["id"] == "21"


def test_epmc_fulltext_circuit_breaker_trips_after_two_consecutive_500_or_timeouts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    client = ScientificEvidenceRetriever(tmp_path)
    calls = []
    monkeypatch.setattr(client, "textbook_catalog", lambda: ([], []))
    monkeypatch.setattr("biology_expert.science.contract_builder.time.sleep", lambda _: None)

    def get(url, **_):
        if "/search?" in url:
            return SimpleNamespace(json=lambda: {"resultList": {"result": [
                {"id": str(i), "pmcid": f"PMC{i}", "abstractText": f"Signal transmission in pathway {i} depends on selective channel opening and controlled movement through the junction between adjacent regions."}
                for i in range(1, 5)]}})
        calls.append(url)
        if "/PMC1/" in url:
            response = requests.Response()
            response.status_code = 500
            raise requests.HTTPError("Full text failed", response=response)
        if "/PMC2/" in url:
            raise requests.ReadTimeout("Full text timed out")
        pytest.fail(f"Unexpected full text after open circuit: {url}")

    monkeypatch.setattr(client, "get", get)
    # Exercise the orchestration path that emits the structured domain event.
    from biology_expert.workflows.artifacts import save
    save(tmp_path / "research_rounds.json", [{"source_route": research.TEXTBOOK, "round": 0,
         "research_gap": {"missing_mechanisms": ["signal transmission"]}}])
    events = []

    def ask(stage, _, context):
        if stage == "research_replan":
            return {"action": "switch_source_tier" if context["source_route"] == research.TEXTBOOK else "escalate_human",
                    "source_route": research.LITERATURE, "search_queries": ["signal transmission processes"]}
        assert stage == "source_relevance"
        assert len(context["sources"]) == 4
        return {"sources": []}

    with pytest.raises(ValueError, match="No independently verified fact sheet"):
        research.freeze_facts(tmp_path, {"request": "Explain signal transmission."},
                              ask, lambda *row: events.append(row), client)
    assert [url.split("/")[-2] for url in calls] == ["PMC1", "PMC1", "PMC2"]
    opened = [row[2] for row in events if row[1] == "EPMC_FULLTEXT_CIRCUIT_OPEN"]
    assert len(opened) == 1 and opened[0]["consecutive_fulltext_failures"] == 2


def test_no_topic_hardcoding_in_prompts_and_code():
    folder = Path(__file__).resolve().parents[2] / "src/biology_expert"
    forbidden = re.compile(r"\b(?:plant cells?|plasmolysis|osmosis|turgor|wilting|passive transport|"
                           r"abdominal wall|blood pressure|saltatory conduction|enzyme allostery)\b"
                           r"|植物细胞|渗透|质壁分离|膨压|萎蔫|腹壁|血压", re.I)
    assert not [p for p in folder.rglob("*.py") if forbidden.search(p.read_text(encoding="utf-8"))]
