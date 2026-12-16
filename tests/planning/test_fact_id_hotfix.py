import json
from types import SimpleNamespace

import pytest

from biology_expert.retrieval.textbook_discovery import OpenStaxCatalog, rank_chapters
from biology_expert.retrieval.sources import freeze_facts
from biology_expert.workflows.artifacts import load


def test_fact_review_accepts_pass_with_extra_lo_ids_and_normalizes_objectives(tmp_path):
    class Retriever:
        def textbook_candidates(self, queries, *, excluded):
            return [{"id": "s", "canonical_url": "https://example.org/source"}], []

        def fetch(self, url, topic_id):
            return {"evidence_id": "s", "url": url, "title": "Source", "passages": [
                {"location": "body",
                 "text": "The reference describes a measurable change in shape when an external force acts on a structure."}]}

    for omitted in (None, "c3"):
        root = tmp_path / str(omitted)
        events = []
        submitted = [f" C{i} " for i in range(1, 6) if f"c{i}" != omitted] + ["lo1", "lo2", "lo3"]

        def ask(stage, _prompt, context):
            if stage == "research_plan":
                return {"search_queries": ["shape change"]}
            if stage == "textbook_select":
                return {"candidate_ids": ["s"]}
            if stage == "source_relevance":
                return {"sources": [{"id": "s", "accepted": True}]}
            if stage == "fact_sheet":
                return {"claims": [{"id": f"c{i}", "statement": f"Claim {i}", "passage_id": "1"}
                                   for i in range(1, 6)],
                        "learning_objectives": [{"id": "lo1", "statement": "Describe the change."},
                                                "Identify the cause.", {"text": "Compare the states."}]}
            if stage == "fact_review":
                assert context["facts"]["learning_objectives"] == [
                    "Describe the change.", "Identify the cause.", "Compare the states."]
                return {"decision": "PASS", "passed_ids": submitted}
            assert stage == "research_replan"
            return {"action": "escalate_human"}

        def freeze():
            return freeze_facts(root, {"request": "Describe a shape change."}, ask,
                                lambda *row: events.append(row), Retriever())

        if omitted:
            with pytest.raises(ValueError, match="No independently verified fact sheet"):
                freeze()
            review = load(root / "research_rounds.json")[0]["review"]
            assert review["decision"] == "BLOCKED"
            assert review["blocking_reason"] == "Not all claim IDs passed: c3"
            assert not (root / "fact_sheet.json").exists()
        else:
            facts = freeze()
            assert facts["verified"] and facts["review"]["passed_ids"] == [f"c{i}" for i in range(1, 6)]
        assert any(row[1] == "PASSED_IDS_NORMALIZED" and row[2]["discarded_ids"] == ["lo1", "lo2", "lo3"]
                   for row in events)


def test_openstax_toc_filters_non_content_backmatter_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOVIDEO_TOC_CACHE", str(tmp_path / "toc.json"))
    pages = [
        ("Key Terms", "1-key-terms"), ("Chapter Summary", "1-chapter-summary"),
        ("Review Questions", "1-review-questions"),
        ("Critical Thinking Questions", "1-critical-thinking-questions"),
        ("Visual Connection Questions", "1-visual-connection-questions"),
        ("Exercises", "exercises"), ("Preface", "preface"), ("Index", "index"),
        ("Introduction", "1-introduction"), ("Further Reading", "2-review-questions"),
        ("2.4 Introduction to the Topic", "2-4-introduction-to-the-topic"),
        ("3.1 Measures and an Index", "3-1-measures-and-an-index"),
    ]
    tree = {"title": "Generic book", "contents": [{"title": title, "slug": slug} for title, slug in pages]}
    html = "<script>" + json.dumps({"content": {"book": {"tree": tree}}}) + "</script>"
    catalog = OpenStaxCatalog(tmp_path, lambda _: SimpleNamespace(text=html), books={"book": "Generic book"})
    for _ in range(2):
        rows, errors = catalog.discover()
        assert not errors
        assert {row["chapter_title"] for row in rows} == {title for title, _ in pages[-2:]}
        assert len(rank_chapters(rows, ["review questions and exercises"])) == 2
