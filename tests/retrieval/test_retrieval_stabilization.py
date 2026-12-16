from biology_expert.retrieval.retrieval_quality import validate_queries
from biology_expert.retrieval.sources import freeze_facts
from biology_expert.workflows.artifacts import load

TASK = {"request": "Explain how sensory receptors detect pressure and relay electrical signals."}


def source(url):
    return {"url": url, "title": "Mechanism", "evidence_id": url, "content_sha256": url,
            "passages": [{"location": "body", "text": f"Source {url} describes how sensory receptors detect pressure and relay electrical signals under the conditions shown."}]}


class Retriever:
    def __init__(self, chapters=()):
        self.chapters = chapters
        self.searches = []
        self.fetched = []

    def textbook_candidates(self, queries, *, excluded):
        return [row for row in self.chapters if row["canonical_url"] not in excluded], []

    def encyclopedia_candidates(self, queries):
        return [], []

    def fetch(self, url, _):
        self.fetched.append(url)
        return source(url)

    def retrieve(self, scope, proposal, *, excluded):
        self.searches.append(validate_queries(proposal, scope))
        evidence = [source("https://example.org/article")] if len(self.searches) == 2 else []
        return {"evidence": evidence, "failures": []}


def run(root, retriever, stages, events, **options):
    def ask(purpose, prompt, context):
        if purpose == "research_plan":
            return {"search_queries": ["sensory receptors", "sensory physiology"]}
        if purpose == "source_relevance":
            return {"sources": [{"id": key, "accepted": True, "reason": "Relevant body"}
                                for key in context["sources"]]}
        if purpose == "fact_sheet":
            return {"claims": [{"id": str(i), "statement": f"Claim {i}", "passage_id": "1"}
                               for i in range(3)]}
        if purpose == "fact_review":
            return {"decision": "PASS", "passed_ids": ["0", "1", "2"]}
        return stages(purpose, prompt, context)

    return freeze_facts(root, TASK, ask, lambda *row: events.append(row), retriever, **options)


def test_wikipedia_available_by_default_and_can_be_disabled(tmp_path):
    import pytest
    for enabled in (False, True):
        def stages(purpose, prompt, context):
            assert purpose == "research_replan"
            assert ("WIKIPEDIA" in prompt) == enabled
            assert ("WIKIPEDIA" in context["available_tiers"]) == enabled
            return {"action": "escalate_human"}
        options = {} if enabled else {"enable_wikipedia": False}
        with pytest.raises(ValueError, match="No independently verified"):
            run(tmp_path / str(enabled), Retriever(), stages, [], **options)


def test_replan_same_tier_with_new_queries_normalizes_to_rewrite(tmp_path):
    retriever, events = Retriever(), []
    def stages(purpose, prompt, context):
        query = ("sensory receptors and pressure" if context["source_route"] == "TEXTBOOK"
                 else "sensory electrical signal transmission")
        return {"action": "switch_source_tier", "source_route": "EUROPE_PMC",
                "search_queries": [query]}
    assert run(tmp_path, retriever, stages, events)["verified"]
    assert len(retriever.searches) == 2
    assert any(row[1] == "NORMALIZED" and row[2]["action"] == "rewrite_query" for row in events)


def test_europe_pmc_short_query_auto_enriched_with_task_context(tmp_path):
    retriever = Retriever()
    def stages(purpose, prompt, context):
        queries = (["mechanoreception", "sensory pressure"] if context["source_route"] == "TEXTBOOK"
                   else ["sensory signal transmission"])
        return {"action": "switch_source_tier", "source_route": "EUROPE_PMC", "search_queries": queries}
    assert run(tmp_path, retriever, stages, [])["verified"]
    for original, query in zip(("mechanoreception", "sensory pressure"), retriever.searches[0]):
        assert query.casefold().startswith(original)
        assert 4 <= len(query.split()) <= 7
        assert len(query.casefold().split()) == len(set(query.casefold().split()))


def test_openstax_top24_and_textbook_gap_rewrite_merges_evidence(tmp_path):
    from biology_expert.retrieval.textbook_discovery import rank_chapters

    chapters = [{"id": str(i), "canonical_url": f"https://example.org/section-{i:02}",
                 "chapter_title": f"Sensory Receptors {i}"} for i in range(27)]
    assert len(rank_chapters(chapters, ["sensory receptors"])) == 24
    retriever = Retriever(chapters)
    def ask(purpose, prompt, context):
        if purpose == "research_plan":
            return {"search_queries": ["sensory receptors", "sensory physiology"]}
        if purpose == "textbook_select":
            assert len(context["candidates"]) == 24
            assert not ({row["canonical_url"] for row in context["candidates"]} & set(retriever.fetched))
            if retriever.fetched:
                assert "electrical transmission" in context["research_gap"]["missing_mechanisms"]
            return {"candidate_ids": [row["id"] for row in context["candidates"][:2]]}
        if purpose == "research_replan":
            assert context["source_route"] == "TEXTBOOK"
            return {"action": "rewrite_query", "source_route": "TEXTBOOK",
                    "search_queries": ["sensory physiology electrical transmission"]}
        if purpose == "source_relevance":
            return {"sources": [{"id": key, "accepted": True, "reason": "Relevant"}
                                for key in context["sources"]]}
        if purpose == "fact_sheet":
            passages = context["passages"]
            assert {row["source_url"] for row in passages.values()} == set(retriever.fetched)
            return {"claims": [{"id": str(i), "statement": f"Claim {i}", "passage_id": "1"} for i in range(3)]}
        if len(retriever.fetched) == 2:
            return {"decision": "REVISE", "research_gap": {"missing_mechanisms": ["electrical transmission"]}}
        return {"decision": "PASS", "passed_ids": ["0", "1", "2"]}

    assert freeze_facts(tmp_path, TASK, ask, lambda *_: None, retriever)["verified"]
    assert len(set(retriever.fetched)) == 4
    assert len(load(tmp_path / "research_rounds.json")) == 2
