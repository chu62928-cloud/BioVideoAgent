import pytest

from biovideoagent.agents.researcher import freeze_facts, bind_claims, grade
from biovideoagent.retrieval.figure_gap import approved_sources
from biovideoagent.workflows.artifacts import load

TEXT = "Energy is transferred from one organism to another as one organism consumes the other."
SOURCE = {"evidence_id":"E1","url":"https://example.org/energy","title":"Energy transfer",
          "passages":[{"location":"p1","text":TEXT}]}
CORE = {"id":"c1","tier":"mechanism","statement":TEXT,"passage_id":"1"}
BRIDGE = {"id":"c2","tier":"instantiation","statement":"Energy flows along the requested chain.",
          "principle_ids":["c1"],"passage_id":"1"}


def test_tiered_review_and_grounding():
    passages = {"1":(SOURCE,SOURCE["passages"][0])}
    proposal = {"claims":[CORE, BRIDGE], "learning_objectives":["Explain the energy flow."],
                "forbidden_outcomes":[BRIDGE["statement"]]}
    draft = bind_claims(proposal,passages)
    assert draft["forbidden_outcomes"] == []
    with pytest.raises(ValueError, match="mechanisms"):
        bind_claims(proposal | {"claims":[CORE, BRIDGE | {"principle_ids":["missing"]}]}, passages)
    checks = [{"id":"c1","status":"supported","quote":TEXT},
              {"id":"c2","status":"compatible","reason":"Uses the stated eating sequence."}]
    review = {"coverage":True,"missing_mechanisms":[],"checks":checks}
    assert grade(draft,review)["decision"] == "PASS"
    for quote in ("", "another example"):
        adverse = review | {"checks":[checks[0],{"id":"c2","status":"contradicted","quote":quote}]}
        assert grade(draft,adverse)["findings"][0]["status"] == "insufficient"
    assert grade(draft,review | {"coverage":False})["decision"] == "REVISE"


def test_agent_dispatch_recovery_dedup_and_resume(tmp_path):
    class Retriever:
        def textbook_candidates(self, queries, *, excluded):
            return [], []
        def encyclopedia_candidates(self, queries):
            return [{"canonical_url":SOURCE["url"], "id":"1"}], []
        def fetch_encyclopedia(self, row):
            return SOURCE
        def retrieve(self, scope, plan, *, excluded):
            query = plan["search_queries"][0]
            assert "PUB_TYPE:review" in query and "TITLE:reconstruction" in query
            return {"evidence":[], "failures":[]}

    actions = iter([("search_textbook","energy transfer"),("search_textbook","energy transfer"),
                    ("search_encyclopedia","energy transfer"),("search_within_evidence","eating sequence"),
                    ("search_literature","energy transfer")])
    reviews = []
    def ask(purpose, prompt, context):
        if purpose == "research_action":
            tool,query=next(actions)
            return {"tool":tool,"query":query} | ({"evidence_id":"E1"} if tool=="search_within_evidence" else {})
        if purpose == "source_relevance":
            return {"sources":[{"id":k,"accepted":True} for k in context["sources"]]}
        if purpose == "fact_sheet":
            return {"claims":[CORE], "learning_objectives":["Energy transfer"]}
        assert purpose == "fact_review"
        reviews.append(context)
        return {"checks":[],"coverage":False,"missing_mechanisms":["missing direction"]}
    task = {"request":"Explain energy transfer."}
    def run():
        freeze_facts(tmp_path,task,ask,lambda *args:None,Retriever(),max_actions=5)
    with pytest.raises(ValueError,match="exhausted"):
        run()
    with pytest.raises(ValueError,match="exhausted"):
        run()
    state = load(tmp_path/"research_agent.json")
    assert len(reviews) == len(state["reviewed"]) == 1
    assert state["steps"][1]["status"] == state["steps"][3]["status"] == "CHANGE_TOOL_OR_QUERY"
    assert approved_sources(tmp_path) == [SOURCE]
