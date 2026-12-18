import json
from types import SimpleNamespace as NS

import pytest

from biovideoagent.agents.researcher import CHOOSE, CONDITIONAL_PRIORITY, grade
from biovideoagent.models.research_protocol import valid_action, request_options, decode_action

CTX = dict(tools=['search_textbook','search_within_evidence'],downloaded={'E1':'Book'},request='Question')
GOOD = dict(tool='search_textbook',query='plants')


@pytest.mark.parametrize('invalid', [
    {}, GOOD | {'query':123}, GOOD | {'query':' '}, GOOD | {'query':'x'*241},
    GOOD | {'tool':'other'}, GOOD | {'unexpected':True},
    GOOD | {'tool':'search_within_evidence'}, GOOD | {'lesson_scope':{'goal':'invented'}},
    GOOD | {'tool':'search_within_evidence','evidence_id':'E2'},
])
def test_invalid_action(invalid):
    assert not valid_action(invalid,CTX)


def test_protocols(monkeypatch):
    def options(ctx):
        return request_options('research_action', CHOOSE + CONDITIONAL_PRIORITY, ctx)
    monkeypatch.setenv('BIOVIDEO_RESEARCH_PROTOCOL','legacy')
    with pytest.raises(ValueError, match="BIOVIDEO_RESEARCH_PROTOCOL"):
        options(CTX)
    monkeypatch.setenv('BIOVIDEO_RESEARCH_PROTOCOL','system')
    assert [m['role'] for m in options(CTX)['messages']]==['system','user']
    assert 'tools' not in options(CTX)
    monkeypatch.setenv('BIOVIDEO_RESEARCH_PROTOCOL','native')
    payload=options(CTX | dict(downloaded={}))
    assert [t['function']['name'] for t in payload['tools']]==['search_textbook']
    assert 'Return JSON {tool' not in payload['messages'][0]['content']
    assert 'tools' not in request_options('fact_review', 'Review', {})
    assert 'tools' not in request_options('scene_plan_review','Review',{})


def test_native_decode():
    fn=NS(name='search_within_evidence',arguments=json.dumps(dict(evidence_id='E1',query='plant')))
    tool=NS(type='function',function=fn)
    assert valid_action(decode_action(NS(tool_calls=[tool])),CTX)
    for calls in [[],[tool,tool],None]:
        assert decode_action(NS(tool_calls=calls))=={}
    for args in ['{','[]','{"tool":"search_textbook"}']:
        fn.arguments=args
        assert decode_action(NS(tool_calls=[tool]))=={}


def test_fake_quote_and_missing_review_fail():
    draft={'claims':[dict(id='1',tier='mechanism',support='water')]}
    for checks in ([],[dict(id='1',quote='wrong',status='supported')]):
        result=grade(draft,dict(coverage=True,missing_mechanisms=[],checks=checks))
        assert result['decision']=='REVISE'


def test_configured_mode(monkeypatch):
    from biovideoagent.retrieval.passage_search import configured_mode
    monkeypatch.delenv('BIOVIDEO_RAG_MODELS', raising=False)
    assert configured_mode() == 'bm25'
    monkeypatch.setenv('BIOVIDEO_RAG_MODELS','models')
    assert configured_mode() == 'rerank'
