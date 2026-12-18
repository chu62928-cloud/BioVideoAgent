from biovideoagent.agents.researcher import lookup_state
from biovideoagent.prompts.composition import policy
from evals.research.routing import ARMS, STAGE, configure, scenarios
from evals.research.variants import comparison_options
from biovideoagent.models.research_protocol import request_options
from biovideoagent.prompts.research import CHOOSE, CONDITIONAL_PRIORITY
import json
import os


def test_layouts_and_rule_isolation():
    cases = list(scenarios())
    assert len(cases)==60
    for kind, ctx, *_ in cases:
        joined = {}
        for arm in ARMS:
            msgs = comparison_options('research_action', STAGE, ctx, configure(arm))['messages']
            joined[arm] = '\n'.join(m['content'] for m in msgs)
            assert msgs[-1]['role']=='user' and ctx['request'] in msgs[-1]['content']
            if arm in ('E','F'):
                assert 'Select one tool' in msgs[1]['content'] and 'Select one tool' not in msgs[0]['content']
            assert ('Search an authoritative textbook first.' in joined[arm]) == (arm in ('C','D','E'))
        assert joined['C']==joined['D']==joined['E']==policy('research')+'\n'+STAGE+'\nInput JSON:\n'+json.dumps(ctx,ensure_ascii=False)
        assert joined['C+']==joined['D+']==joined['F']!=joined['C']


def test_gap_specific_history():
    step = dict(args=dict(tool='search_within_evidence',evidence_id='E1'),lookup_gap={'missing':['a']})
    rows = [step,dict(step,matches=[],error='unavailable')]
    assert not lookup_state(rows,step['lookup_gap'],True)['searched_for_current_gap']
    rows.append(dict(step,matches=[]))
    assert lookup_state(rows,step['lookup_gap'],True)['searched_for_current_gap']==['E1']
    assert not lookup_state(rows,{},True)['searched_for_current_gap']


def test_guard_preserves_other_sources_and_resets_on_new_gap():
    from biovideoagent.agents.researcher import eligible_context
    from biovideoagent.models.research_protocol import valid_action
    from evals.research.routing_guard import transfer
    fresh, tried, changed = [row[1] for row in list(transfer())[:3]]
    assert eligible_context(fresh)==fresh
    assert eligible_context(changed)==changed
    ctx=eligible_context(tried)
    assert len(tried['downloaded'])==3 and len(ctx['downloaded'])==2
    args=dict(tool='search_within_evidence',query='new terms',evidence_id='E1')
    assert not valid_action(args,ctx) and valid_action(dict(args,evidence_id='E2'),ctx)
    only=dict(tried,downloaded={'E1':'valves'})
    assert eligible_context(only)['tools']==['search_textbook']
    assert eligible_context(dict(only,tools=['search_within_evidence']))['downloaded']==only['downloaded']


def test_translation_keeps_tool_and_id_local():
    from biovideoagent.agents.researcher import english_action
    action = dict(tool='search_textbook',query='眼睛')
    calls=[]
    def ask(purpose, prompt, ctx):
        calls.append(purpose)
        return {'query':'eye','tool':'another'}
    translated = english_action(action, ask)
    assert translated == dict(action,query='eye')
    assert english_action(translated,ask)==translated
    local = dict(action,tool='search_within_evidence')
    assert english_action(local,ask)==local and calls==['english_query']


def test_repeated_local_query_is_scoped_to_current_gap():
    from biovideoagent.agents.researcher import duplicate_action
    args = dict(tool="search_within_evidence", evidence_id="E2", query="direction")
    step = dict(args=args, lookup_gap={"missing": ["a"]})
    assert duplicate_action([step], args, step["lookup_gap"], True)
    assert not duplicate_action([step], args, {"missing": ["b"]}, True)
    assert not duplicate_action([dict(step, error="timeout")], args, step["lookup_gap"], True)
    assert duplicate_action([step], args, {"missing": ["b"]}, False)


def test_production_matches_g_and_ignores_stale_layout_flags(monkeypatch):
    from biovideoagent.prompts.composition import RESEARCH, ResearchSettings, research_settings
    monkeypatch.delenv("BIOVIDEO_RESEARCH_PROTOCOL", raising=False)
    monkeypatch.setenv("BIOVIDEO_PROMPT_LAYOUT", "original")
    monkeypatch.setenv("BIOVIDEO_RESEARCH_GUARD", "0")
    before = os.environ.copy()
    for _, ctx, *_ in scenarios():
        for purpose in RESEARCH:
            instruction = CHOOSE + CONDITIONAL_PRIORITY if purpose == "research_action" else STAGE
            # Preserve the historical input. Production also hides reads without a document.
            expected = ctx
            if purpose == "research_action" and not ctx["downloaded"]:
                expected = dict(ctx, tools=[t for t in ctx["tools"] if t != "search_within_evidence"])
            assert request_options(purpose, instruction, ctx) == comparison_options(purpose, STAGE, expected, configure("G"))
    assert research_settings() == ResearchSettings()
    assert before == os.environ
