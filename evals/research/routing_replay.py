"""Hold each failed query fixed and measure translation through review, separate from autonomous runs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
from unittest.mock import patch

from .routing import scenarios, decision, configure
from .routing_chain import corpus, search, TASKS, ComparisonModels, Researcher, ResearchTools, load, save, BudgetExhausted


def replay(base, attempt):
    root = base/'translation'/str(attempt)
    root.mkdir(parents=True,exist_ok=False)
    model = ComparisonModels(root, 4, configure('G'))
    calls = base/'chain/7-F/calls'
    entry = load(calls/'model_calls.json')[attempt - 1]
    src = calls/'deepseek_raw'/f"{entry['call_id']}.response.json"
    original = json.loads(load(src)['choices'][0]['message']['content'])
    q, key, _, _ = TASKS[7]
    pool = corpus()
    def ask(purpose, prompt, ctx):
        if purpose == 'research_action':
            return original
        return model.ask(purpose, prompt, ctx)
    facts = {}
    with patch.object(ResearchTools,'_search',lambda self,tier,query:search(pool,query)), patch(
            'biovideoagent.agents.researcher.curated_sources',return_value=[]):
        try:
            facts = Researcher(object(), settings=model.settings, max_actions=1).run(
                root,dict(request=q),ask,lambda *args:None)
        except (ValueError,BudgetExhausted) as exc:
            if isinstance(exc,ValueError) and 'Research tools exhausted' not in str(exc):
                raise
    query = load(root/'research_agent.json')['steps'][0]['args']['query']
    eid = pool[key]['evidence_id']
    save(root/'score.json',dict(raw=original['query'],query=query,
        before=eid in [s['evidence_id'] for s in search(pool,original['query'])],
        after=eid in [s['evidence_id'] for s in search(pool,query)],
        passed=bool(facts.get('verified')) and any(c['evidence_id']==eid for c in facts['claims']),
        calls=len(model.ledger.rows)))


if __name__=='__main__':
    base=Path(sys.argv[1])
    jobs=[(base/'guard/original',i,'G',case) for i,case in enumerate(scenarios())
          if i<36 and case[1]['downloaded']]
    assert len(jobs)==24
    (base/'guard/original').mkdir()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(decision,jobs))
    for i in (1,2):
        replay(base,i)
