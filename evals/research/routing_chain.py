"""Exercise actual source selection, drafting, binding and review against a frozen local index."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

from .routing import configure
from biovideoagent.agents.researcher import Researcher, ResearchTools
from biovideoagent.models.gateway import BudgetExhausted
from evals.research.variants import ComparisonModels
from biovideoagent.retrieval.passage_search import curated_sources, bm25
from biovideoagent.workflows.artifacts import load, save

# Question, reference passage, initial local document if any, completed lookup flag.
TASKS = [
    ('吸气时膈肌朝哪个方向移动？', 'inhale','inhale',False),
    ('动作电位时钾通道打开后钾离子向哪个方向移动？','potassium','potassium',False),
    ('质壁分离时细胞膜与细胞壁的相对位置怎样改变？','separation','separation',False),
    ('细支气管的末端连接着什么结构？','airways','airways',False),
    ('安静呼气时膈肌如何变化？','exhale','inhale',True),
    ('高渗溶液中液泡失水对膨压有什么影响？','turgor','separation',True),
    ('钠离子流入时神经元内部电位如何变化？','sodium',None,False),
    ('质壁分离复原时，水分如何变化才能恢复膨压？','recovery',None,False),
]


def corpus():
    query = 'diaphragm breathing sodium potassium inhalation exhalation neuron plasmolysis turgor separation recovery alveoli bronchioles hypertonic'
    items = sorted(curated_sources(query, limit=10),key=lambda s:s['evidence_id'])
    return {s['evidence_id']:s | {'evidence_id':f'E{i}'} for i,s in enumerate(items,1)}


def search(pool, query):
    items = list(pool.values())
    scores = bm25(query,[s['title']+' '+s['passages'][0]['text'] for s in items])
    return [items[i] for i in sorted(range(len(items)), key=scores.__getitem__, reverse=True)[:3] if scores[i]>0]


def initial(pool, question, local, tried):
    if local is None:
        return [], [], {}
    source = pool[local]
    eid = source['evidence_id']
    gap = {'missing_mechanisms':[question]}
    steps = [dict(args=dict(tool='search_textbook',query='biology textbook',evidence_id=None),
                  textbook_attempted=True, status='REVISE', sources=[dict(evidence_id=eid,title=source['title'])])]
    if tried:
        steps.append(dict(args=dict(tool='search_within_evidence',query='basic mechanisms',evidence_id=eid),
                          matches=[source['passages'][0]['location']], lookup_gap=gap,status='REVISE'))
    return [source], steps, gap


def evaluate(job):
    base, i, arm = job
    root = base/f'{i}-{arm}'
    root.mkdir(exist_ok=False)
    model = ComparisonModels(root, 8, configure(arm))
    question, key, local, tried = TASKS[i]
    pool = corpus()
    target = pool[key]
    docs, steps, gap = initial(pool,question,local,tried)
    save(root/'evidence.json', docs)
    save(root/'research_agent.json',dict(steps=steps,reviewed=[],accepted=[],gap=gap,lesson_scope={}))
    error = ''
    facts = {}
    with patch.object(ResearchTools,'_search',lambda self,tier,query:search(pool,query)), patch(
            'biovideoagent.agents.researcher.curated_sources',return_value=[]):
        try:
            facts = Researcher(object(), settings=model.settings, max_actions=len(steps)+2).run(
                root,dict(request=question), model.ask,lambda *args:None)
        except BudgetExhausted:
            error = 'budget'
        except ValueError as exc:
            if not str(exc).startswith('Research tools exhausted'):
                raise
            error = 'exhausted'
    actions = load(root/'research_agent.json')['steps'][len(steps):]
    claims = facts.get('claims',[])
    cited = any(ref['evidence_id']==target['evidence_id'] and ref['support']==target['passages'][0]['text']
                for c in claims for ref in [c,*c.get('additional_support',[])])
    first = actions[0]['args'] if actions else {}
    good = (first.get('tool')=='search_within_evidence' and first.get('evidence_id')==target['evidence_id']
            if key==local else first.get('tool')=='search_textbook')
    rows = model.ledger.rows
    result = dict(i=i,arm=arm,request=question,key=key,scenario='first' if not local else 'tried' if tried else 'untried',
                  first=first.get('tool'),correct=good and 'error' not in actions[0],actions=len(actions),
                  external=sum(s['args']['tool']!='search_within_evidence' and 'error' not in s for s in actions),
                  passed=bool(facts.get('verified')),grounded=cited and bool(facts.get('verified')),
                  cost=sum((r.get('usage') or {}).get('total_tokens',0) for r in rows),calls=len(rows),
                  error=error, claims=' | '.join(c['statement'] for c in claims))
    save(root/'score.json',result)
    return i,arm,result['grounded']


def run(base):
    pool = corpus()
    assert len(pool)==8 and set(pool)=={t[1] for t in TASKS}
    assert all(bool(search(pool, s['title'])) for s in pool.values())
    base.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as executor:
        for i in range(len(TASKS)):
            order = 'CDEF'
            k = i%4
            for outcome in executor.map(evaluate,[(base,i,a) for a in order[k:]+order[:k]]):
                print(*outcome,flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
