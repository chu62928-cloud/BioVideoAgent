"""Exploratory follow-up. Keep new topics and supplementary runs apart from the main results."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from .routing import scenarios, decision, lookup_state
from .routing_chain import evaluate, TASKS

FRESH = [
    ('心脏瓣膜如何阻止血液倒流','Heart valves and blood flow','valve|backflow'),
    ('耳咽管怎样平衡压力','Eustachian tube and pressure','eustachian|auditory tube'),
    ('叶绿体的类囊体有什么作用','Thylakoids in chloroplasts','thylakoid|chloroplast'),
    ('髓鞘如何加快神经信号传导','Myelin and nerve conduction','myelin|saltatory'),
    ('皮肤出汗如何帮助散热','Sweating and body temperature','sweat|evaporat'),
    ('种子如何传播到远处','Seed dispersal','seed|dispers'),
]


def transfer():
    for i,(question,title,terms) in enumerate(FRESH):
        for kind in ('untried','tried','changed_gap'):
            docs = dict(E1='Blood groups',E2='Cell division',E3='Cartilage')
            eid = list(docs)[i%3]
            docs[eid] = title
            gap = {'missing_mechanisms':[question]}
            old = 'general biology'
            steps = [dict(args=dict(tool='search_textbook',query=old),status='REVISE')]
            if kind!='untried':
                steps.append(dict(args=dict(tool='search_within_evidence',evidence_id=eid,query='basic anatomy'),
                                  matches=['intro'],status='REVISE',
                                  lookup_gap=gap if kind=='tried' else dict(missing_mechanisms=['结构名称'])))
            ctx = dict(request=question, tools=['search_within_evidence','search_textbook'], observations=steps,
                       downloaded=docs, gap=gap, lookup_state=lookup_state(steps,gap,True))
            yield kind,ctx,terms,old,None if kind=='tried' else eid


def run(base):
    base.mkdir(exist_ok=False)
    jobs = [(base/'reuse', i,'G',case) for i,case in enumerate(scenarios()) if i>=36]
    jobs += [(base/'transfer', i,arm,case) for i,case in enumerate(transfer()) for arm in ('FG' if i%2 else 'GF')]
    for stage in ('reuse','transfer','chain'):
        (base/stage).mkdir()
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(decision,jobs):
            print(*result,flush=True)
        for result in pool.map(evaluate,[(base/'chain',i,'G') for i in range(len(TASKS))]):
            print(*result,flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
