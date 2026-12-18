"""Run the actual agent with real text calls and a fixed offline textbook source pool."""
import sys,json
from pathlib import Path
from unittest.mock import patch
from biovideoagent.agents.researcher import ResearchTools,Researcher
from biovideoagent.retrieval.passage_search import curated_sources
from evals.research.variants import ComparisonModels, baseline

def run(base):
    base.mkdir(exist_ok=False)
    sources = curated_sources('diaphragm breathing sodium potassium inhalation exhalation neuron',limit=8)
    targets = [('inhale','吸气时膈肌向哪个方向运动？'),('exhale','呼气时膈肌是收缩还是放松？'),
               ('sodium','钠离子流入时神经元内部电位如何变化？')]
    assert all(any(s['evidence_id']==key for s in sources) for key,_ in targets)
    modes=['legacy','system','native']
    for i,(key,q) in enumerate(targets):
        for mode in modes[i:]+modes[:i]:
            root=base/(key+'-'+mode)
            model=ComparisonModels(root, 8, baseline(mode))
            try:
                with patch.object(ResearchTools,'_search',return_value=sources), patch(
                    'biovideoagent.agents.researcher.curated_sources',return_value=[]):
                    facts=Researcher(object(), settings=model.settings, max_actions=2).run(root,dict(request=q),
                        model.ask,lambda *args:None)
                result=[c['evidence_id'] for c in facts['claims']]
                print(key,mode,'PASS',result,flush=True)
            except ValueError as e:
                print(key,mode,type(e).__name__,str(e)[:90],flush=True)
if __name__=='__main__':
    run(Path(sys.argv[1]))
