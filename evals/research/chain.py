"""Run the actual agent with real text calls and a fixed offline textbook source pool."""
import sys,json,os
from pathlib import Path
from unittest.mock import patch
from biology_expert.agents.researcher import ResearchTools,Researcher
from biology_expert.retrieval.passage_search import curated_sources
from biology_expert.models.gateway import PhaseModels

def run(base):
    base.mkdir(exist_ok=False)
    sources = curated_sources('diaphragm breathing sodium potassium inhalation exhalation neuron',limit=8)
    targets = [('inhale','吸气时膈肌向哪个方向运动？'),('exhale','呼气时膈肌是收缩还是放松？'),
               ('sodium','钠离子流入时神经元内部电位如何变化？')]
    assert all(any(s['evidence_id']==key for s in sources) for key,_ in targets)
    modes=['legacy','system','native']
    for i,(key,q) in enumerate(targets):
        for mode in modes[i:]+modes[:i]:
            os.environ['BIOVIDEO_RESEARCH_PROTOCOL']=mode
            root=base/(key+'-'+mode)
            model=PhaseModels(root,8)
            try:
                with patch.object(ResearchTools,'_search',return_value=sources), patch(
                    'biology_expert.agents.researcher.curated_sources',return_value=[]):
                    facts=Researcher(object(),max_actions=2).run(root,dict(request=q,engine='v6'),
                        model.ask,lambda *args:None)
                result=[c['evidence_id'] for c in facts['claims']]
                print(key,mode,'PASS',result,flush=True)
            except ValueError as e:
                print(key,mode,type(e).__name__,str(e)[:90],flush=True)
if __name__=='__main__':
    run(Path(sys.argv[1]))
