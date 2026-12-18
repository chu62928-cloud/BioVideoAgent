from copy import deepcopy
from dataclasses import replace

import pytest

from biovideoagent.rendering.plugins import hinge_valve_aperture as hinge
from biovideoagent.agents.researcher import ResearchTools
from biovideoagent.retrieval.textbook_discovery import rank_chapters,bind_index_terms
from tests.workflow.test_harness_loop import Fixture
from tests.plugins.test_phase2b_plugins import aperture


def test_empty_draft_and_repeated_failure(tmp_path):
    fx=Fixture(tmp_path)
    args={"scene_id":"a"}
    result=fx.tool("a","render_and_check_l0")
    assert result["error"].startswith("NO_DRAFT_SAVED")
    fx.actions=[("render_and_check_l0",args)]*2
    fx.runner.producer.run(fx.runner,"a")
    assert fx.runner.ledger.scene("a")["status"]=="STOPPED_BUDGET"


def test_field_feedback_then_revision(tmp_path):
    fx=Fixture(tmp_path)
    plugin=fx.registry.plugins[hinge.NAME]
    fx.registry.plugins[hinge.NAME]=replace(plugin,compile=lambda spec,*_:spec,audit_l0=lambda *_:{"passed":True})
    good=aperture("curtain_cover")
    good["auxiliary_structures"]=[dict(id="cue",label="Cue",color="#FF9922",side="left",role="stimulus")]
    good["label_events"].append(dict(target_id="cue",text="Cue",start_frac=0))
    bad=deepcopy(good)
    bad["auxiliary_structures"][0]["side"]="center"
    with pytest.raises(ValueError,match=r"auxiliary_structures\[0\].side='center'.*'left', 'right', 'top'"):
        plugin.validate(bad)
    fx.actions=[("update_scene_spec",dict(scene_id="a",archetype=hinge.NAME,spec=bad)),
                ("render_and_check_l0",dict(scene_id="a")),
                ("update_scene_spec",dict(scene_id="a",archetype=hinge.NAME,spec=good)),
                ("render_and_check_l0",dict(scene_id="a")),("request_l1_review",dict(scene_id="a"))]
    fx.verdicts=["PASS"]
    fx.runner.producer.run(fx.runner,"a")
    assert fx.runner.ledger.scene("a")["status"]=="APPROVED"


@pytest.mark.parametrize("query",["solute diffusion down concentration gradient dynamic equilibrium",
                                  "passive transport diffusion concentration gradient equilibrium cell membrane"])
def test_catalogue_uses_publisher_terms(query):
    rows=[dict(chapter_title=title,canonical_url="https://openstax.org/books/b/pages/"+slug)
          for title,slug in [("Water","water"),("Seedless Vascular Plants","plants"),("Cell Membrane","membrane"),
                             ("Population Dynamics","population"),("5.2 Passive Transport","5-2-passive-transport")]]
    bind_index_terms(rows,'<div class="os-index-item"><span class="os-term">Diffusion</span><a data-page-slug="5-2-passive-transport"></a></div>')
    assert rows[-1] in rank_chapters(rows,[query],limit=3)


def test_empty_long_query_retries_once(monkeypatch):
    tool=ResearchTools(None,None,"",{},None,None,0,{}, {})
    queries=[]
    def search(tier,query):
        queries.append(query)
        return [] if len(queries)==1 else ["paper"]
    monkeypatch.setattr(tool,"_search",search)
    assert tool.search_literature("transport across membrane under chemical concentration gradient during steady state equilibrium") == ["paper"]
    assert len(queries)==2 and len(tool.step["short_query"].split())==4


def test_gradient_reports_expected_region_sides():
    from biovideoagent.rendering.plugins import spatial_gradient
    from tests.plugins.test_phase2b_plugins import field

    spec = field("open_medium")
    spec["regions"][0]["side"] = "left"
    with pytest.raises(ValueError, match=r"regions.*left.*open_medium.*center"):
        spatial_gradient.validate(spec)
