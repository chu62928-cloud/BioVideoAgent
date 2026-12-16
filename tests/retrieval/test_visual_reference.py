from biology_expert.retrieval.textbook_figures import rank_figures


def test_morphology_ranking_prefers_depicted_structures_over_wordy_table():
    request = "Explain the valve and flexible chamber during filling and emptying"
    table = {"caption": request, "alt_text": "This table shows chamber filling and emptying measurements."}
    shape = {"caption": "Chamber cutaway", "alt_text": "The flexible chamber and valve in section."}
    assert rank_figures([table, shape], request, {"claims": []})[0] == shape
