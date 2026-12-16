from evals.references.compare_types import compare


def test_typed_ranking_fixed_pool():
    for row in compare():
        if row["gold"]:
            assert row["typed"][0] in row["gold"], row
        else:
            assert row["typed"] == [], row
