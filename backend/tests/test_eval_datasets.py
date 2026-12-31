"""The evaluation datasets must be structurally sound before anything scores them."""
from app.eval.datasets import load_suite, validate_all


def test_all_suites_load_and_are_unique():
    counts = validate_all()
    assert counts["routing"] >= 20
    assert counts["tool_contracts"] >= 20
    assert counts["retrieval"] >= 20
    assert counts["answers"] >= 10


def test_retrieval_anchors_exist_in_the_fixture_corpus():
    from app.eval.datasets import fixture_documents

    corpus = fixture_documents()
    for row in load_suite("retrieval"):
        for gold in row["expected"]["gold"]:
            assert gold["doc"] in corpus, row["id"]
            assert gold["anchor"] in corpus[gold["doc"]], f"{row['id']}: anchor missing"
