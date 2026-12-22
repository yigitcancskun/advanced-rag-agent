from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from eval import evaluate
from ingestion import read_sources


def test_dataset_is_consistent():
    cases = evaluate.load_cases()
    assert len({case["id"] for case in cases}) == len(cases)
    sources = set(read_sources())
    for case in cases:
        assert case["question"] and case["reference"]
        if case["route"] == "vectorstore":
            assert case["source"] in sources
            assert case["evidence"]
        else:
            assert case["route"] == "websearch"


def test_retrieval_hit_needs_both_source_and_evidence():
    case = {"source": "a", "evidence": "Araç  Kullanımı"}
    good = Document(page_content="ajanlarda araç\nkullanımı önemli", metadata={"source": "a"})
    wrong_source = Document(page_content=good.page_content, metadata={"source": "b"})

    assert evaluate.retrieval_hit([good], case)
    assert not evaluate.retrieval_hit([wrong_source], case)


def test_evaluate_case_and_summary(monkeypatch):
    case = {"id": "x", "route": "websearch", "question": "s?", "reference": "r"}
    monkeypatch.setattr(
        evaluate, "question_router",
        RunnableLambda(lambda _: SimpleNamespace(datasource="websearch")),
    )
    monkeypatch.setattr(
        evaluate, "app",
        RunnableLambda(lambda _: {
            "generation": "c", "verdict": "useful", "attempts": 2, "searched": True,
        }),
    )
    monkeypatch.setattr(
        evaluate, "judge", RunnableLambda(lambda _: SimpleNamespace(correct=False))
    )

    summary = evaluate.summarize([evaluate.evaluate_case(case, retrieval_only=False)])

    assert summary["routing_accuracy"] == 1.0
    assert summary["answer_accuracy"] == 0.0
    assert summary["avg_attempts"] == 2
    assert summary["retrieval_hit_rate"] is None
