"""Graph akışını LLM, web ve veritabanı olmadan, sahte bileşenlerle sınar."""

from importlib import import_module
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

# graph.nodes paketi fonksiyonları modüllerle aynı adla dışa aktardığı için
# modülleri import_module ile alıyoruz.
graph_module = import_module("graph.graph")
generate_node = import_module("graph.nodes.generate")
grade_documents_node = import_module("graph.nodes.grade_documents")
grade_generation_node = import_module("graph.nodes.grade_generation")
retrieve_node = import_module("graph.nodes.retrieve")
web_search_node = import_module("graph.nodes.web_search")


def score(value):
    return SimpleNamespace(binary_score=value)


@pytest.fixture
def run(monkeypatch):
    """Graph'ı verilen not dizileriyle çalıştırır; her dizinin son değeri tekrarlanır."""

    def _run(route="vectorstore", relevant=(True,), grounded=(True,), useful=(True,)):
        calls = {"generate": 0, "web_search": 0}

        def scripted(values):
            queue = list(values)
            return RunnableLambda(
                lambda _: score(queue.pop(0) if len(queue) > 1 else queue[0])
            )

        def fake_generate(_):
            calls["generate"] += 1
            return f"cevap {calls['generate']}"

        def fake_search(_):
            calls["web_search"] += 1
            return "web sonucu"

        monkeypatch.setattr(
            graph_module,
            "question_router",
            RunnableLambda(lambda _: SimpleNamespace(datasource=route)),
        )
        monkeypatch.setattr(
            retrieve_node,
            "get_retriever",
            lambda: RunnableLambda(lambda _: [Document(page_content="belge")]),
        )
        monkeypatch.setattr(grade_documents_node, "retrieval_grader", scripted(relevant))
        monkeypatch.setattr(generate_node, "generation_chain", RunnableLambda(fake_generate))
        monkeypatch.setattr(web_search_node, "web_search_tool", RunnableLambda(fake_search))
        monkeypatch.setattr(grade_generation_node, "hallucination_grader", scripted(grounded))
        monkeypatch.setattr(grade_generation_node, "answer_grader", scripted(useful))

        return graph_module.app.invoke({"question": "soru?"}), calls

    return _run


def test_good_answer_ends_after_one_generation(run):
    result, calls = run()
    assert result["verdict"] == "useful"
    assert calls == {"generate": 1, "web_search": 0}


def test_irrelevant_document_triggers_web_search(run):
    result, calls = run(relevant=(False,))
    assert calls["web_search"] == 1
    assert [d.page_content for d in result["documents"]] == ["web sonucu"]


def test_ungrounded_answer_is_regenerated(run):
    result, calls = run(grounded=(False, True))
    assert result["generation"] == "cevap 2"
    assert result["verdict"] == "useful"
    assert calls["web_search"] == 0


def test_unhelpful_answer_falls_back_to_web_search(run):
    result, calls = run(useful=(False, True))
    assert result["verdict"] == "useful"
    assert calls == {"generate": 2, "web_search": 1}


@pytest.mark.parametrize("failing", ["grounded", "useful"])
def test_retries_are_bounded(run, failing):
    result, calls = run(**{failing: (False,)})
    assert calls["generate"] == graph_module.MAX_ATTEMPTS
    assert calls["web_search"] <= 1
    assert result["verdict"] != "useful"
