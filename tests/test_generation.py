from langchain_core.documents import Document

from graph.chains.generation import format_documents, prompt


def test_retrieved_documents_reach_the_llm():
    docs = [Document(page_content="BIRINCI_BELGE"), Document(page_content="IKINCI_BELGE")]
    rendered = prompt.invoke(
        {"context": format_documents(docs), "question": "soru?"}
    ).to_string()

    assert "BIRINCI_BELGE" in rendered
    assert "IKINCI_BELGE" in rendered
    assert "soru?" in rendered
