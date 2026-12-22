from typing import TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict, total=False):
    """
    Attributes:
        question: kullanıcının sorusu
        documents: cevaba bağlam olan dokümanlar
        generation: LLM cevabı
        web_search: alakasız doküman çıktı, web araması gerekiyor
        searched: web araması yapıldı mı
        attempts: kaç kez cevap üretildi
        verdict: "useful" | "not_grounded" | "not_useful"
    """

    question: str
    documents: list[Document]
    generation: str
    web_search: bool
    searched: bool
    attempts: int
    verdict: str
