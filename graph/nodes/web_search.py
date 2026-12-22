from typing import Any, Dict

from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.documents import Document

from graph.state import GraphState

# DuckDuckGo API anahtarı istemez.
web_search_tool = DuckDuckGoSearchResults(max_results=3)


def web_search(state: GraphState) -> Dict[str, Any]:
    print("------WEB SEARCH (DuckDuckGo)------------")
    results = web_search_tool.invoke(state["question"])
    document = Document(page_content=str(results), metadata={"source": "web"})
    return {"documents": [*state.get("documents", []), document], "searched": True}
