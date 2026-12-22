from typing import Any, Dict

from graph.state import GraphState
from ingestion import get_retriever


def retrieve(state: GraphState) -> Dict[str, Any]:
    print("------------RETRIEVE-----------")
    return {"documents": get_retriever().invoke(state["question"])}
