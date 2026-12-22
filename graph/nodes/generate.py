from typing import Any, Dict

from graph.chains.generation import format_documents, generation_chain
from graph.state import GraphState


def generate(state: GraphState) -> Dict[str, Any]:
    print("----------GENERATE----------")
    generation = generation_chain.invoke(
        {
            "context": format_documents(state.get("documents", [])),
            "question": state["question"],
        }
    )
    return {"generation": generation, "attempts": state.get("attempts", 0) + 1}
