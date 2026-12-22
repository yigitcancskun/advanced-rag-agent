from typing import Any, Dict

from graph.chains.answer_grader import answer_grader
from graph.chains.generation import format_documents
from graph.chains.hallucination_grader import hallucination_grader
from graph.state import GraphState


def grade_generation(state: GraphState) -> Dict[str, Any]:
    """Cevap dokümanlara dayanıyor mu ve soruyu yanıtlıyor mu?"""
    print("------CHECK GENERATION-------")
    grounded = hallucination_grader.invoke(
        {
            "facts": format_documents(state.get("documents", [])),
            "answer": state["generation"],
        }
    )
    if not grounded.binary_score:
        print("GENERATION IS NOT GROUNDED IN DOCUMENTS")
        return {"verdict": "not_grounded"}

    addresses = answer_grader.invoke(
        {"question": state["question"], "generation": state["generation"]}
    )
    if not addresses.binary_score:
        print("GENERATION DOES NOT ADDRESS THE QUESTION")
        return {"verdict": "not_useful"}

    print("GENERATION IS USEFUL")
    return {"verdict": "useful"}
