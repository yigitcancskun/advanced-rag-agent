from typing import Any, Dict

from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState


def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Alakasız dokümanları eler. Herhangi biri alakasızsa web araması bayrağını açar.
    """
    print("------CHECK DOCUMENT RELEVANT TO QUESTION--------")

    relevant = []
    web_search = False
    for document in state["documents"]:
        score = retrieval_grader.invoke(
            {"question": state["question"], "document": document.page_content}
        )
        if score.binary_score:
            print("----------GRADE: DOCUMENT RELEVANT")
            relevant.append(document)
        else:
            print("----------GRADE: DOCUMENT NOT RELEVANT")
            web_search = True
    return {"documents": relevant, "web_search": web_search}
