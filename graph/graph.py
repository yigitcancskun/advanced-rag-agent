from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

from graph.chains.router import question_router
from graph.node_constants import (
    GENERATE,
    GRADE_DOCUMENTS,
    GRADE_GENERATION,
    RETRIEVE,
    WEBSEARCH,
)
from graph.nodes.generate import generate
from graph.nodes.grade_documents import grade_documents
from graph.nodes.grade_generation import grade_generation
from graph.nodes.retrieve import retrieve
from graph.nodes.web_search import web_search
from graph.state import GraphState

load_dotenv()

# Sonsuz döngüye girmemek için toplam üretim sayısı sınırlı.
MAX_ATTEMPTS = 3


def route_question(state: GraphState) -> str:
    source = question_router.invoke({"question": state["question"]})
    print(f"ROUTE QUESTION: {source.datasource}")
    return WEBSEARCH if source.datasource == "websearch" else RETRIEVE


def decide_to_generate(state: GraphState) -> str:
    return WEBSEARCH if state["web_search"] else GENERATE


def decide_after_grading(state: GraphState) -> str:
    """Dayanaksız cevap yeniden üretilir; yetersiz cevap için web'e bakılır."""
    if state["verdict"] == "useful" or state["attempts"] >= MAX_ATTEMPTS:
        return END
    if state["verdict"] == "not_useful" and not state.get("searched"):
        return WEBSEARCH
    return GENERATE


workflow = StateGraph(GraphState)

workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(WEBSEARCH, web_search)
workflow.add_node(GENERATE, generate)
workflow.add_node(GRADE_GENERATION, grade_generation)

workflow.set_conditional_entry_point(
    route_question, path_map=[RETRIEVE, WEBSEARCH]
)
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
    GRADE_DOCUMENTS, decide_to_generate, path_map=[WEBSEARCH, GENERATE]
)
workflow.add_edge(WEBSEARCH, GENERATE)
workflow.add_edge(GENERATE, GRADE_GENERATION)
workflow.add_conditional_edges(
    GRADE_GENERATION, decide_after_grading, path_map=[WEBSEARCH, GENERATE, END]
)

app = workflow.compile()
