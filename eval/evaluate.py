"""
RAG sistemini eval/questions.jsonl üzerinde ölçer. OPENAI_API_KEY gerekir.

    python -m eval.evaluate                  # tam ölçüm
    python -m eval.evaluate --retrieval-only # yalnızca doküman bulma (ucuz)
    python -m eval.evaluate --limit 3        # hızlı deneme
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from graph.chains.router import question_router
from graph.graph import app
from ingestion import get_retriever

load_dotenv()

EVAL_DIR = Path(__file__).parent
QUESTIONS_FILE = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"


class Judgement(BaseModel):
    correct: bool = Field(description="Does the answer agree with the reference answer?")


judge = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Judge whether the answer is factually consistent with the reference answer "
            "and covers its main point. Extra correct detail is fine. The answer may be "
            "in a different language than the reference. Saying 'I don't know' is incorrect.",
        ),
        ("human", "Question: {question}\nReference: {reference}\nAnswer: {answer}"),
    ]
) | ChatOpenAI(model="gpt-5.1", temperature=0).with_structured_output(Judgement)


def load_cases(path: Path = QUESTIONS_FILE) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def retrieval_hit(documents, case: dict) -> bool:
    """Beklenen kaynaktan, kanıt metnini içeren bir parça bulundu mu?"""
    return any(
        document.metadata.get("source") == case["source"]
        and normalize(case["evidence"]) in normalize(document.page_content)
        for document in documents
    )


def rate(rows: list[dict], key: str):
    values = [row[key] for row in rows if key in row]
    return round(sum(values) / len(values), 3) if values else None


def summarize(rows: list[dict]) -> dict:
    return {
        "questions": len(rows),
        "errors": sum("error" in row for row in rows),
        "routing_accuracy": rate(rows, "route_ok"),
        "retrieval_hit_rate": rate(rows, "retrieval_hit"),
        "answer_accuracy": rate(rows, "correct"),
        "verified_rate": rate(rows, "verified"),
        "avg_attempts": rate(rows, "attempts"),
        "web_search_rate": rate(rows, "searched"),
    }


def evaluate_case(case: dict, retrieval_only: bool) -> dict:
    row = {"id": case["id"], "question": case["question"]}
    if case["route"] == "vectorstore":
        documents = get_retriever().invoke(case["question"])
        row["retrieval_hit"] = retrieval_hit(documents, case)
    if retrieval_only:
        return row

    route = question_router.invoke({"question": case["question"]}).datasource
    row["route_ok"] = route == case["route"]

    result = app.invoke({"question": case["question"]})
    row["answer"] = result["generation"]
    row["verified"] = result["verdict"] == "useful"
    row["attempts"] = result["attempts"]
    row["searched"] = result.get("searched", False)
    row["correct"] = judge.invoke(
        {
            "question": case["question"],
            "reference": case["reference"],
            "answer": result["generation"],
        }
    ).correct
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    get_retriever()  # veritabanı boşsa hemen dur

    cases = load_cases()
    if args.retrieval_only:
        cases = [case for case in cases if case["route"] == "vectorstore"]

    rows = []
    for case in cases[: args.limit]:
        try:
            rows.append(evaluate_case(case, args.retrieval_only))
        except Exception as error:  # tek soru hatası ölçümü durdurmasın
            rows.append({"id": case["id"], "error": f"{type(error).__name__}: {error}"})
        print(f"[{len(rows)}] {case['id']} bitti")

    summary = summarize(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Ayrıntılar: {path}")


if __name__ == "__main__":
    main()
