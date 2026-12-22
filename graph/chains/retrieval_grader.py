from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatOpenAI(model="gpt-5.1", temperature=0)


class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: bool = Field(description="Is the document relevant to the question?")


structured_llm_grader = llm.with_structured_output(GradeDocuments)

system_prompt = """
You are a grader assessing whether a retrieved document is relevant to a user question.
If the document contains keywords or meaning related to the question, it is relevant.
The document and the question may be in different languages.
Answer True if relevant, False otherwise.
"""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "Retrieved document:\n{document}\n\nUser question: {question}"),
    ]
)

retrieval_grader = grade_prompt | structured_llm_grader
