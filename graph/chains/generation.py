from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(model="gpt-5.1", temperature=0.1)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an assistant for question-answering tasks. Answer using only the "
        "retrieved context below. If the context does not contain the answer, say that "
        "you don't know. Use three sentences maximum and answer in the language of the "
        "question.",
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

generation_chain = prompt | llm | StrOutputParser()


def format_documents(documents: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in documents)
