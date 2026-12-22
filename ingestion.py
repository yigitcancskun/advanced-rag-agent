"""Kaynak sayfaları indirip Chroma'ya yazar: `python ingestion.py`."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

ROOT = Path(__file__).parent
SOURCES_FILE = ROOT / "sources.txt"
PERSIST_DIRECTORY = str(ROOT / "chroma_db")
COLLECTION_NAME = "ai-agents"


def read_sources(path: Path = SOURCES_FILE) -> list[str]:
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def load_documents(urls: list[str]) -> list[Document]:
    return [doc for url in urls for doc in WebBaseLoader(url).load()]


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_documents(documents)


def build_vectorstore(
    documents: list[Document],
    embedding: Embeddings,
    persist_directory: str = PERSIST_DIRECTORY,
) -> Chroma:
    """Koleksiyonu baştan kurar; tekrar çalıştırmak parçaları çoğaltmaz."""
    Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=persist_directory,
    ).delete_collection()
    return Chroma.from_documents(
        documents=split_documents(documents),
        collection_name=COLLECTION_NAME,
        embedding=embedding,
        persist_directory=persist_directory,
    )


@lru_cache(maxsize=1)
def get_retriever():
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(),
        persist_directory=PERSIST_DIRECTORY,
    )
    if not store.get(limit=1)["ids"]:
        raise RuntimeError("Vektör veritabanı boş. Önce `python ingestion.py` çalıştır.")
    return store.as_retriever()


if __name__ == "__main__":
    documents = load_documents(read_sources())
    store = build_vectorstore(documents, OpenAIEmbeddings())
    print(f"{len(documents)} sayfa, {len(store.get()['ids'])} parça indekslendi.")
