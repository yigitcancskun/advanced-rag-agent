from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from ingestion import build_vectorstore, read_sources


def test_rebuilding_does_not_duplicate_chunks(tmp_path):
    documents = [Document(page_content="ajanlar araç kullanır", metadata={"source": "a"})]
    embedding = DeterministicFakeEmbedding(size=16)

    first = build_vectorstore(documents, embedding, str(tmp_path))
    first_count = len(first.get()["ids"])
    second = build_vectorstore(documents, embedding, str(tmp_path))

    assert first_count == 1
    assert len(second.get()["ids"]) == first_count


def test_sources_file_skips_comments(tmp_path):
    path = tmp_path / "sources.txt"
    path.write_text("# yorum\n\nhttps://example.com/a\n", encoding="utf-8")
    assert read_sources(path) == ["https://example.com/a"]
