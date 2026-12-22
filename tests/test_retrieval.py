from finguard.retrieval.embeddings import (
    cosine_similarity,
    embed_query,
    embed_texts,
)
import pytest

from finguard.ingestion.chunker import Chunk
from finguard.ingestion.indexer import get_collection, index_chunks
from finguard.retrieval.retriever import (
    format_citation,
    format_context,
    get_retriever,
)


def test_embedding_dimension():
    vec = embed_query("What is the savings account interest rate?")
    assert len(vec) == 384  # all-MiniLM-L6-v2 output size


def test_embed_many_texts():
    vecs = embed_texts(["credit card fees", "home loan eligibility"])
    assert len(vecs) == 2
    assert len(vecs[0]) == len(vecs[1])


def test_empty_list_returns_empty():
    assert embed_texts([]) == []


def test_similar_questions_score_higher_than_unrelated():
    q = embed_query("What is the savings account interest rate?")
    related = embed_query("Current interest rate for savings accounts")
    unrelated = embed_query("How do I bake a chocolate cake?")
    assert cosine_similarity(q, related) > cosine_similarity(q, unrelated)




def _chunk(cid, text, source="policy.txt", page=None):
    return Chunk(
        chunk_id=cid, text=text, source=source, page=page,
        doc_hash="h1", chunk_index=0,
    )


@pytest.fixture
def loaded_collection(tmp_path):
    col = get_collection(chroma_path=str(tmp_path / "chroma"), name="test_ret")
    index_chunks(
        [
            _chunk("s", "Savings account interest rate is 3.5% per annum.",
                   source="savings.pdf", page=2),
            _chunk("c", "Credit card annual fee is 500 per year.",
                   source="cards.pdf", page=1),
            _chunk("l", "Home loan interest rate starts at 8.5% per annum.",
                   source="loans.pdf"),
        ],
        collection=col,
    )
    return col


def test_best_match_ranks_first(loaded_collection):
    retriever = get_retriever(loaded_collection)
    docs = retriever.invoke("What is the savings account interest rate?")
    assert docs
    assert docs[0].metadata["source"] == "savings.pdf"


def test_results_include_similarity_and_metadata(loaded_collection):
    docs = get_retriever(loaded_collection).invoke("credit card fee")
    assert docs[0].metadata["source"] == "cards.pdf"
    assert 0 <= docs[0].metadata["similarity"] <= 1

def test_unrelated_question_returns_nothing(loaded_collection):
    retriever = get_retriever(loaded_collection)
    retriever.min_similarity = 0.99
    assert retriever.invoke("How do I bake a chocolate cake?") == []

def test_empty_collection_returns_nothing(tmp_path):
    col = get_collection(chroma_path=str(tmp_path / "empty"), name="empty_col")
    assert get_retriever(col).invoke("savings rate") == []


def test_citation_format(loaded_collection):
    docs = get_retriever(loaded_collection).invoke("savings account interest rate")
    assert format_citation(docs[0]) == "savings.pdf, page 2"


def test_context_is_numbered_with_sources(loaded_collection):
    docs = get_retriever(loaded_collection).invoke("savings account interest rate")
    context = format_context(docs)
    assert context.startswith("[1] (savings.pdf, page 2)")
    assert "3.5%" in context


from finguard.retrieval.retriever import keyword_overlap


def test_keyword_overlap_matches_rare_terms():
    text = "Non-maintenance charge: 150 per month."
    assert keyword_overlap("What is the non-maintenance charge?", text) == 1.0


def test_keyword_overlap_ignores_stopwords():
    assert keyword_overlap("what is the", "anything") == 0.0