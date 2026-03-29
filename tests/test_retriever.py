"""
test_retriever.py - Testes unitários para src/retrieval/retriever.py

Usa mocks para isolar o retriever do banco e da OpenAI API,
testando apenas a lógica de orquestração e filtragem.
"""

from unittest.mock import MagicMock, patch
import pytest

from src.retrieval.retriever import Retriever


# ── Fixtures ──────────────────────────────────────────────────────────────────

MOCK_CHUNKS = [
    {
        "id": "uuid-1",
        "source": "Constituição Federal 1988",
        "title": "Art. 5º",
        "chunk_text": "Todos são iguais perante a lei...",
        "chunk_index": 0,
        "metadata": {"article": "5", "section": "CAPÍTULO I"},
        "similarity_score": 0.92,
    },
    {
        "id": "uuid-2",
        "source": "CLT",
        "title": "Art. 2º",
        "chunk_text": "Considera-se empregador a empresa...",
        "chunk_index": 0,
        "metadata": {"article": "2"},
        "similarity_score": 0.81,
    },
    {
        "id": "uuid-3",
        "source": "LGPD",
        "title": "Art. 1º",
        "chunk_text": "Esta Lei dispõe sobre o tratamento de dados pessoais...",
        "chunk_index": 0,
        "metadata": {"article": "1"},
        "similarity_score": 0.60,  # abaixo do threshold padrão 0.75
    },
]


@pytest.fixture
def mock_store():
    store = MagicMock()
    store.similarity_search.return_value = MOCK_CHUNKS[:2]
    return store


@pytest.fixture
def mock_generator():
    gen = MagicMock()
    gen.embed_query.return_value = [0.1] * 1536
    return gen


@pytest.fixture
def retriever(mock_store, mock_generator):
    return Retriever(
        store=mock_store,
        generator=mock_generator,
        top_k=5,
        similarity_threshold=0.75,
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestRetriever:
    def test_returns_list(self, retriever):
        results = retriever.retrieve("Quais são os direitos fundamentais?")
        assert isinstance(results, list)

    def test_calls_embed_query(self, retriever, mock_generator):
        retriever.retrieve("Pergunta teste")
        mock_generator.embed_query.assert_called_once_with("Pergunta teste")

    def test_calls_similarity_search_with_correct_params(self, retriever, mock_store, mock_generator):
        mock_generator.embed_query.return_value = [0.5] * 1536
        retriever.retrieve("Pergunta teste")
        mock_store.similarity_search.assert_called_once_with(
            query_embedding=[0.5] * 1536,
            top_k=5,
            similarity_threshold=0.75,
        )

    def test_returns_results_from_store(self, retriever):
        results = retriever.retrieve("Pergunta")
        assert len(results) == 2
        assert results[0]["source"] == "Constituição Federal 1988"

    def test_empty_results_handled(self, retriever, mock_store):
        mock_store.similarity_search.return_value = []
        results = retriever.retrieve("Pergunta sem resultado")
        assert results == []

    def test_top_k_override(self, mock_store, mock_generator):
        retriever = Retriever(mock_store, mock_generator, top_k=3, similarity_threshold=0.5)
        retriever.retrieve("Pergunta")
        mock_store.similarity_search.assert_called_once_with(
            query_embedding=mock_generator.embed_query.return_value,
            top_k=3,
            similarity_threshold=0.5,
        )

    def test_similarity_threshold_respected(self, mock_store, mock_generator):
        # Verifica que chunks abaixo do threshold não chegam (store filtra)
        mock_store.similarity_search.return_value = [MOCK_CHUNKS[0]]  # só o 0.92
        retriever = Retriever(mock_store, mock_generator, top_k=5, similarity_threshold=0.9)
        results = retriever.retrieve("Pergunta")
        assert all(r["similarity_score"] >= 0.9 for r in results)
