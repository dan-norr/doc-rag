"""
test_generator.py - Testes unitários para src/generation/prompt_builder.py e generator.py

Foco em: montagem correta do prompt, formatação de fontes e lógica de custo estimado.
O ResponseGenerator é testado com mock da OpenAI API.
"""

from unittest.mock import MagicMock, patch
import pytest

from src.generation.prompt_builder import build_prompt, format_sources
from src.generation.generator import ResponseGenerator, GenerationResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

CHUNKS = [
    {
        "source": "Constituição Federal 1988",
        "title": "Art. 37 - Administração Pública",
        "chunk_text": "A administração pública direta e indireta de qualquer dos Poderes...",
        "metadata": {"article": "37", "section": "CAPÍTULO VII"},
        "similarity_score": 0.91,
        "rerank_score": 8.5,
    },
    {
        "source": "Lei 8.112/1990",
        "title": "Art. 2º",
        "chunk_text": "Para os efeitos desta Lei, servidor é a pessoa legalmente investida...",
        "metadata": {"article": "2"},
        "similarity_score": 0.83,
        "rerank_score": 7.0,
    },
]


# ── Tests: prompt_builder ─────────────────────────────────────────────────────

class TestBuildPrompt:
    def test_returns_tuple_of_two_strings(self):
        system, user = build_prompt("Pergunta?", CHUNKS)
        assert isinstance(system, str)
        assert isinstance(user, str)

    def test_system_prompt_contains_cite_instruction(self):
        system, _ = build_prompt("Pergunta?", CHUNKS)
        assert "Cite obrigatoriamente" in system

    def test_system_prompt_contains_no_hallucination_rule(self):
        system, _ = build_prompt("Pergunta?", CHUNKS)
        assert "não estiver nos documentos" in system

    def test_user_message_contains_query(self):
        _, user = build_prompt("Direitos do servidor público?", CHUNKS)
        assert "Direitos do servidor público?" in user

    def test_user_message_contains_chunk_sources(self):
        _, user = build_prompt("Pergunta?", CHUNKS)
        assert "Constituição Federal 1988" in user
        assert "Lei 8.112/1990" in user

    def test_user_message_contains_chunk_texts(self):
        _, user = build_prompt("Pergunta?", CHUNKS)
        assert "administração pública direta" in user

    def test_empty_chunks_produces_minimal_prompt(self):
        _, user = build_prompt("Pergunta?", [])
        assert "Pergunta?" in user

    def test_chunk_indexed_in_prompt(self):
        _, user = build_prompt("P?", CHUNKS)
        assert "[1]" in user
        assert "[2]" in user


class TestFormatSources:
    def test_returns_list_of_dicts(self):
        sources = format_sources(CHUNKS)
        assert isinstance(sources, list)
        assert all(isinstance(s, dict) for s in sources)

    def test_includes_law_and_article(self):
        sources = format_sources(CHUNKS)
        assert sources[0]["law"] == "Constituição Federal 1988"
        assert sources[0]["article"] == "37"

    def test_includes_similarity_score(self):
        sources = format_sources(CHUNKS)
        assert sources[0]["similarity"] == 0.91

    def test_includes_rerank_score(self):
        sources = format_sources(CHUNKS)
        assert sources[0]["rerank_score"] == 8.5

    def test_empty_chunks_returns_empty_list(self):
        assert format_sources([]) == []


# ── Tests: ResponseGenerator ──────────────────────────────────────────────────

class TestResponseGenerator:
    @patch("src.generation.generator.OpenAI")
    def test_returns_generation_result(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Resposta gerada pelo modelo."
        mock_response.usage.prompt_tokens = 500
        mock_response.usage.completion_tokens = 200
        mock_client.chat.completions.create.return_value = mock_response

        gen = ResponseGenerator()
        result = gen.generate("Pergunta?", CHUNKS)

        assert isinstance(result, GenerationResult)
        assert result.answer == "Resposta gerada pelo modelo."
        assert result.chunks_used == 2

    @patch("src.generation.generator.OpenAI")
    def test_empty_chunks_returns_no_docs_message(self, mock_openai_cls):
        gen = ResponseGenerator()
        result = gen.generate("Pergunta?", [])
        assert "Não encontrei" in result.answer
        assert result.chunks_used == 0
        assert result.latency_ms == 0
        mock_openai_cls.return_value.chat.completions.create.assert_not_called()

    def test_estimate_cost_calculation(self):
        gen = ResponseGenerator.__new__(ResponseGenerator)
        cost = gen._estimate_cost(1_000_000, 1_000_000)
        # 1M prompt = $2.50, 1M completion = $10.00
        assert abs(cost - 12.50) < 0.001

    def test_estimate_cost_zero_tokens(self):
        gen = ResponseGenerator.__new__(ResponseGenerator)
        assert gen._estimate_cost(0, 0) == 0.0

    @patch("src.generation.generator.OpenAI")
    def test_temperature_zero_passed_to_api(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "ok"
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 5
        mock_client.chat.completions.create.return_value = mock_response

        gen = ResponseGenerator(temperature=0.0)
        gen.generate("P?", CHUNKS)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["temperature"] == 0.0
