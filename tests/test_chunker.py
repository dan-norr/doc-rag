"""
test_chunker.py - Testes unitários para src/ingestion/chunker.py

Verifica que a estratégia por artigo detecta estrutura jurídica corretamente
e que o fallback por tamanho fixo funciona quando não há artigos.
"""

import pytest
from src.ingestion.chunker import chunk_document, Chunk, _ARTICLE_PATTERN


# ── Fixtures ──────────────────────────────────────────────────────────────────

CF_SAMPLE = """
TÍTULO II
Dos Direitos e Garantias Fundamentais

CAPÍTULO I
DOS DIREITOS E DEVERES INDIVIDUAIS E COLETIVOS

Art. 5º Todos são iguais perante a lei, sem distinção de qualquer natureza,
garantindo-se aos brasileiros e aos estrangeiros residentes no País a
inviolabilidade do direito à vida, à liberdade, à igualdade, à segurança
e à propriedade, nos termos seguintes:

I - homens e mulheres são iguais em direitos e obrigações, nos termos desta
Constituição;

II - ninguém será obrigado a fazer ou deixar de fazer alguma coisa senão
em virtude de lei;

Art. 6º São direitos sociais a educação, a saúde, a alimentação, o trabalho,
a moradia, o transporte, o lazer, a segurança, a previdência social, a
proteção à maternidade e à infância, a assistência aos desamparados, na
forma desta Constituição.

Art. 7º São direitos dos trabalhadores urbanos e rurais, além de outros que
visem à melhoria de sua condição social:

I - relação de emprego protegida contra despedida arbitrária ou sem justa
causa, nos termos de lei complementar, que preverá indenização compensatória,
dentre outros direitos;
"""


PLAIN_TEXT = "Este é um texto simples sem marcadores jurídicos. " * 100


# ── Tests: Article Strategy ───────────────────────────────────────────────────

class TestArticleChunking:
    def test_detects_articles_in_cf_sample(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        assert len(chunks) == 3

    def test_each_chunk_is_chunk_instance(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        for chunk in chunks:
            assert isinstance(chunk, Chunk)

    def test_chunk_preserves_inciso(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        art5 = next(c for c in chunks if "Art. 5" in c.text)
        assert "homens e mulheres" in art5.text

    def test_chunk_has_article_metadata(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        assert all(c.metadata.get("article") is not None for c in chunks)

    def test_chunk_has_section_metadata(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        # Artigos dentro de um capítulo devem ter seção
        art5 = next(c for c in chunks if "5" in (c.metadata.get("article") or ""))
        assert art5.metadata.get("section") is not None

    def test_source_is_set(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        assert all(c.source == "CF 1988" for c in chunks)

    def test_chunk_index_is_sequential(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_hash_is_unique_across_chunks(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        hashes = [c.hash for c in chunks]
        assert len(hashes) == len(set(hashes))

    def test_fallback_when_no_articles(self):
        # Texto sem marcadores de artigo deve cair no fallback fixed
        chunks = chunk_document(PLAIN_TEXT, source="Texto Simples", strategy="article")
        assert len(chunks) > 0
        assert all(c.metadata.get("strategy") == "fixed" for c in chunks)


# ── Tests: Fixed Strategy ─────────────────────────────────────────────────────

class TestFixedChunking:
    def test_produces_multiple_chunks(self):
        chunks = chunk_document(PLAIN_TEXT, source="Test", strategy="fixed", chunk_size=50, overlap=10)
        assert len(chunks) > 1

    def test_respects_chunk_size(self):
        chunks = chunk_document(PLAIN_TEXT, source="Test", strategy="fixed", chunk_size=50, overlap=0)
        for chunk in chunks[:-1]:  # último pode ser menor
            assert chunk.token_count <= 50 + 5  # margem de tokenização

    def test_min_chunk_size_filter(self):
        chunks = chunk_document(CF_SAMPLE, source="Test", strategy="fixed", chunk_size=500, min_chunk_size=200)
        assert all(c.token_count >= 200 for c in chunks)

    def test_invalid_strategy_raises(self):
        with pytest.raises(ValueError, match="Estratégia desconhecida"):
            chunk_document(CF_SAMPLE, source="Test", strategy="unknown")


# ── Tests: Chunk Dataclass ────────────────────────────────────────────────────

class TestChunkDataclass:
    def test_hash_is_deterministic(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        hashes_first = [c.hash for c in chunks]
        chunks2 = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        hashes_second = [c.hash for c in chunks2]
        assert hashes_first == hashes_second

    def test_token_count_is_positive(self):
        chunks = chunk_document(CF_SAMPLE, source="CF 1988", strategy="article")
        assert all(c.token_count > 0 for c in chunks)


# ── Tests: Article Pattern Regex ──────────────────────────────────────────────

class TestArticlePattern:
    def test_matches_standard_art(self):
        assert _ARTICLE_PATTERN.search("\nArt. 5º Todos são iguais")

    def test_matches_artigo_full(self):
        assert _ARTICLE_PATTERN.search("Artigo 10 - Disposições gerais")

    def test_does_not_match_mid_sentence(self):
        # "art." no meio da frase não deve ser detectado como início de artigo
        result = _ARTICLE_PATTERN.search("conforme art. 37 da CF")
        assert result is None
