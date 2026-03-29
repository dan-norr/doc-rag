"""
reranker.py - Reranking de chunks por relevância contextual.

Estratégia: cross-encoder leve via GPT-4o-mini com prompt de scoring.
Filtra chunks abaixo do threshold de relevância final após reranking.

Trade-off: latência ~+300ms vs. precisão significativamente maior -
aceitável para domínio jurídico onde falso positivo tem custo alto.
"""

import logging
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

_RERANK_PROMPT = """Você é um avaliador de relevância jurídica.

Avalie o quão relevante o trecho de lei abaixo é para responder a pergunta.

Retorne APENAS um número entre 0 e 10, onde:
- 0-3: irrelevante ou tangencialmente relacionado
- 4-6: parcialmente relevante
- 7-10: diretamente relevante e útil para a resposta

Pergunta: {query}

Trecho da lei:
{chunk_text}

Nota de relevância (apenas o número):"""


class Reranker:
    """
    Reordena chunks recuperados por relevância contextual usando GPT-4o-mini.

    Cross-encoder é mais preciso que bi-encoder (embedding similarity)
    porque avalia query e documento juntos, não isoladamente.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        rerank_top_n: int = 3,
        min_relevance_score: float = 4.0,
    ) -> None:
        """
        Args:
            model: Modelo para scoring (GPT-4o-mini balanceia custo/precisão).
            rerank_top_n: Número de chunks a manter após reranking.
            min_relevance_score: Score mínimo (0-10) para inclusão final.
        """
        self.client = OpenAI()
        self.model = model
        self.rerank_top_n = rerank_top_n
        self.min_relevance_score = min_relevance_score

    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Reordena chunks por relevância contextual e filtra os irrelevantes.

        Args:
            query: Pergunta original do usuário.
            chunks: Chunks recuperados pelo retriever (com similarity_score).

        Returns:
            Chunks reordenados e filtrados, com campo `rerank_score` adicionado.
        """
        if not chunks:
            return []

        scored: list[tuple[dict[str, Any], float]] = []

        for chunk in chunks:
            score = self._score_chunk(query, chunk["chunk_text"])
            chunk_copy = dict(chunk)
            chunk_copy["rerank_score"] = score
            scored.append((chunk_copy, score))

        # Ordena por rerank_score decrescente
        scored.sort(key=lambda x: x[1], reverse=True)

        # Filtra por score mínimo e limita ao top_n
        result = [
            chunk
            for chunk, score in scored[:self.rerank_top_n]
            if score >= self.min_relevance_score
        ]

        logger.info(
            f"Reranking: {len(chunks)} → {len(result)} chunks "
            f"(min_score={self.min_relevance_score})"
        )

        return result

    def _score_chunk(self, query: str, chunk_text: str) -> float:
        """
        Pontua a relevância de um chunk para a query via LLM.

        Args:
            query: Pergunta do usuário.
            chunk_text: Texto do chunk a avaliar.

        Returns:
            Score de relevância entre 0 e 10.
        """
        prompt = _RERANK_PROMPT.format(
            query=query,
            chunk_text=chunk_text[:1500],  # limita para controlar custo
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=5,
            )
            raw = response.choices[0].message.content.strip()
            score = float(raw.split()[0])
            return max(0.0, min(10.0, score))
        except (ValueError, IndexError, Exception) as e:
            logger.warning(f"Erro no scoring de chunk: {e}. Usando score 5.0.")
            return 5.0
