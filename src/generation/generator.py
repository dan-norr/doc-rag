"""
generator.py - Geração de resposta fundamentada via GPT-4o.

Temperature 0.0: domínio jurídico exige determinismo - variação de resposta
para a mesma pergunta é um sinal de risco, não de criatividade.
Logging estruturado de cada chamada: query, chunks, latência, custo estimado.
"""

import logging
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from .prompt_builder import build_prompt, format_sources

logger = logging.getLogger(__name__)

# Preços por 1M tokens (GPT-4o, março 2026 - atualize se mudar)
_INPUT_PRICE_PER_1M = 2.50
_OUTPUT_PRICE_PER_1M = 10.00


@dataclass
class GenerationResult:
    """Resultado estruturado de uma consulta ao sistema RAG."""

    answer: str
    sources: list[dict[str, Any]]
    chunks_used: int
    latency_ms: int
    tokens_used: dict[str, int]
    estimated_cost_usd: float


class ResponseGenerator:
    """
    Orquestra a geração de resposta fundamentada em documentos jurídicos.

    Combina prompt_builder (monta contexto) com chamada GPT-4o e logging.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_tokens: int = 1500,
    ) -> None:
        """
        Args:
            model: Modelo de geração OpenAI.
            temperature: 0.0 para respostas determinísticas (domínio jurídico).
            max_tokens: Limite máximo de tokens na resposta.
        """
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> GenerationResult:
        """
        Gera resposta fundamentada nos chunks recuperados.

        Args:
            query: Pergunta do usuário.
            chunks: Chunks rerankeados com chunk_text, source, title, metadata.

        Returns:
            GenerationResult com resposta, fontes, métricas de latência e custo.
        """
        if not chunks:
            return GenerationResult(
                answer="Não encontrei documentos relevantes nos índices para responder esta pergunta.",
                sources=[],
                chunks_used=0,
                latency_ms=0,
                tokens_used={"prompt": 0, "completion": 0},
                estimated_cost_usd=0.0,
            )

        system_prompt, user_message = build_prompt(query, chunks)

        t0 = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        answer = response.choices[0].message.content or ""
        usage = response.usage
        tokens = {
            "prompt": usage.prompt_tokens if usage else 0,
            "completion": usage.completion_tokens if usage else 0,
        }
        cost = self._estimate_cost(tokens["prompt"], tokens["completion"])

        logger.info(
            "Geração concluída",
            extra={
                "query": query[:100],
                "chunks_used": len(chunks),
                "latency_ms": latency_ms,
                "tokens_prompt": tokens["prompt"],
                "tokens_completion": tokens["completion"],
                "estimated_cost_usd": cost,
            },
        )

        return GenerationResult(
            answer=answer,
            sources=format_sources(chunks),
            chunks_used=len(chunks),
            latency_ms=latency_ms,
            tokens_used=tokens,
            estimated_cost_usd=cost,
        )

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estima custo em USD baseado no uso de tokens."""
        input_cost = prompt_tokens * _INPUT_PRICE_PER_1M / 1_000_000
        output_cost = completion_tokens * _OUTPUT_PRICE_PER_1M / 1_000_000
        return round(input_cost + output_cost, 6)
