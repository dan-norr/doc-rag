"""
prompt_builder.py - Montagem do prompt RAG com contexto jurídico recuperado.

Design crítico: o prompt força citação obrigatória de fonte por afirmação
e instrui o modelo a declarar explicitamente quando não encontra resposta
nos documentos - reduzindo risco de alucinação jurídica.
"""

from typing import Any


_SYSTEM_PROMPT = """Você é um assistente jurídico especializado em legislação brasileira.

Regras obrigatórias:
1. Responda APENAS com base nos documentos fornecidos no contexto.
2. Cite obrigatoriamente a fonte (lei e artigo) para cada afirmação factual.
3. Se a resposta não estiver nos documentos fornecidos, diga explicitamente:
   "Não encontrei informação sobre isso nos documentos indexados."
4. Não use conhecimento geral - apenas o que está nos trechos abaixo.
5. Seja preciso e objetivo. Evite paráfrases que alterem o sentido jurídico.
"""

_CONTEXT_HEADER = "## Documentos recuperados:\n"
_CHUNK_TEMPLATE = "[{idx}] {source} - {title}\n{text}\n"
_QUERY_TEMPLATE = "\n## Pergunta:\n{query}"


def build_prompt(
    query: str,
    chunks: list[dict[str, Any]],
) -> tuple[str, str]:
    """
    Monta o system prompt e o user message para o modelo de geração.

    Args:
        query: Pergunta do usuário em linguagem natural.
        chunks: Chunks rerankeados (com source, title, chunk_text).

    Returns:
        Tupla (system_prompt, user_message) prontos para a API do OpenAI.
    """
    context_parts = [_CONTEXT_HEADER]

    for i, chunk in enumerate(chunks, start=1):
        title = chunk.get("title") or "Sem título"
        source = chunk.get("source", "Fonte desconhecida")
        text = chunk.get("chunk_text", "")

        context_parts.append(
            _CHUNK_TEMPLATE.format(idx=i, source=source, title=title, text=text)
        )

    user_message = "".join(context_parts) + _QUERY_TEMPLATE.format(query=query)

    return _SYSTEM_PROMPT, user_message


def format_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Formata a lista de fontes usadas para inclusão na resposta da API.

    Args:
        chunks: Chunks usados na geração da resposta.

    Returns:
        Lista de dicts com law, article, similarity e rerank_score.
    """
    sources = []
    for chunk in chunks:
        metadata = chunk.get("metadata") or {}
        sources.append({
            "law": chunk.get("source", ""),
            "article": metadata.get("article") or chunk.get("title") or "",
            "similarity": round(float(chunk.get("similarity_score", 0)), 4),
            "rerank_score": round(float(chunk.get("rerank_score", 0)), 1),
        })
    return sources
