"""
app.py - Dashboard Streamlit para consulta ao sistema LexRAG.

Interface de consulta jurídica com:
- Campo de pergunta em linguagem natural
- Resposta formatada com citações em destaque
- Expansor "Ver chunks recuperados" com scores de similaridade
- Histórico de consultas da sessão
- Sidebar: configuração de top_k e similarity_threshold
"""

import sys
import time
from pathlib import Path

import streamlit as st

# Garante que src/ está no path quando executado de qualquer diretório
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import LexRAGPipeline  # noqa: E402

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LexRAG - Consulta Jurídica",
    page_icon="⚖️",
    layout="wide",
)

# ── Session State ─────────────────────────────────────────────────────────────

if "history" not in st.session_state:
    st.session_state.history = []

if "pipeline" not in st.session_state:
    with st.spinner("Iniciando sistema RAG..."):
        try:
            st.session_state.pipeline = LexRAGPipeline()
        except Exception as e:
            st.error(f"Erro ao iniciar pipeline: {e}")
            st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Configurações")

    top_k = st.slider(
        "Chunks a recuperar (top_k)",
        min_value=1,
        max_value=15,
        value=5,
        help="Número de trechos da lei recuperados antes do reranking",
    )

    similarity_threshold = st.slider(
        "Threshold de similaridade",
        min_value=0.0,
        max_value=1.0,
        value=0.75,
        step=0.05,
        help="Score mínimo de cosine similarity para um chunk ser considerado",
    )

    st.divider()
    st.caption("LexRAG v1.0 - RAG jurídico sem frameworks de orquestração")

    if st.button("Limpar histórico"):
        st.session_state.history = []
        st.rerun()

# ── Header ────────────────────────────────────────────────────────────────────

st.title("⚖️ LexRAG - Consulta Jurídica")
st.caption(
    "Assistente de consulta sobre legislação brasileira. "
    "As respostas são fundamentadas nos documentos indexados com citação obrigatória de fonte."
)

# ── Query Input ───────────────────────────────────────────────────────────────

with st.form("query_form"):
    question = st.text_area(
        "Sua pergunta jurídica",
        placeholder="Ex: Quais são os princípios da administração pública previstos na Constituição?",
        height=100,
    )
    submitted = st.form_submit_button("Consultar", type="primary", use_container_width=True)

# ── Query Execution ───────────────────────────────────────────────────────────

if submitted and question.strip():
    pipeline: LexRAGPipeline = st.session_state.pipeline
    pipeline.retriever.top_k = top_k
    pipeline.retriever.similarity_threshold = similarity_threshold

    with st.spinner("Consultando legislação..."):
        try:
            t0 = time.perf_counter()
            result = pipeline.query(question.strip())
            elapsed = time.perf_counter() - t0
        except Exception as e:
            st.error(f"Erro na consulta: {e}")
            st.stop()

    # Adiciona ao histórico
    st.session_state.history.insert(0, {
        "question": question.strip(),
        "result": result,
    })

    # Resposta principal
    st.subheader("Resposta")
    st.markdown(result.answer)

    # Fontes citadas
    if result.sources:
        st.subheader("Fontes citadas")
        for src in result.sources:
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.markdown(f"**{src['law']}** - {src['article']}")
            with col2:
                st.metric("Similaridade", f"{src['similarity']:.2%}")
            with col3:
                if src.get("rerank_score"):
                    st.metric("Relevância", f"{src['rerank_score']}/10")

    # Métricas
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Chunks usados", result.chunks_used)
    col2.metric("Latência", f"{result.latency_ms}ms")
    col3.metric("Tokens", result.tokens_used.get("prompt", 0) + result.tokens_used.get("completion", 0))
    col4.metric("Custo est.", f"${result.estimated_cost_usd:.4f}")

elif submitted:
    st.warning("Digite uma pergunta antes de consultar.")

# ── Histórico ─────────────────────────────────────────────────────────────────

if st.session_state.history:
    st.divider()
    st.subheader("Histórico da sessão")

    for i, item in enumerate(st.session_state.history[1:], start=1):
        with st.expander(f"[{i}] {item['question'][:80]}..."):
            st.markdown(item["result"].answer)
            if item["result"].sources:
                st.caption("Fontes: " + " | ".join(
                    f"{s['law']} {s['article']}" for s in item["result"].sources
                ))
