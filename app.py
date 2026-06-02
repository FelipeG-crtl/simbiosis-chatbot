import streamlit as st

from agents.retriever_agent import retriever_agent
from agents.generator_agent import generator_agent

from opik.integrations.langchain import OpikTracer

# ====================================
# CONFIGURACIÓN STREAMLIT
# ====================================

st.title("Chatbot RAG - Simbiosis")

# ====================================
# OPIK
# ====================================

tracer = OpikTracer()

# ====================================
# SELECCIÓN DE MODELO
# ====================================

modelo_seleccionado = st.selectbox(
    "Selecciona el modelo",
    [
        "llama3.2:3b",
        "mistral"
    ]
)


# ====================================
# INPUT USUARIO
# ====================================

pregunta = st.text_input("Escribe tu pregunta")

# ====================================
# PIPELINE MULTI-AGENTE
# ====================================

if pregunta:

    # =========================
    # AGENTE RECUPERADOR
    # =========================

    contexto = retriever_agent(
        pregunta,
        k=2
    )

    # =========================
    # AGENTE GENERADOR
    # =========================

    respuesta = generator_agent(
        pregunta=pregunta,
        contexto=contexto,
        modelo=modelo_seleccionado,
        tracer=tracer
    )

    # =========================
    # MOSTRAR RESPUESTA
    # =========================

    st.subheader("Respuesta")
    st.write(respuesta)

    # =========================
    # MOSTRAR MODELO
    # =========================

    st.caption(f"Modelo utilizado: {modelo_seleccionado}")

    # =========================
    # CONTEXTO RECUPERADO
    # =========================

    with st.expander("Contexto recuperado"):
        st.write(contexto)