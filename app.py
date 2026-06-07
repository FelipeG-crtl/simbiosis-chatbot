import streamlit as st

from agents.retriever_agent import retriever_agent
from agents.generator_agent import generator_agent

from opik.integrations.langchain import OpikTracer

# ====================================
# CONFIGURACIÓN STREAMLIT
# ====================================

st.title("Chatbot RAG - Simbiosis")

# ====================================
# HISTORIAL DE CHAT
# ====================================

if "historial" not in st.session_state:
    st.session_state.historial = []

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
    # GUARDAR EN HISTORIAL
    # =========================

    st.session_state.historial.append({
        "pregunta": pregunta,
        "respuesta": respuesta,
        "modelo": modelo_seleccionado
    })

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
        
    # ====================================
    # HISTORIAL DE CONVERSACIÓN
    # ====================================

    if st.session_state.historial:

        st.divider()

        st.subheader("Historial de conversación")

        for i, chat in enumerate(reversed(st.session_state.historial), 1):

            with st.expander(f"Conversación {i}"):

                st.markdown(
                    f"**Pregunta:** {chat['pregunta']}"
                )

                st.markdown(
                    f"**Respuesta:** {chat['respuesta']}"
                )

                st.caption(
                    f"Modelo: {chat['modelo']}"
                )