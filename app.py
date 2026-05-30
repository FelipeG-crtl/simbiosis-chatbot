import streamlit as st

from langchain_ollama import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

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
# MODELO LLM
# ====================================

llm = ChatOllama(
    model="llama3.2:3b",
    callbacks=[tracer]
)

# ====================================
# EMBEDDINGS
# ====================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ====================================
# VECTORSTORE
# ====================================

vectorstore = Chroma(
    persist_directory="data/vectorstore",
    embedding_function=embedding_model
)

# ====================================
# INPUT USUARIO
# ====================================

pregunta = st.text_input("Escribe tu pregunta")

# ====================================
# PIPELINE RAG
# ====================================

if pregunta:

    # Recuperar contexto
    resultados = vectorstore.similarity_search(
        pregunta,
        k=2
    )

    contexto = "\n".join(
        [doc.page_content for doc in resultados]
    )

    # Prompt RAG
    prompt = f"""
    Responde la pregunta usando únicamente el contexto proporcionado.

    Contexto:
    {contexto}

    Pregunta:
    {pregunta}
    """

    # Respuesta LLM
    respuesta = llm.invoke(prompt)

    # Mostrar respuesta
    st.subheader("Respuesta")
    st.write(respuesta.content)

    # Mostrar contexto recuperado
    with st.expander("Contexto recuperado"):
        st.write(contexto)