from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM

# =========================
# CARGAR EMBEDDINGS
# =========================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# CARGAR VECTORSTORE
# =========================

vectorstore = Chroma(
    persist_directory="data/vectorstore",
    embedding_function=embedding_model
)

# =========================
# MODELO OLLAMA
# =========================

llm = OllamaLLM(
    model="llama3.2:3b"
)

# =========================
# PREGUNTA USUARIO
# =========================

query = "¿Qué actividades puedo hacer en Villa de Leyva?"

# =========================
# RECUPERAR CONTEXTO
# =========================

results = vectorstore.similarity_search(query, k=2)

context = "\n".join([doc.page_content for doc in results])

# =========================
# PROMPT RAG
# =========================

prompt = f"""
Responde la pregunta usando únicamente el contexto proporcionado.

Contexto:
{context}

Pregunta:
{query}
"""

# =========================
# RESPUESTA DEL MODELO
# =========================

response = llm.invoke(prompt)

# =========================
# MOSTRAR RESULTADOS
# =========================

print("PREGUNTA:")
print(query)

print("\nCONTEXTO RECUPERADO:")
print(context)

print("\nRESPUESTA FINAL:")
print(response)