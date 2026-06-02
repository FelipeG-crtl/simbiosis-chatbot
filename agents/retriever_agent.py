# ====================================
# recuperar contexto semántico
# ====================================

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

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
# AGENTE RECUPERADOR
# ====================================

def retriever_agent(query, k=2):

    resultados = vectorstore.similarity_search(
        query,
        k=k
    )

    contexto = "\n".join(
        [doc.page_content for doc in resultados]
    )

    return contexto