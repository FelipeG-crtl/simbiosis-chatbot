from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Cargar modelo de embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Cargar vectorstore existente
vectorstore = Chroma(
    persist_directory="data/vectorstore",
    embedding_function=embedding_model
)

# Consulta del usuario
query = "¿Qué recorridos gastronómicos y caminatas hay en Villa de Leyva?"

# Buscar contexto relevante
results = vectorstore.similarity_search(query, k=2)

# Mostrar resultados
print("RESULTADOS ENCONTRADOS:")
print()

for i, result in enumerate(results):
    print(f"RESULTADO {i+1}")
    print(result.page_content)
    print("-" * 50)