from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Ruta del archivo
file_path = "data/knowledge_base/turismo_colombia.txt"

# Cargar documento
loader = TextLoader(file_path, encoding="utf-8")
documents = loader.load()

# Crear splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

# Dividir en chunks
chunks = text_splitter.split_documents(documents)

# Mostrar resultados
print(f"TOTAL CHUNKS: {len(chunks)}")
print()

for i, chunk in enumerate(chunks):
    print(f"CHUNK {i+1}")
    print(chunk.page_content)
    print("-" * 50)