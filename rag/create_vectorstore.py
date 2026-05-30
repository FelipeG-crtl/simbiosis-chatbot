from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Ruta del archivo
file_path = "data/knowledge_base/turismo_colombia.txt"

# Cargar documento
loader = TextLoader(file_path, encoding="utf-8")
documents = loader.load()

# Crear chunks
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ".", " ", ""],
    chunk_size=250,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

# Crear embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Crear base vectorial
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="data/vectorstore"
)

print("VECTORSTORE CREADO CORRECTAMENTE")
print(f"Total chunks almacenados: {len(chunks)}")