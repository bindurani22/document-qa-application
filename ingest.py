from config import DIR_PATH, CHUNK_SIZE, CHUNK_OVERLAP, CHROMA_PATH, EMBEDDING_MODEL, COLLECTION_NAME, DEBUG
from src.document_qa.document_loader import  DocumentLoader
from src.document_qa.text_chunker import TextChunker
from src.document_qa.vector_store import VectorStoreManager


def run_ingestion(file_path=None):

    file_path =file_path or DIR_PATH

    loader = DocumentLoader(file_path)
    documents = loader.load_documents()
    if DEBUG: print(f"[DEBUG] - Ingest.py - length of documents ::  {len(documents)}")

    chunker = TextChunker(chunk_size= CHUNK_SIZE, chunk_overlap= CHUNK_OVERLAP)
    chunks = chunker.chunk_documents(documents)
    if DEBUG: print(f"[DEBUG] - Ingest.py - length of chunks :: {len(chunks)}")

    vector_store = VectorStoreManager(
                    persist_directory = CHROMA_PATH,
                    embedding_model = EMBEDDING_MODEL)
    chroma = vector_store.create_vector_store(COLLECTION_NAME, chunks)
    print(f"[INFO] Ingested {len(chunks)} chunks into ChromaDB")
    return len(chunks)

def main():
    run_ingestion()

if __name__ == "__main__":
    main()

