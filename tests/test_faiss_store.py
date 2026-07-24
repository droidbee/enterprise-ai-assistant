from loaders.pdf_loader import PDFLoader
from chunkers.text_chunker import TextChunker
from embeddings.embedding_generator import EmbeddingGenerator
from vectorstore.faiss_store import FaissStore
import numpy as np

def main():
    loader = PDFLoader()
    chunker = TextChunker()
    embedding_generator = EmbeddingGenerator()
    faiss_store = FaissStore()

    pages = loader.load("data/documents/EmployeeHandBook.pdf")
    chunks = chunker.chunk_pages(pages)
    embedded_chunks = embedding_generator.generate_embeddings(chunks)
    faiss_store.create_index(embedded_chunks)

    print(f"Embedded Chunks : {len(embedded_chunks)}")
    print(f"Faiss Index Length : {faiss_store.index.ntotal}")

if __name__ == "__main__":
    main()