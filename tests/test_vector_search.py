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

    query = "Is accommodation provided?"
    query_embedding = embedding_generator.generate_query_embedding(query)
    results = faiss_store.search(query_embedding,top_k=5)
    print(f"Query : {query}")
   
    print("-" * 60)
    print(f"Top 5 Results :")
    print("-" * 60)
    for i,result in enumerate(results,start=1):
        print(f"Result {i} :")
        print(f"Page Number : {result.page_number}")
        print(f"Source : {result.source}")
        print(f"Text : {result.text[:500]}")
        print("-" * 60)

if __name__ == "__main__":
    main()