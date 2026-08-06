from loaders.document_loader import DocumentLoader
from retrieval.bm25_retriever import BM25Retriever
from retrieval.faiss_retriever import FaissRetriever
from retrieval.hybrid_retriever import HybridRetriever
from embeddings.embedding_generator import EmbeddingGenerator
from chunkers.text_chunker import TextChunker
from vectorstore.faiss_store import FaissStore


def main():

    # Load documents
    loader = DocumentLoader()
    pages = loader.load_directory("data/documents")

    # Chunk documents
    chunker = TextChunker()
    chunks = chunker.chunk_pages(pages)

    print(f"Pages  : {len(pages)}")
    print(f"Chunks : {len(chunks)}")

    # Generate embeddings
    embedding_generator = EmbeddingGenerator()
    embedded_chunks = embedding_generator.generate_embeddings(chunks)

    # Build FAISS
    faiss_store = FaissStore()
    faiss_store.create_index(embedded_chunks)

    # Build BM25
    bm25 = BM25Retriever()
    bm25.build_index(chunks)

    # Create retrievers
    faiss = FaissRetriever(faiss_store)
    hybrid = HybridRetriever(faiss, bm25)

    print("\nHybrid Retriever Ready")

    while True:

        print("\n" + "=" * 80)

        query = input("Enter query ('exit' to quit): ").strip()

        if query.lower() == "exit":
            break

        query_embedding = embedding_generator.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        results = hybrid.search(
            query_embedding=query_embedding,
            query=query,
            top_k=5,
        )

        if not results:
            print("\nNo results found.")
            continue

        print("\nHybrid Results")
        print("=" * 80)

        for i, result in enumerate(results, start=1):

            chunk = result.chunk

            print(f"\nResult {i}")
            print("-" * 60)
            print(f"Source : {chunk.source}")
            print(f"Page   : {chunk.page_number}")
            print(f"RRF Score : {result.score:.6f}")
            print()

            preview = chunk.text[:250].replace("\n", " ")
            print(preview)

            print("-" * 60)


if __name__ == "__main__":
    main()
