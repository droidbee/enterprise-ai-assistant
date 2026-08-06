from chunkers.text_chunker import TextChunker
from loaders.document_loader import DocumentLoader
from retrieval.bm25_retriever import BM25Retriever


def main():
    """
    Tests the BM25Retriever class.
    """

    loader = DocumentLoader()
    pages = loader.load_directory("data/documents")
    chunker = TextChunker()
    chunks = chunker.chunk_pages(pages)
    retriever = BM25Retriever()
    retriever.build_index(chunks)

    print(f"\n BM25 index built successfully with {len(chunks)} chunks.")
    while True:
        query = input("\nEnter a query (or 'exit' to quit): ")
        if query.lower() == "exit":
            break
        results = retriever.search(query, top_k=5)
        if results:
            print(f"\n Search results for query '{query}':")
        else:
            print(f"\n No results found for query '{query}'.")
            continue
        for i, result in enumerate(results, start=1):
            print(f"\nResult {i}:")
            print(f"--------------------------------")
            print(f"Source: {result.chunk.source}")
            print(f"Page: {result.chunk.page_number}")
            print(f"Text: {result.chunk.text[:100]}...")
            print(f"Score: {result.score:.3f}")
            print("-" * 60)


if __name__ == "__main__":
    main()
