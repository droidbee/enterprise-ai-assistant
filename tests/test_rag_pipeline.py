from chains.rag_pipeline import RAGPipeline


def main():
    rag_pipeline = RAGPipeline(
        document_path="data/documents", index_directory="data/indexes"
    )

    while True:
        query = input("Enter a query: ")
        if query.lower() == "exit":
            break
        results = rag_pipeline.retrieve(query, top_k=5)
        for i, result in enumerate(results, start=1):
            print(f"Result {i} :")
            print(f"Source : {result.chunk.source}")
            print(f"Text : {result.chunk.text[:500]}")
            print(f"FAISS Score : {result.faiss_score:.3f}")
            print(f"BM25 Score : {result.bm25_score:.3f}")
            print(f"RRF Score : {result.rrf_score:.3f}")
            print("-" * 60)


if __name__ == "__main__":
    main()
