
from models.retrieval_result import RetrievalResult
from retrieval.faiss_retriever import FaissRetriever
from retrieval.bm25_retriever import BM25Retriever


class HybridRetriever:
    """
    Combines semantic and keyword retrieval using
    Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        faiss_retriever: FaissRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
    ):
        self.faiss = faiss_retriever
        self.bm25 = bm25_retriever
        self.rrf_k = rrf_k

    def search(
        self,
        query_embedding,
        query: str,
        top_k: int = 10,
    ) -> list[RetrievalResult]:

        faiss_results = self.faiss.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        bm25_results = self.bm25.search(
            query=query,
            top_k=top_k,
        )

        fusion_scores: dict[str, float] = {}
        chunks = {}

        faiss_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}

        # Collect FAISS scores and contribute to RRF.
        for rank, result in enumerate(faiss_results, start=1):
            chunk_id = result.chunk.chunk_id

            chunks[chunk_id] = result.chunk
            faiss_scores[chunk_id] = result.faiss_score

            fusion_scores[chunk_id] = (
                fusion_scores.get(chunk_id, 0.0)
                + 1.0 / (self.rrf_k + rank)
            )

        # Collect BM25 scores and contribute to RRF.
        for rank, result in enumerate(bm25_results, start=1):
            chunk_id = result.chunk.chunk_id

            chunks[chunk_id] = result.chunk
            bm25_scores[chunk_id] = result.bm25_score

            fusion_scores[chunk_id] = (
                fusion_scores.get(chunk_id, 0.0)
                + 1.0 / (self.rrf_k + rank)
            )

        # Rank chunks by their combined RRF score.
        ranked_chunks = sorted(
            fusion_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        results = []

        for chunk_id, rrf_score in ranked_chunks[:top_k]:
            results.append(
                RetrievalResult(
                    chunk=chunks[chunk_id],

                    # Compatibility field: score represents
                    # the final hybrid score in this result.
                    

                    faiss_score=faiss_scores.get(chunk_id),
                    bm25_score=bm25_scores.get(chunk_id),
                    rrf_score=rrf_score,
                )
            )

        return results
