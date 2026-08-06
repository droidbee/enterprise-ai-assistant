from models.retrieval_result import RetrievalResult
from retrieval.faiss_retriever import FaissRetriever
from retrieval.bm25_retriever import BM25Retriever


class HybridRetriever:
    """
    Combines semantic and keyword retrieval using
    Reciprocal Rank Fusion.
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
    ):
        faiss_results = self.faiss.search(query_embedding=query_embedding, top_k=top_k)
        
        bm25_results = self.bm25.search(query=query, top_k=top_k)

        fusion_scores={}
        retrieval_results={}

        self._add_rrf_scores(
            faiss_results,
            fusion_scores,
            retrieval_results,
        )

        self._add_rrf_scores(
            bm25_results,
            fusion_scores,
            retrieval_results,
        )

        ranked_chunks = sorted(fusion_scores.items(),key=lambda x: x[1],reverse=True)

        results = []

        for chunk_id,rrf_score in ranked_chunks[:top_k]:
            result = retrieval_results[chunk_id]
           
            results.append(
                RetrievalResult(
                    chunk=result.chunk,
                    score=rrf_score,
                )
            )

        return results


        def _add_rrf_scores(
            self,
            results: list[RetrievalResult],
            fusion_scores: dict[str, float],
            retrieval_results: dict[str, RetrievalResult],
        ):
            for rank, result in enumerate(results, start=1):
                chunk_id = result.chunk.chunk_id
                fusion_scores.setdefault(chunk_id, 0.0)
                fusion_scores[chunk_id] += 1.0 / (self.rrf_k + rank)
                retrieval_results.setdefault(chunk_id, result)