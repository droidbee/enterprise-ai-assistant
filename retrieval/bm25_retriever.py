from rank_bm25 import BM25Okapi
from models.document_chunk import DocumentChunk
from models.retrieval_result import RetrievalResult
from utils.tokenizer import tokenize


class BM25Retriever:
    """
    Performs keyword-based retrieval using BM25 algorithm.
    """

    def __init__(self):
        self.bm25 = None
        self.chunks: list[DocumentChunk] = []

    def build_index(self, chunks: list[DocumentChunk]):
        """
        Builds the BM25 index from the list of chunks.
        """
        self.chunks = chunks

        tokenized_chunks = [tokenize(chunk.text) for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if self.bm25 is None:
            raise ValueError("BM25 index not built. Call build_index() first.")

        query_tokens = tokenize(query)

        scores = self.bm25.get_scores(query_tokens)

        ranked_results = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        

        results = []
        for index, score in ranked_results[:top_k]:
            if score <= 0.0:
                break;
            chunk = self.chunks[index]
            results.append(RetrievalResult(chunk=chunk, bm25_score=float(score)))
        return results
