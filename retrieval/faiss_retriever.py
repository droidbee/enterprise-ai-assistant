from models.retrieval_result import RetrievalResult
from vectorstore.faiss_store import FaissStore


class FaissRetriever:
    """
    Retrieves document chunks using a Faiss vector store.
    """

    def __init__(self, store: FaissStore):
        self.store = store

    def search(
        self,
        query_embedding,
        top_k: int = 5,
    ) -> list[RetrievalResult]:

        return self.store.search(
            query_embedding,
            top_k,
        )