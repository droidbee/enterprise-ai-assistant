from dataclasses import dataclass
from models.embedded_chunk import EmbeddedChunk
from models.retrieval_result import RetrievalResult


@dataclass
class RAGResponse:
    """
    Represents the complete output of a RAG query.
    """
    question: str
    answer: str
    retrieved_results: list[RetrievalResult]
    context: str
    

   