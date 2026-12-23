from dataclasses import dataclass
from models.document_chunk import DocumentChunk


@dataclass
class RetrievalResult:
    """
    Represents one retrieval result along with its similarity score.

    """

    chunk: DocumentChunk
    
    faiss_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    
