from dataclasses import dataclass
from models.document_chunk import DocumentChunk


@dataclass
class RetrievalResult:
    """
    Represents one retrieval result along with its similarity score.

    """

    chunk: DocumentChunk
    score: float
