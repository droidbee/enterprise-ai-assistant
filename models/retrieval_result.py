from dataclasses import dataclass
from models.embedded_chunk import EmbeddedChunk


@dataclass
class RetrievalResult:
    """
    Represents one retrieval result along with its similarity score.

    """

    chunk: EmbeddedChunk
    score: float
