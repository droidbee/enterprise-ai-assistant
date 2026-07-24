from dataclasses import dataclass
import numpy as np

@dataclass
class EmbeddedChunk:
    """
    Represents one chunk of text ready for embedding.
    """
    chunk_id: str
    source: str
    source_path: str
    page_number: int
    text: str
    character_count: int
    embedding: np.ndarray