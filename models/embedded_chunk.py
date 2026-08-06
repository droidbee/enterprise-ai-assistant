from dataclasses import dataclass
import numpy as np

from models.document_chunk import DocumentChunk


@dataclass
class EmbeddedChunk(DocumentChunk):
    """
    A document chunk with its embedding vector.
    """
    embedding: np.ndarray