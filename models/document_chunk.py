from dataclasses import dataclass

@dataclass
class DocumentChunk:
    """
    Represents one chunk of text ready for embedding.
    """
    chunk_id: str
    source: str
    source_path: str
    page_number: int
    text: str
    character_count: int