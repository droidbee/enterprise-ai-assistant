from dataclasses import dataclass


@dataclass
class DocumentPage:
    """
    Represents one page of a document.
    """
    
    source: str
    source_path: str
    page_number: int
    text: str
    character_count: int
    