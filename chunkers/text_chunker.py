from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


from models.document import DocumentPage
from models.document_chunk import DocumentChunk


class TextChunker:
    """
    Splits DocumentPage objects into smaller DocumentChunk objects.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk_pages(
        self,
        pages: list[DocumentPage],
    ) -> list[DocumentChunk]:
        """
        Split all pages into chunks.

        Args:
            pages: List of DocumentPage objects.

        Returns:
            List of DocumentChunk objects.
        """

        chunks = []

        for page in pages:

            # Split the page into smaller text chunks
            texts = self.splitter.split_text(page.text)

            document_name = Path(page.source).stem

            for index, text in enumerate(texts, start=1):

                chunk = DocumentChunk(
                    chunk_id=f"{document_name}_p{page.page_number}_c{index}",
                    source=page.source,
                    source_path=page.source_path,
                    page_number=page.page_number,
                    text=text,
                    character_count=len(text),
                )

                chunks.append(chunk)

        return chunks