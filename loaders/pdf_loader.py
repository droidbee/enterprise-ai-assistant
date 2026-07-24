import fitz
from pathlib import Path
from models.document import DocumentPage
from utils.text_cleaner import clean_text

class PDFLoader:
    """
    Loads a PDF file and returns a list of DocumentPage objects.
    """
    def load(self, file_path: str) -> list[DocumentPage]:
        """
        Loads a PDF file and returns a list of DocumentPage objects.
        """
        pdf_path = Path(file_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"File {pdf_path} does not exist")
        document = fitz.open(pdf_path)
        pages = []
        for page_index in range(len(document)):
            page = document[page_index]
            text = page.get_text()
            text = clean_text(text)
            pages.append(DocumentPage(
                source=str(pdf_path.name),
                source_path=str(pdf_path),
                page_number=page_index+1,
                text=text,
                character_count=len(text)
            ))
        document.close()
        return pages