from pathlib import Path
from loaders.pdf_loader import PDFLoader
from models.document import DocumentPage


class DocumentLoader:
    """
    Loads every document in a directory.
    """

    def __init__(self):
        self.pdf_loader = PDFLoader()
        
    def load_directory(self, directory: str,extensions: list[str] = ["pdf"]) -> list[DocumentPage]:
        """
        Loads every document in a directory.
        """
        all_pages=[]
        
        pdf_files=Path(directory).glob("*.pdf")
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in {directory}")
        for pdf_file in pdf_files:
            print(f"Loading {pdf_file}")
            pages = self.pdf_loader.load(str(pdf_file))
            all_pages.extend(pages)
        return all_pages
       
        