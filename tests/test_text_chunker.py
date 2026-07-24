from loaders.pdf_loader import PDFLoader
from chunkers.text_chunker import TextChunker


def main():

    loader = PDFLoader()

    chunker = TextChunker()

    pages = loader.load(
        "data/documents/EmployeeHandBook.pdf"
    )

    chunks = chunker.chunk_pages(pages)

    print(f"Pages  : {len(pages)}")

    print(f"Chunks : {len(chunks)}")

    print()

    for chunk in chunks[:5]:

        print("-" * 60)

        print(chunk.chunk_id)

        print(chunk.page_number)

        print(chunk.character_count)

        print(chunk.text[:150])
        #print(repr(chunk.text[:150]))


if __name__ == "__main__":
    main()