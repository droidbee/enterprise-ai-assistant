from loaders.pdf_loader import PDFLoader

def main():

    loader = PDFLoader()

    pages = loader.load("data/documents/EmployeeHandBook.pdf")

    print(f"Total Pages: {len(pages)}")

    for page in pages:
        print("-" * 50)
        print(f"Source : {page.source}")
        print(f"Page   : {page.page_number}")
        print(f"Text   : {page.text[:500]}")
        print(f"Character Count: {page.character_count}")


if __name__ == "__main__":
    main()