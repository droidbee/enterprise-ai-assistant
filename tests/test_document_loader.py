from loaders.document_loader import DocumentLoader


def main():
    """
    Main function to test the DocumentLoader.
    """
    document_loader = DocumentLoader()
    pages = document_loader.load_directory("data/documents")
    print(f"Loaded {len(pages)} pages")

    print(f"\n\nFirst 5 Pages:")
    print("=" * 80)
    for page in pages[:5]:
        print(f"Page {page.page_number}: {page.source}")

if __name__ == "__main__":
    main()