from loaders.pdf_loader import PDFLoader
from chunkers.text_chunker import TextChunker
from embeddings.embedding_generator import EmbeddingGenerator
import numpy as np

def main():
    loader = PDFLoader()
    chunker = TextChunker()
    embedding_generator = EmbeddingGenerator()

    pages = loader.load("data/documents/EmployeeHandBook.pdf")
    chunks = chunker.chunk_pages(pages)
    embedded_chunks = embedding_generator.generate_embeddings(chunks)

    print(f"Pages           : {len(pages)}")
    print(f"Chunks          : {len(chunks)}")
    print(f"Embedded Chunks : {len(embedded_chunks)}")

    first_chunk = embedded_chunks[0]
    print(f"First Chunk ID   : {first_chunk.chunk_id}")
    print(f"First Chunk Page Number : {first_chunk.page_number}")
    print(f"First Chunk Character Count : {first_chunk.character_count}")
    print(f"First Chunk Text : {first_chunk.text[:150]}")
    print(f"First Chunk Embedding : {first_chunk.embedding}")

    print("Vector Length")

    print(len(first_chunk.embedding))
    print(np.linalg.norm(first_chunk.embedding))
    print(first_chunk.embedding.shape)
    print(first_chunk.embedding.dtype)
    print(np.linalg.norm(first_chunk.embedding))

if __name__ == "__main__":
    main()