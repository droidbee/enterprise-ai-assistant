from loaders.pdf_loader import PDFLoader
from chunkers.text_chunker import TextChunker
from embeddings.embedding_generator import EmbeddingGenerator
from models.embedded_chunk import EmbeddedChunk
from vectorstore.faiss_store import FaissStore


class RAGPipeline:
    """
    End-to-end Retrieval pipeline.

    Responsibilities:
    - Load documents
    - Chunk documents
    - Generate embeddings
    - Build the FAISS index
    - Retrieve relevant chunks for a user query
    """

    def __init__(self, document_path: str):
        self.loader = PDFLoader()
        self.chunker = TextChunker()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = FaissStore()
        self._build_index(document_path)

    def _build_index(self, document_path: str):
        """
        Builds the knowledge base from the supplied document.
        """

        print("=" * 60)
        print("Building Knowledge Base")
        print("=" * 60)

        print("\nLoading PDF...")
        pages = self.loader.load(document_path)
        print(f"Loaded {len(pages)} pages")

        print("\nChunking document...")
        chunks = self.chunker.chunk_pages(pages)
        print(f"Created {len(chunks)} chunks")

        print("\nGenerating embeddings...")
        embedded_chunks = self.embedding_generator.generate_embeddings(chunks)
        print(f"Generated {len(embedded_chunks)} embeddings")

        print("\nBuilding FAISS index...")
        self.vector_store.create_index(embedded_chunks)
        print(f"Indexed {self.vector_store.index.ntotal} vectors")

        print("\nKnowledge Base Ready!")
        print("=" * 60)

    def retrieve(self, question: str, top_k: int = 5) -> list[EmbeddedChunk]:
        """
        Retrieves the most relevant chunks for a user query.

        Args:
        question: The user's query.
        top_k: The number of relevant chunks to retrieve.

        Returns:
        A list of relevant chunks.
        """

        query_embedding = self.embedding_generator.generate_query_embedding(question)
        return self.vector_store.search(query_embedding, top_k)
