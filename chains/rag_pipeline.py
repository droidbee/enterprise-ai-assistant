from pathlib import Path
from llm.llm_client import LLMClient
from llm.prompt_builder import PromptBuilder
from loaders.document_loader import DocumentLoader
from loaders.pdf_loader import PDFLoader
from chunkers.text_chunker import TextChunker
from embeddings.embedding_generator import EmbeddingGenerator
from models.rag_response import RAGResponse
from models.embedded_chunk import EmbeddedChunk
from models.retrieval_result import RetrievalResult
from retrieval.context_builder import ContextBuilder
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

    def __init__(
        self,
        document_path: str,
        index_directory: str = "data/indexes",
        similarity_threshold: float = 0.3,
    ):
        self.similarity_threshold = similarity_threshold
        self.loader = DocumentLoader()
        self.chunker = TextChunker()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = FaissStore()
        self.context_builder = ContextBuilder()
        self.prompt_builder = PromptBuilder()
        self.llm_client = LLMClient()

        document_name = Path(document_path).stem
        self.index_path = Path(index_directory) / f"{document_name}.index"
        self.metadata_path = Path(index_directory) / f"{document_name}.pkl"

        if Path(self.index_path).exists() and Path(self.metadata_path).exists():
            print(
                f"Loading existing index from {self.index_path} and {self.metadata_path}"
            )
            self.vector_store.load(str(self.index_path), str(self.metadata_path))
        else:
            print(f"No knowledge base found")
            print(f"Building new index from {document_path}...")
            self._build_knowledge_base(document_path)
            self.vector_store.save(str(self.index_path), str(self.metadata_path))
            print(f"Knowledge base saved to {self.index_path} and {self.metadata_path}")

    def _build_knowledge_base(self, document_directory: str):
        """
        Builds the knowledge base from the supplied document.
        """

        print("=" * 60)
        print("Building Knowledge Base")
        print("=" * 60)

        print("\nLoading PDF...")
        pages = self.loader.load_directory(document_directory)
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

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievalResult]:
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

    def debug_retrieve(
        self,
        question: str,
        top_k: int = 5,
    ):
        """
        Debugs the retrieval process.
        """
        results = self.retrieve(question, top_k)

        for i, result in enumerate(results, start=1):
            print(f"\nResult {i}")
            print(f"Score : {result.score:.3f}")
            print(f"Source: {result.chunk.source}")
            print(f"Page  : {result.chunk.page_number}")
            print("-" * 80)
            print(result.chunk.text[:300])
            print("-" * 80)

    def ask(self, question: str, debug: bool = False) -> RAGResponse:
        """
        Asks the RAG pipeline a question and returns the answer.
        """
        relevant_chunks = self.retrieve(question)

        retrieval_results = [
            result
            for result in relevant_chunks
            if result.score >= self.similarity_threshold
        ]

        if not retrieval_results:
            return RAGResponse(
                question=question,
                answer="I couldn't find any sufficiently relevant "
                "information in the supplied documents.",
                retrieved_results=[],
                context="",
            )

        context = self.context_builder.build(retrieval_results)
        prompt = self.prompt_builder.build(question, context)
        answer = self.llm_client.generate_response(prompt)
        if debug:
            print("\nRetrieved Context")
            print("=" * 80)
            print(context)
            print("=" * 80)
        return RAGResponse(
            question=question,
            answer=answer,
            retrieved_results=retrieval_results,
            context=context,
        )
