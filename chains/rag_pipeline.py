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
from retrieval.bm25_retriever import BM25Retriever
from retrieval.context_builder import ContextBuilder
from retrieval.faiss_retriever import FaissRetriever
from retrieval.hybrid_retriever import HybridRetriever
from vectorstore.faiss_store import FaissStore
from memory.conversation_memory import ConversationMemory
from memory.query_rewriter import QueryRewriter


class RAGPipeline:
    """
    End-to-end Retrieval pipeline.

    Responsibilities:
    - Load documents
    - Chunk documents
    - Generate embeddings
    - Build the FAISS index
    - Build a BM25 index over the same chunks
    - Retrieve relevant chunks with hybrid search
    """

    def __init__(
        self,
        document_path: str,
        index_directory: str = "data/indexes",
    ):
        self.loader = DocumentLoader()
        self.chunker = TextChunker()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = FaissStore()
        self.context_builder = ContextBuilder()
        self.prompt_builder = PromptBuilder()
        self.llm_client = LLMClient()
        self.query_rewriter = QueryRewriter()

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

        self._build_hybrid_retriever()

    def _build_hybrid_retriever(self):
        """
        Builds keyword search over the chunks already stored with the FAISS index.
        """

        print("Building BM25 index for hybrid retrieval...")
        self.bm25_retriever = BM25Retriever()
        self.bm25_retriever.build_index(self.vector_store.embedded_chunks)
        self.faiss_retriever = FaissRetriever(self.vector_store)
        self.hybrid_retriever = HybridRetriever(
            self.faiss_retriever,
            self.bm25_retriever,
        )
        print(f"BM25 index ready with {len(self.vector_store.embedded_chunks)} chunks")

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
        # A chunk just outside the FAISS top 5 never reaches fusion.
        # Ask each retriever for at least 10 candidates, then keep top_k.
        candidate_k = max(top_k, 10)
        results = self.hybrid_retriever.search(
            query_embedding,
            question,
            top_k=candidate_k,
        )
        return results[:top_k]

    def _debug_retrieve(self,
              question: str,
              top_k: int = 5,
              results: list[RetrievalResult] = None
        ):
        if results is None:
            results = self.retrieve(question, top_k)

        for i, result in enumerate(results, start=1):
            print(f"\nResult {i}")

            print(
                f"FAISS Score: "
                f"{result.faiss_score:.4f}"
                if result.faiss_score is not None
                else "FAISS Score: N/A"
            )

            print(
                f"BM25 Score : "
                f"{result.bm25_score:.4f}"
                if result.bm25_score is not None
                else "BM25 Score : N/A"
            )

            print(
                f"RRF Score  : "
                f"{result.rrf_score:.4f}"
                if result.rrf_score is not None
                else "RRF Score  : N/A"
            )

            print(f"Source: {result.chunk.source}")
            print(f"Page  : {result.chunk.page_number}")
            print("-" * 80)
            print(result.chunk.text[:300])
            print("-" * 80)

    def ask(self, question: str, debug: bool = False,memory: ConversationMemory | None=None) -> RAGResponse:
        """
        Asks the RAG pipeline a question and returns the answer.
        """
        
        history = memory.get_history() if memory is not None else []
        retrieval_question = self.query_rewriter.rewrite(question, history)

        
        print(f"\nOriginal question: {question}")
        print(f"Retrieval question: {retrieval_question}")

        retrieval_results = self.retrieve(retrieval_question)

        if not retrieval_results:
            if memory is not None:
                memory.add_turn(question, "I couldn't find any sufficiently relevant information in the supplied documents.")
            return RAGResponse(
                question=question,
                answer="I couldn't find any sufficiently relevant "
                "information in the supplied documents.",
                retrieved_results=[],
                context="",
            )

        context = self.context_builder.build(retrieval_results)
        prompt = self.prompt_builder.build(retrieval_question, context)
        answer = self.llm_client.generate_response(prompt)
        if debug:
            print("\nRetrieved Context")
            print("=" * 80)
            print(context)
            print("=" * 80)

        if memory is not None:
            memory.add_turn(question, answer)
        return RAGResponse(
            question=question,
            answer=answer,
            retrieved_results=retrieval_results,
            context=context,
        )
