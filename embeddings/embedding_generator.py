from sentence_transformers import SentenceTransformer
from models.document_chunk import DocumentChunk
from models.embedded_chunk import EmbeddedChunk

class EmbeddingGenerator:
    """
    Generates embeddings for text chunks.
    """
    def __init__(self, model_name: str ="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, chunks: list[DocumentChunk]) -> list[EmbeddedChunk]:
        """
        Generate embeddings for a list of document chunks.

        Args:
        chunks: List of DocumentChunk objects.

        Returns:
        List of EmbeddedChunk objects.
        """
        texts=[chunk.text for chunk in chunks]
        vectors=self.model.encode(
                        texts,
                        normalize_embeddings=True,
                        convert_to_numpy=True)
        embedded_chunks=[]
        for chunk, vector in zip(chunks, vectors):
           embedded_chunks.append(EmbeddedChunk(
               chunk_id=chunk.chunk_id,
               source=chunk.source,
               source_path=chunk.source_path,
               page_number=chunk.page_number,
               text=chunk.text,
               character_count=chunk.character_count,
               embedding=vector))
      
        return embedded_chunks

    def generate_query_embedding(self, query: str):
        """
        Generate an embedding for a query.

        Args:
        query: The query to generate an embedding for.

        Returns:
        The embedding for the query.
        """
        return self.model.encode(query, normalize_embeddings=True, convert_to_numpy=True)