from models.embedded_chunk import EmbeddedChunk
import numpy as np
import faiss


class FaissStore:
    """
    A class to store and retrieve embeddings using Faiss.
    """
    def __init__(self):
        self.index = None
        self.embedded_chunks = []

    
    def create_index(self, embedded_chunks: list[EmbeddedChunk]):
        self.embedded_chunks = embedded_chunks
        vectors = [chunk.embedding for chunk in embedded_chunks]
        vectors = np.array(vectors,dtype=np.float32)
        dimension = vectors.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(vectors)

    def search(self, query_embedding: np.ndarray, top_k: int = 5)->list[EmbeddedChunk]:
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first.")
        query_vector=query_embedding.reshape(1,-1)
        scores, indices = self.index.search(query_vector, top_k)
        return [self.embedded_chunks[index] for index in indices[0]]

    