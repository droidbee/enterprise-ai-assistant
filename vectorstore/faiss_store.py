from pathlib import Path
import pickle
from models.embedded_chunk import EmbeddedChunk
import numpy as np
import faiss

from models.retrieval_result import RetrievalResult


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
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(vectors)

    def search(self, query_embedding: np.ndarray, top_k: int = 5)->list[RetrievalResult]:
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first.")
        query_vector=query_embedding.reshape(1,-1)
        scores, indices = self.index.search(query_vector, top_k)
        results=[]

        for score, index in zip(scores[0], indices[0]):
            if index==-1:
                continue
            results.append(RetrievalResult(chunk=self.embedded_chunks[index], faiss_score=float(score)))

        return results

    def save(self, index_path: str,metadata_path: str):
        """
        Save the index and metadata to disk.

        Args:
        index_path: The path to save the index.
        metadata_path: The path to save the metadata.
        """
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first.")
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with open(metadata_path, "wb") as file:
            pickle.dump(self.embedded_chunks, file)

    def load(self, index_path: str,metadata_path: str):
        """
        Load the index and metadata from disk.

        Args:
        index_path: The path to load the index.
        metadata_path: The path to load the metadata.
        """
        self.index = faiss.read_index(str(index_path))
        with open(metadata_path, "rb") as file:
            self.embedded_chunks = pickle.load(file)

    