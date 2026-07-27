from chains.rag_pipeline import RAGPipeline
from vectorstore.faiss_store import FaissStore

def main():
    pipeline = RAGPipeline("data/documents/EmployeeHandBook.pdf")
    pipeline.vector_store.save("data/indexes/handbook.index", "data/indexes/handbook.pkl")

    faiss_store = FaissStore()
    faiss_store.load("data/indexes/handbook.index", "data/indexes/handbook.pkl")

    print(faiss_store.index.ntotal)

if __name__ == "__main__":
    main()