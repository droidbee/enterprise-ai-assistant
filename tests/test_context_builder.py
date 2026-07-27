from chains.rag_pipeline import RAGPipeline
from retrieval.context_builder import ContextBuilder

def main():
    pipeline = RAGPipeline( document_path="data/documents/EmployeeHandBook.pdf")
    chunks = pipeline.retrieve("Detail leave policy")
    context = ContextBuilder().build(chunks)
    print(context)

if __name__ == "__main__":
    main()