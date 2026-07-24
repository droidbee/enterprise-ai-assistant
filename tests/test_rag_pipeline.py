from chains.rag_pipeline import RAGPipeline

def main():
    rag_pipeline = RAGPipeline("data/documents/EmployeeHandBook.pdf")
   
    
    while True:
        query = input("Enter a query: ")
        if query.lower() == "exit":
            break
        results = rag_pipeline.retrieve(query, top_k=5)
        for i,result in enumerate(results,start=1):
            print(f"Result {i} :")
            print(f"Source : {result.source}")
            print(f"Text : {result.text[:500]}")
            print("-" * 60)

if __name__ == "__main__":
    main()