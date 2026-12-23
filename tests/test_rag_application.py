from chains.rag_pipeline import RAGPipeline


def main():
    """
    Main function to test the RAG application.
    """
    rag_pipeline = RAGPipeline("data/documents")
    while True:
        print()

        question = input("Ask a question (or 'exit'): ")

        if question.lower() == "exit":
            break

        print("\nThinking...\n")

        response = rag_pipeline.ask(question)

        print("=" * 80)
        print(response.answer)
      
        seen = set()
        if response.retrieved_results:
              print(f"\nRetrieved Documents:\n")
              for result in response.retrieved_results:
                    key = (result.chunk.source, result.chunk.page_number)
                    if key not in seen:
                        print(
                            f"{result.chunk.source}, \nPage: {result.chunk.page_number} \nRRF Score: {result.rrf_score:3f}"
                        )
                        seen.add(key)
       
        print("=" * 80)


if __name__ == "__main__":
    main()
