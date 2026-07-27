from chains.rag_pipeline import RAGPipeline


def main():
    """
    Main function to test the RAG application.
    """
    rag_pipeline = RAGPipeline("data/documents/HR_Policy.pdf")
    while True:
        print()

        question = input("Ask a question (or 'exit'): ")

        if question.lower() == "exit":
            break

        print("\nThinking...\n")

        answer = rag_pipeline.ask(question)

        print("=" * 80)
        print(answer)
        print("=" * 80)

if __name__ == "__main__":
    main()