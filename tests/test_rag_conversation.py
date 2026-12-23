
from chains.rag_pipeline import RAGPipeline
from memory.conversation_memory import ConversationMemory


def main():
    pipeline = RAGPipeline(
        document_path="data/documents",
    )

    memory = ConversationMemory(max_turns=5)

    questions = [
        "List all persons with first name Thara.",
        "What is the email address of the second person?",
        "What about the first person?",
        "How many WFH days are allowed?",
    ]

    for question in questions:
        print("\n" + "=" * 70)
        print(f"User: {question}")

        response = pipeline.ask(
            question=question,
            memory=memory,
            debug=False,
        )

        print(f"\nAssistant: {response.answer}")

    print("\n" + "=" * 70)
    print("Conversation history:")

    for turn in memory.get_history():
        print(f"\nUser: {turn.question}")
        print(f"Assistant: {turn.answer}")


if __name__ == "__main__":
    main()
