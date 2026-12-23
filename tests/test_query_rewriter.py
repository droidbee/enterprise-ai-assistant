from memory.conversation_memory import ConversationMemory
from memory.query_rewriter import QueryRewriter


def main():
    memory = ConversationMemory()

    memory.add_turn(
        "List all persons with first name Thara.",
        "Found two persons: Thara D'souza and Thara S Nair."
    )

    rewriter = QueryRewriter()

    questions = [
        "What is the email address of the second person?",
        "What about the first person?",
        "How many WFH days are allowed?",
    ]

    for question in questions:
        rewritten = rewriter.rewrite(
            question,
            memory.get_history(),
        )

        print("\nOriginal question:", question)
        print("Rewritten question:", rewritten)
        print("-" * 60)


    print("\nTesting with empty conversation history...")

    question = "How many WFH days are allowed?"

    rewritten = rewriter.rewrite(
        question,
        [],
    )

    print("\nOriginal question:", question)
    print("Rewritten question:", rewritten)


if __name__ == "__main__":
    main()