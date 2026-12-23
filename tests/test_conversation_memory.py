
from memory.conversation_memory import ConversationMemory


def main():
    memory = ConversationMemory(max_turns=3)

    print("\nAdding conversation turns...")

    memory.add_turn(
        "How many WFH days are allowed?",
        "6 days per quarter."
    )

    memory.add_turn(
        "Can unused days be carried forward?",
        "No, unused days expire at the end of the quarter."
    )

    memory.add_turn(
        "Who approves additional WFH days?",
        "The HR Head."
    )

    print("\nCurrent history:")
    for turn in memory.get_history():
        print(f"User: {turn.question}")
        print(f"Assistant: {turn.answer}\n")

    print("\nAdding a fourth turn...")
    memory.add_turn(
        "How should I submit a WFH request?",
        "Through HRMS."
    )

    print("\nHistory after exceeding max_turns:")
    for turn in memory.get_history():
        print(f"User: {turn.question}")
        print(f"Assistant: {turn.answer}\n")

    print("\nClearing conversation...")
    memory.clear()

    print(f"Remaining turns: {len(memory.get_history())}")


if __name__ == "__main__":
    main()
