
from dataclasses import dataclass


@dataclass
class ConversationTurn:
    """
    Represents one user question and assistant response.
    """
    question: str
    answer: str


class ConversationMemory:
    """
    Stores recent conversation exchanges in memory.
    """

    def __init__(self, max_turns: int = 5):
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")

        self.max_turns = max_turns
        self.turns: list[ConversationTurn] = []

    def add_turn(self, question: str, answer: str):
        """
        Adds a completed conversation exchange.
        """
        self.turns.append(
            ConversationTurn(
                question=question,
                answer=answer,
            )
        )

        # Keep only the most recent exchanges.
        self.turns = self.turns[-self.max_turns:]

    def get_history(self) -> list[ConversationTurn]:
        """
        Returns a copy of the stored conversation history.
        """
        return self.turns.copy()

    def clear(self):
        """
        Removes all conversation exchanges.
        """
        self.turns.clear()
