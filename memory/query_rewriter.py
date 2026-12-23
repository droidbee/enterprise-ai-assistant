
import json
from llm.llm_client import LLMClient
from memory.conversation_memory import ConversationTurn


class QueryRewriter:
    """
    Determines whether a question depends on conversation history
    and rewrites it only when necessary.
    """

    def __init__(self):
        self.llm_client = LLMClient()

    def rewrite(
        self,
        question: str,
        history: list[ConversationTurn],
    ) -> str:

        if not history:
            return question

        conversation = "\n".join(
            f"User: {turn.question}\nAssistant: {turn.answer}"
            for turn in history
        )

        prompt = f"""
You are a history-aware query rewriting component in a RAG system.

Your task is to determine whether the latest question requires
conversation history to be understood.

Rules:
1. Examine the LATEST question first.
2. If the latest question is complete and understandable on its own,
   it does NOT require history.
3. Do not change the topic of an independent question.
4. Only use conversation history when the latest question contains
   references that cannot be resolved without it.
5. When history is needed, rewrite the question into a standalone
   retrieval query.
6. Preserve the user's original intent.
7. Never answer the question.
8. Never invent information.
9. Return ONLY valid JSON. No markdown or explanations.

Examples:

Latest question: How many WFH days are allowed?
Output:
{{"requires_history": false, "standalone_query": "How many WFH days are allowed?"}}

History:
User: List all persons named Thara.
Assistant: Thara D'souza and Thara S Nair.

Latest question: What is the email address of the second person?
Output:
{{"requires_history": true, "standalone_query": "What is the email address of Thara S Nair?"}}

History:
User: What is the WFH policy?
Assistant: Employees can take 6 WFH days per quarter.

Latest question: Can I carry them forward?
Output:
{{"requires_history": true, "standalone_query": "Can employees carry unused WFH days forward to the next quarter?"}}

Now process this input.

Conversation history:
<conversation>
{conversation}
</conversation>

Latest question:
<question>
{question}
</question>

JSON output:
"""

        response = self.llm_client.generate_response(prompt).strip()

        try:
            # Handle models that wrap JSON in a markdown code fence.
            if response.startswith("```"):
                response = response.split("\n", 1)[-1]
                response = response.rsplit("```", 1)[0].strip()

            result = json.loads(response)

            requires_history = result.get("requires_history")
            standalone_query = result.get("standalone_query")

            if requires_history is False:
                return question

            if requires_history is True:
                if isinstance(standalone_query, str) and standalone_query.strip():
                    return standalone_query.strip()

            return question

        except (json.JSONDecodeError, TypeError, AttributeError):
            # If the LLM returns an invalid response,
            # avoid applying an unreliable rewrite.
            return question
