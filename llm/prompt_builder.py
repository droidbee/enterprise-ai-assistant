class PromptBuilder:

    def build(
        self,
        question: str,
        context: str,
    ) -> str:

        return f"""
You are an enterprise AI assistant.

Answer the user's question using ONLY the supplied context.

If the answer cannot be found in the context, reply:

"I couldn't find that information in the supplied documents."

Be concise and accurate.

Context:
{context}

Question:
{question}

Answer:
""".strip()