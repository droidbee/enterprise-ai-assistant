
import gradio as gr

from chains.rag_pipeline import RAGPipeline
from memory.conversation_memory import ConversationMemory


# Shared knowledge base and RAG pipeline.
# Conversation memory is NOT shared.
rag_pipeline = RAGPipeline(
    document_path="data/documents",
)


def create_memory():
    """
    Creates an independent conversation memory
    for each Gradio session.
    """
    return ConversationMemory(max_turns=5)


def ask(question, chat_history, memory):
    """
    Processes a question using session-specific memory.
    """

    if memory is None:
        memory = create_memory()

    if chat_history is None:
        chat_history = []

    if not question or not question.strip():
        yield chat_history, memory, ""
        return

    # Avoid mutating the incoming chat history directly.
    chat_history = list(chat_history)

    # Display the question immediately.
    chat_history.append({
        "role": "user",
        "content": question,
    })

    chat_history.append({
        "role": "assistant",
        "content": "⏳ Thinking...",
    })

    yield chat_history, memory, ""

    try:
        response = rag_pipeline.ask(
            question=question,
            memory=memory,
        )

        # Deduplicate document/page references.
        seen_sources = set()
        sources = []

        for result in response.retrieved_results:
            source = result.chunk.source
            page = result.chunk.page_number

            source_key = (source, page)

            if source_key not in seen_sources:
                seen_sources.add(source_key)
                sources.append(
                    f"- {source} (Page {page})"
                )

        answer = response.answer

        if sources:
            answer += (
                "\n\n**Retrieved Documents:**\n"
                + "\n".join(sources)
            )

        # Replace the temporary Thinking message.
        chat_history[-1] = {
            "role": "assistant",
            "content": answer,
        }

    except Exception as error:
        chat_history[-1] = {
            "role": "assistant",
            "content": (
                "An error occurred while processing your question. "
                "Please try again."
            ),
        }

        print(f"RAG error: {error}")

    yield chat_history, memory, ""


def clear_conversation():
    """
    Clears chat history and creates a fresh memory.
    """
    return [], create_memory(), ""


with gr.Blocks(
    title="Enterprise AI Assistant",
) as demo:

    gr.Markdown("# Enterprise AI Assistant")
    gr.Markdown(
        "Ask questions about your enterprise documents."
    )

    memory_state = gr.State(value=create_memory)

    chatbot = gr.Chatbot(
        label="Conversation",
        height=450,
    )

    question_input = gr.Textbox(
        label="Question",
        placeholder="Ask a question...",
        lines=2,
    )

    with gr.Row():
        ask_button = gr.Button(
            "Ask",
            variant="primary",
        )

        new_conversation_button = gr.Button(
            "New Conversation",
            variant="secondary",
        )

    ask_button.click(
        fn=ask,
        inputs=[
            question_input,
            chatbot,
            memory_state,
        ],
        outputs=[
            chatbot,
            memory_state,
            question_input,
        ],
        show_progress="full",
    )

    question_input.submit(
        fn=ask,
        inputs=[
            question_input,
            chatbot,
            memory_state,
        ],
        outputs=[
            chatbot,
            memory_state,
            question_input,
        ],
        show_progress="full",
    )

    new_conversation_button.click(
        fn=clear_conversation,
        inputs=None,
        outputs=[
            chatbot,
            memory_state,
            question_input,
        ],
        queue=False,
    )


if __name__ == "__main__":
    demo.queue()
    demo.launch(share=False)
