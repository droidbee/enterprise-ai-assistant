import gradio as gr

from chains import rag_pipeline
from chains.rag_pipeline import RAGPipeline

rag_pipeline = RAGPipeline(
    document_path="data/documents",
)


def ask(question: str):
    response = rag_pipeline.ask(question)

    sources = []

    for result in response.retrieved_results:
        sources.append(f"{result.chunk.source} (Page {result.chunk.page_number})")

    return (response.answer, "\n".join(sources))


with gr.Blocks(
    title="Enterprise AI Assistant",
) as demo:
    gr.Markdown("Enterprise AI Assistant")
    gr.Markdown("Ask questions about your enterprise documents.")

    question_input = gr.Textbox(
        label="Question",
        placeholder="Enter your question here...",
        lines=2,
    )

    ask_button = gr.Button("Ask", variant="primary")

    answer = gr.Markdown(
        label="Answer",
    )

    sources = gr.Markdown(
        label="Retrieved Documents:",
    )

    ask_button.click(
        fn=ask,
        inputs=question_input,
        outputs=[answer, sources],
    )

if __name__ == "__main__":
    demo.launch(share=False)
