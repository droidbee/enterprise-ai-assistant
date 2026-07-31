from models.embedded_chunk import EmbeddedChunk
from models.retrieval_result import RetrievalResult


class ContextBuilder:
    """
    Builds a formatted context string from retrieved chunks.
    """

    def build(
        self,
        results: list[RetrievalResult],
    ) -> str:

        sections = []

        for result in results:

            section = (
                f"Source: {result.chunk.source}\n"
                f"Page: {result.chunk.page_number}\n\n"
                f"{result.chunk.text}"
            )

            sections.append(section)

        return "\n\n" + ("-" * 80 + "\n\n").join(sections)