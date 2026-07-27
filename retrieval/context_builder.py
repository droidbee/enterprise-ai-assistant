from models.embedded_chunk import EmbeddedChunk


class ContextBuilder:
    """
    Builds a formatted context string from retrieved chunks.
    """

    def build(
        self,
        chunks: list[EmbeddedChunk],
    ) -> str:

        sections = []

        for chunk in chunks:

            section = (
                f"Source: {chunk.source}\n"
                f"Page: {chunk.page_number}\n\n"
                f"{chunk.text}"
            )

            sections.append(section)

        return "\n\n" + ("-" * 80 + "\n\n").join(sections)