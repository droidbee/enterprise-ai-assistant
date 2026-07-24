import re


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving paragraphs.
    """

    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines = []

    previous_blank = False

    for line in text.split("\n"):

        # Remove leading/trailing whitespace
        line = line.strip()

        # Empty line
        if line == "":
            if not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    text = "\n".join(cleaned_lines)

    # Collapse multiple spaces inside a line
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()