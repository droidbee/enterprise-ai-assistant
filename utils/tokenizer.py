import re


def tokenize(text: str) -> list[str]:
    """
    Tokenize text into lowercase words.

    Removes punctuation while preserving
    alphanumeric words.
    """

    return re.findall(
        r"\b\w+\b",
        text.lower(),
    )