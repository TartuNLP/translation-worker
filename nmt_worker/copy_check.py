def _letters_and_digits(text: str) -> str:
    return ''.join(char for char in text.casefold() if char.isalnum())


def source_copy(output: str, source: str, min_words: int = 3) -> bool:
    """
    Whether a translation only copies its source: the same letters and digits, ignoring case, spacing and punctuation.
    Used with beam search, where a copy of the source can outscore the translations: after its first token, every
    copied token is near-certain. Only sources of at least min_words words with letters count, as names, numbers and
    short phrases are often the same in both languages.
    """
    if sum(1 for word in source.split() if any(char.isalpha() for char in word)) < min_words:
        return False
    return _letters_and_digits(output) == _letters_and_digits(source)
