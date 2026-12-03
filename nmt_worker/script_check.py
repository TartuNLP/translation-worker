import unicodedata


def cyrillic_output(text: str) -> bool:
    """
    Whether a translation is in Cyrillic script: it has Cyrillic letters and either no Latin letters or fewer Latin than
    Cyrillic ones. Used for Latin-script target languages, where such output is in the wrong language (usually
    Russian); a Latin-script translation that keeps a Cyrillic name or quote passes, and so does text without letters.
    """
    latin = cyrillic = 0
    for char in text:
        if char.isalpha():
            name = unicodedata.name(char, '')
            latin += name.startswith('LATIN')
            cyrillic += name.startswith('CYRILLIC')
    return cyrillic > 0 and cyrillic > latin
