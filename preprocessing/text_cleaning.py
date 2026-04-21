# """
# Phase 2 — Text Cleaning
# ========================
# Cleans extracted PDF text: removes noise, normalizes
# unicode, fixes spacing, strips headers/footers.
# """

# import re
# import unicodedata
# from typing import str as StrType


# def normalize_unicode(text: str) -> str:
#     """Normalize unicode characters to ASCII-compatible form."""
#     return unicodedata.normalize("NFKC", text)


# def remove_headers_footers(text: str) -> str:
#     """Heuristically remove repeating header/footer lines."""
#     lines = text.split("\n")
#     # Remove very short lines that appear repeatedly (likely headers/footers)
#     from collections import Counter
#     line_counts = Counter(l.strip() for l in lines if l.strip())
#     repeated = {l for l, c in line_counts.items() if c > 3 and len(l) < 80}
#     cleaned = [l for l in lines if l.strip() not in repeated]
#     return "\n".join(cleaned)


# def fix_hyphenation(text: str) -> str:
#     """Rejoin words broken across lines by hyphenation."""
#     return re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)


# def normalize_whitespace(text: str) -> str:
#     """Collapse multiple spaces/newlines."""
#     text = re.sub(r'[ \t]+', ' ', text)
#     text = re.sub(r'\n{3,}', '\n\n', text)
#     return text.strip()


# def remove_special_chars(text: str, keep_punctuation: bool = True) -> str:
#     """Remove non-printable and control characters."""
#     if keep_punctuation:
#         text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
#     else:
#         text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
#     return text


# def clean_text(text: str) -> str:
#     """Full cleaning pipeline."""
#     text = normalize_unicode(text)
#     text = remove_headers_footers(text)
#     text = fix_hyphenation(text)
#     text = remove_special_chars(text, keep_punctuation=True)
#     text = normalize_whitespace(text)
#     return text


# if __name__ == "__main__":
#     sample = "This  is  a   test.\n\n\nWith   bad   spacing.\n-\nAnd broken-\nwords."
#     print(clean_text(sample))
"""
Phase 2 — Text Cleaning
========================
Cleans extracted PDF text: removes noise, normalizes
unicode, fixes spacing, strips headers/footers.
"""

import re
import unicodedata


def normalize_unicode(text: str) -> str:
    """Normalize unicode characters to ASCII-compatible form."""
    return unicodedata.normalize("NFKC", text)


def remove_headers_footers(text: str) -> str:
    """Heuristically remove repeating header/footer lines."""
    lines = text.split("\n")

    from collections import Counter
    line_counts = Counter(l.strip() for l in lines if l.strip())

    repeated = {l for l, c in line_counts.items() if c > 3 and len(l) < 80}
    cleaned = [l for l in lines if l.strip() not in repeated]

    return "\n".join(cleaned)


def fix_hyphenation(text: str) -> str:
    """Rejoin words broken across lines by hyphenation."""
    return re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces/newlines."""
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def remove_special_chars(text: str, keep_punctuation: bool = True) -> str:
    """Remove non-printable and control characters."""
    if keep_punctuation:
        text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    else:
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    return text


def clean_text(text: str) -> str:
    """Full cleaning pipeline."""
    text = normalize_unicode(text)
    text = remove_headers_footers(text)
    text = fix_hyphenation(text)
    text = remove_special_chars(text, keep_punctuation=True)
    text = normalize_whitespace(text)
    return text


if __name__ == "__main__":
    sample = "This  is  a   test.\n\n\nWith   bad   spacing.\n-\nAnd broken-\nwords."
    print(clean_text(sample))