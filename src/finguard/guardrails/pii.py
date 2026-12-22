import re

# Order matters: more specific patterns run first.
PII_PATTERNS = [
    # exactly 12 digits, not glued to other digits (so a 16-digit card is skipped)
    ("AADHAAR", re.compile(r"(?<!\d)(?<!\d[ -])\d{4}[ -]?\d{4}[ -]?\d{4}(?![ -]?\d)")),
    # 13 to 19 digits, optionally separated by single spaces or dashes
    ("CARD_NUMBER", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")),
    # "my pin is 1234", "otp: 456789", "cvv 123"
    ("SECRET", re.compile(r"\b(?:pin|otp|cvv|password|passcode)\b\s*(?:is|:|=)?\s*\S+", re.IGNORECASE)),
]


def redact(text: str) -> str:
    """Replace sensitive values with tags such as [CARD_NUMBER]."""
    for label, pattern in PII_PATTERNS:
        text = pattern.sub(f"[{label}]", text)
    return text


def contains_pii(text: str) -> bool:
    return redact(text) != text