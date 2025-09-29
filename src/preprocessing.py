import re

def clean_text(text: str) -> str:
    """Lowercase and remove special chars."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()
