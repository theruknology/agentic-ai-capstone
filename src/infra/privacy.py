"""Remove contact details before CV text is stored as embeddings or sent to the model provider."""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
LINK = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S+", re.IGNORECASE)
PHONE = re.compile(r"(?<![\w/])\+?\(?\d[\d\s().-]{7,}\d(?!\w)")
YEARS = re.compile(r"^\D*(?:19|20)\d{2}\s*[-.\s]+\s*(?:19|20)\d{2}\D*$")


def redact_contacts(text: str) -> str:
    text = EMAIL.sub("[email removed]", text)
    text = LINK.sub("[link removed]", text)
    # "2019 - 2023" looks like a phone number but is a date range worth keeping
    return PHONE.sub(lambda m: m[0] if YEARS.match(m[0]) else "[phone removed]", text)
