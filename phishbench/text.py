"""Text cleaning and anonymisation shared by every model.

Every model family sees exactly the same cleaned text, so differences in results
come from the model and not from preprocessing.
"""
from __future__ import annotations

import html
import re
import unicodedata

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+|\b[a-z0-9.-]+\.(?:com|net|org|info|biz|ru|cn|co\.uk|io|xyz|top)(?:/\S*)?\b")
EMAIL_RE = re.compile(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
TAG_RE = re.compile(r"<[^>]{1,500}>")
GREETING_NAME_RE = re.compile(
    r"\b(Dear|Hi|Hello|Hey|Attn:?|Attention:?)\s+(?!Customer\b|User\b|Sir\b|Madam\b|Member\b|Client\b|Team\b|All\b)"
    r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
)
WS_RE = re.compile(r"\s+")

PLACEHOLDERS = ("<URL>", "<EMAIL>", "<IP>", "<PHONE>", "<NAME>")


def strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = TAG_RE.sub(" ", text)
    return html.unescape(text)


def anonymise(text: str) -> str:
    """Replace personal data with placeholder tokens (UK GDPR data minimisation).

    URLs, email addresses and phone numbers are replaced everywhere. Personal names
    are replaced when they follow a greeting ("Dear Kevin"), which is where most
    names in email bodies appear. Names elsewhere in the text are not detected;
    this is reported as a limitation.
    """
    text = EMAIL_RE.sub(" <EMAIL> ", text)
    text = URL_RE.sub(" <URL> ", text)
    text = IP_RE.sub(" <IP> ", text)
    text = PHONE_RE.sub(" <PHONE> ", text)
    text = GREETING_NAME_RE.sub(lambda m: f"{m.group(1)} <NAME>", text)
    return text


def clean(text: object) -> str:
    """Full cleaning: HTML removal, Unicode NFKC normalisation, anonymisation, whitespace."""
    if text is None or (isinstance(text, float) and text != text):  # None or NaN
        return ""
    text = str(text)
    text = strip_html(text)
    text = unicodedata.normalize("NFKC", text)
    text = anonymise(text)
    text = WS_RE.sub(" ", text).strip()
    return text


def join_subject_body(subject: str, body: str) -> str:
    subject = subject or ""
    body = body or ""
    if subject:
        return f"Subject: {subject}\n\n{body}".strip()
    return body.strip()


def normalise_for_dedup(text: str) -> str:
    """Lower-case, alphanumeric-only form used for duplicate detection."""
    return " ".join(re.findall(r"[a-z0-9<>]+", text.lower()))
