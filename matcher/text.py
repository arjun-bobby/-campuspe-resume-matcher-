"""Text cleaning helpers shared by training and inference.

The public dataset has two recurring quality problems that we fix here:
1. Section headers glued to the next word ("SummaryHighly", "ExperienceAccountant").
2. Punctuation stripped by the original scraper ("andor", "accountingtaxes").
We cannot undo (2) reliably, so skill matching also runs on a "squashed"
(no-space) copy of the text - see taxonomy.find_skills.
"""
import re
import unicodedata

# Common resume section headers in the source data; we force a newline after them.
_HEADERS = [
    "Professional Summary", "Career Overview", "Executive Profile", "Professional Background",
    "Summary", "Highlights", "Experience", "Work History", "Education and Training", "Education",
    "Skills", "Accomplishments", "Certifications", "Qualifications", "Interests", "Additional Information",
]
_HEADER_RE = re.compile(r"(" + "|".join(re.escape(h) for h in _HEADERS) + r")(?=[A-Z0-9])")
# "ExperienceAccountant" style joins: a lowercase run followed by Capital+lowercase.
# We only split when the left part is >= 4 lowercase letters so "JavaScript" stays intact.
_CAMEL_RE = re.compile(r"(?<=[a-z]{4})(?=[A-Z][a-z])")


def clean_text(text) -> str:
    """Normalise unicode, unglue headers/words and collapse whitespace. Safe on None/NaN."""
    if text is None or (isinstance(text, float) and text != text):  # NaN check
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\xa0", " ").replace("\u2013", "-").replace("\u2014", "-")
    text = _HEADER_RE.sub(r"\1\n", text)
    text = _CAMEL_RE.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def squash(text: str) -> str:
    """Lowercase and drop everything except letters/digits/+/#. Used for robust matching."""
    return re.sub(r"[^a-z0-9+#]", "", text.lower())


def group_key(text: str, n: int = 400) -> str:
    """Key used to detect near-duplicate documents (same JD re-posted with tiny edits)."""
    return squash(text)[:n]
