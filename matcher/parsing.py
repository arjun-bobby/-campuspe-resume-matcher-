"""Rule-based information extraction from resumes and job descriptions.

These parsers produce *features*; the final decision is made by the ML model.
Every extractor returns None when the information is absent, so downstream code
can tell "not stated" (unknown) apart from "stated and insufficient" (mismatch).
"""
import re
from datetime import date

from .taxonomy import find_skills

CURRENT_YEAR = date.today().year

# ---------------------------------------------------------------- experience
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_END_NOW = r"(?:current|present|now|today|till date|date)"
# A date is "MM/YYYY", "Month YYYY" or bare "YYYY".
_DATE = r"(?:(\d{1,2})/((?:19|20)\d{2})|([A-Za-z]{3,9})\.?,? ((?:19|20)\d{2})|((?:19|20)\d{2}))"
_RANGE_RE = re.compile(_DATE + r"\s*(?:-|to|until|–)\s*(?:" + _DATE + r"|(" + _END_NOW + r"))", re.I)
_DEGREE_WORDS = re.compile(r"bachelor|master|degree|diploma|university|college|school|b\.?s\.?c?|m\.?b\.?a|ph\.?d", re.I)
# Explicit claims like "over 12 years of experience" / "19 years in the IT industry"
_CLAIM_RE = re.compile(r"(?<!\d)(\d{1,2})\s*\+?\s*(?:years|yrs)(?:'|’)?\s*(?:of\s+)?(?:\w+\s+){0,4}?(?:experience|in the)", re.I)
_WORD_NUMS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20}


def _to_month_index(groups):
    """Convert one _DATE match (5 groups) into an absolute month index, or None."""
    mm, y1, mon, y2, y3 = groups
    if y1:
        month = int(mm) if 1 <= int(mm) <= 12 else 1
        return int(y1) * 12 + month - 1
    if y2:
        month = _MONTHS.get(mon[:3].lower())
        if month is None:  # e.g. "Summer 2015" - keep the year, assume January
            month = 1
        return int(y2) * 12 + month - 1
    if y3:
        return int(y3) * 12
    return None


def resume_years_experience(text: str):
    """Estimate total years of work experience.

    1. Collect every date range (ignoring lines that look like education),
       merge overlapping intervals and sum them -> years from history.
    2. Fall back to explicit claims ("over 12 years of experience").
    Returns (years or None, source) where source in {"dates", "claim", None}.
    """
    now = CURRENT_YEAR * 12 + date.today().month - 1
    # "Current"/"Present" is resolved to the latest year written anywhere in the resume,
    # not today's date: the public resumes are years old, and resolving "Current" to
    # 2026 inflated experience by up to a decade (found during EDA).
    years_seen = [int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", text) if int(y) <= CURRENT_YEAR]
    doc_now = min(now, max(years_seen) * 12 + 11) if years_seen else now
    intervals = []
    for line in text.splitlines():
        if _DEGREE_WORDS.search(line) and len(line) < 200:
            continue  # "B.S. Accounting 2005 - 2009" is not work experience
        for m in _RANGE_RE.finditer(line):
            g = m.groups()
            start = _to_month_index(g[0:5])
            end = doc_now if g[10] else _to_month_index(g[5:10])
            if start is None or end is None or end < start:
                continue
            end = min(end, now)
            if end - start > 45 * 12:
                continue
            intervals.append((start, end + 1))
    years_from_dates = None
    if intervals:
        intervals.sort()
        total, (cs, ce) = 0, intervals[0]
        for s, e in intervals[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                total += ce - cs
                cs, ce = s, e
        total += ce - cs
        years_from_dates = round(total / 12, 1)

    claims = [int(n) for n in _CLAIM_RE.findall(text) if 0 < int(n) <= 45]
    low = text.lower()
    for w, n in _WORD_NUMS.items():
        if re.search(rf"\b{w}\b\s*(?:\(\d+\)\s*)?\+?\s*years", low):
            claims.append(n)
    years_from_claim = max(claims) if claims else None

    if years_from_dates is not None and years_from_claim is not None:
        # Trust the larger one: date parsing misses undated jobs, claims are usually honest totals.
        return max(years_from_dates, years_from_claim), "dates+claim"
    if years_from_dates is not None:
        return years_from_dates, "dates"
    if years_from_claim is not None:
        return float(years_from_claim), "claim"
    return None, None


_JD_YEARS_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*\+?\s*(?:-|to|–)?\s*(\d{1,2})?\s*\+?\s*(?:years|yrs|year)(?:'|’)?", re.I)


def jd_required_years(text: str):
    """Minimum years of experience the JD asks for, or None if not stated.

    Takes the largest lower bound that sits next to the word "experience" (or
    "minimum"/"at least"), so "growth of 300% in the last 3 years" is ignored.
    """
    found = []
    for m in _JD_YEARS_RE.finditer(text):
        window = text[max(0, m.start() - 40): m.end() + 60].lower()
        if "experience" in window or "minimum" in window or "at least" in window:
            lo = int(m.group(1))
            if lo <= 20:
                found.append(lo)
    return max(found) if found else None


# ---------------------------------------------------------------- education
# Level scale: 1 high school, 2 associate/diploma, 3 bachelor, 4 master/MBA, 5 doctorate
_DEGREE_PATTERNS = [
    (5, r"ph\.?\s?d|doctorate|doctoral"),
    # NB: bare "MS"/"BA" are NOT degrees on their own ("MS Excel", "BA" = business analyst),
    # so they only count when followed by "in"/"degree"/"of" or written with dots.
    (4, r"master(?:'s|s|’s)\b|master (?:of|degree|in)\b|m\.s\.|\bms (?:in|degree|of)\b|m\.?sc\b|m\.?\s?tech\b|\bmba\b|m\.b\.a|m\.?\s?eng\b|post\s?graduate|\bmca\b"),
    (3, r"bachelor'?s?\b|b\.s\.|\bbs (?:in|degree|of)\b|b\.?sc\b|b\.a\.|\bba (?:in|degree|of)\b|b\.?\s?tech\b|b\.e\.|\bbe (?:in|degree)\b|\bbba\b|b\.?com\b|undergraduate degree|4.year degree|college degree|university degree|bs/ba|ba/bs|\bbca\b"),
    (2, r"associate'?s? degree|associate of|diploma|a\.a\.s|certificate program"),
    (1, r"high school|ged|secondary school|12th|hsc"),
]
_DEGREE_RES = [(lvl, re.compile(r"(?<![a-z])(?:" + p + r")", re.I)) for lvl, p in _DEGREE_PATTERNS]
DEGREE_NAMES = {None: "not stated", 1: "high school", 2: "associate/diploma", 3: "bachelor's",
                4: "master's", 5: "doctorate"}


def resume_degree_level(text: str):
    """Highest education level mentioned in the resume, or None."""
    for lvl, rx in _DEGREE_RES:  # ordered high -> low
        if rx.search(text):
            return lvl
    return None


def jd_degree_level(text: str):
    """Lowest degree level the JD *requires*, or None if no degree is mentioned.

    "Bachelor's required, Master's preferred" -> 3. We take the minimum level
    mentioned because higher levels are usually listed as preferences.
    """
    levels = [lvl for lvl, rx in _DEGREE_RES if rx.search(text)]
    return min(levels) if levels else None


# ---------------------------------------------------------------- requirements
_PREF_RE = re.compile(r"prefer|nice to have|nice-to-have|bonus|a plus|is a plus|desired|desirable|good to have|ideally|advantage", re.I)
_MAND_RE = re.compile(r"must|required|requirement|mandatory|minimum|at least|essential|need to have|you have|qualifications|proficien|strong|experience (?:with|in)", re.I)
_PREF_HEADER = re.compile(r"^\W*(preferred|nice to have|bonus|desired|good to have|pluses)\b", re.I)
_MAND_HEADER = re.compile(r"^\W*(requirements?|required|qualifications?|must have|basic qualifications|minimum qualifications|what you (?:bring|need|have)|skills required|top \d+ skills)\b", re.I)


def split_sentences(text: str):
    """Split a JD into short units (lines, bullets, sentences)."""
    parts = re.split(r"\n|•|·|\u25cf|;|(?<=[a-z0-9\)])\.\s+(?=[A-Z])", text)
    return [p.strip(" -*\t") for p in parts if p and p.strip(" -*\t")]


def jd_requirements(text: str):
    """Split JD skills into mandatory and preferred sets.

    A skill is *preferred* if every sentence mentioning it is in a preferred
    section or contains a preference cue ("preferred", "a plus", ...).
    Everything else that the JD mentions counts as *mandatory*: when JDs do not
    label requirements we assume mentioned skills are expected (conservative).
    Returns (mandatory_skills, preferred_skills, n_explicit_mandatory_sentences).
    """
    mand, pref = set(), set()
    section = None
    explicit = 0
    for sent in split_sentences(text):
        if _PREF_HEADER.search(sent):
            section = "pref"
        elif _MAND_HEADER.search(sent):
            section = "mand"
        skills = find_skills(sent)
        if not skills:
            continue
        is_pref = bool(_PREF_RE.search(sent)) or (section == "pref" and not _MAND_RE.search(sent))
        if is_pref:
            pref |= skills
        else:
            mand |= skills
            if section == "mand" or _MAND_RE.search(sent):
                explicit += 1
    pref -= mand  # a skill that is mandatory anywhere is mandatory
    return mand, pref, explicit


def jd_title(text: str) -> str:
    """Best-effort job title: an explicit 'Job Title:/Role:' field, else the first short line."""
    m = re.search(r"(?:job title|title|role|position)\s*:\s*([^\n:]{3,60}?)(?=\s*(?:location|duration|status|$|\n))", text, re.I)
    if m:
        return m.group(1).strip()
    for line in text.splitlines():
        if 3 <= len(line.strip()) <= 80:
            return line.strip()
    return text[:80]
