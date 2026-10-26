"""
Blind scoring: what a model is allowed to see about a candidate.

Matching must rest on skills and experience only. Names, contact details and
protected attributes (age, gender, marital status, nationality, religion, …)
carry no signal about ability but do carry bias, so they are stripped from
every text that is embedded or shown to the LLM. The candidate's name is still
stored and returned to the caller for display — it just never reaches a model.

    redact(text, name)            — anonymise free text before a model sees it
    skill_coverage(job, resume)   — deterministic share of required skills held
"""
from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_URL_RE = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
# "Age: 34", "Marital status: married", … up to the next separator. Colon only,
# so "race-condition" or "age-old" are left alone.
_ATTR_RE = re.compile(
    r"\b(age|date of birth|d\.?o\.?b|born|gender|sex|marital status|nationality|citizenship|"
    r"religion|ethnicity|race|caste|disability|pronouns)\b\s*:\s*[^|;\n]*",
    re.IGNORECASE,
)
_GENDERED = {
    "he": "they", "she": "they", "him": "them", "his": "their", "her": "their",
    "hers": "theirs", "himself": "themselves", "herself": "themselves",
}
_GENDERED_RE = re.compile(r"\b(" + "|".join(_GENDERED) + r")\b", re.IGNORECASE)
_WS_RE = re.compile(r"[ \t]{2,}")


def redact(text: str | None, name: str | None = None) -> str:
    if not text:
        return ""
    out = _EMAIL_RE.sub(" ", text)
    out = _URL_RE.sub(" ", out)
    # 10+ digits, so date ranges like "2015 - 2020" survive.
    out = _PHONE_RE.sub(lambda m: " " if sum(c.isdigit() for c in m.group()) >= 10 else m.group(), out)
    out = _ATTR_RE.sub(" ", out)
    # Each name part on its own, so "Jane" alone and "Doe, Jane" are caught too.
    for part in (name or "").replace(",", " ").split():
        if len(part) > 1:
            out = re.sub(rf"\b{re.escape(part)}\b", "the candidate", out, flags=re.IGNORECASE)
    out = _GENDERED_RE.sub(lambda m: _GENDERED[m.group(1).lower()], out)
    return _WS_RE.sub(" ", out).strip()


def _norm(skill: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", skill.lower())


def skill_coverage(job_skills: list[str], resume_skills: list[str]) -> float | None:
    """Share (0–1) of the job's required skills present in the resume. None when
    either side has no skill list (e.g. a raw-text resume) — unknown, not zero.

    shortcut: exact match after normalising case/punctuation ("Node.js" == "nodejs"),
    so synonyms like "Postgres"/"PostgreSQL" miss; add an alias table if that bites.
    """
    wanted = {_norm(s) for s in job_skills if _norm(s)}
    have = {_norm(s) for s in resume_skills if _norm(s)}
    if not wanted or not have:
        return None
    return len(wanted & have) / len(wanted)
