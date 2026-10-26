"""
Offline smoke tests — no network, no AWS. Exercise the pure logic:
projection/text building, JSON parsing, and score normalisation.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import fairness, llm  # noqa: E402
from app import text_builder as tb  # noqa: E402

SAMPLE = {
    "professional_summary": "Senior backend engineer with 8 years building payments systems.",
    "analytics": {
        "career_level": "Senior",
        "primary_industry": "Fintech",
        "total_years_of_experience": 8,
        "job_functions": ["Backend", "Platform"],
    },
    "work_experience": [
        {"job_title": "Senior Software Engineer", "technologies_used": ["Python", "AWS", "PostgreSQL"]},
        {"job_title": "Software Engineer", "technologies_used": ["Django", "Redis"]},
    ],
    "education": [{"degree": "B.Sc.", "field_of_study": "Computer Science"}],
    "certifications": [{"name": "AWS Solutions Architect"}],
    "skills": {
        "programming_languages": ["Python", "Go"],
        "cloud_platforms": ["AWS"],
        "databases": ["PostgreSQL", "Redis"],
    },
}

JOB = {
    "title": "Senior Backend Engineer",
    "description": "Build scalable payment APIs.",
    "requirements": "<ul><li>5+ years Python</li><li>AWS experience</li></ul>",
    "responsibilities": ["Design services", "Mentor engineers"],
    "skills": ["Python", "AWS", "PostgreSQL"],
}


def test_resume_skills_flatten():
    skills = tb.resume_skills(SAMPLE)
    lower = [s.lower() for s in skills]
    assert "python" in lower
    assert "postgresql" in lower
    # deduped
    assert len(skills) == len(set(lower))


def test_build_resume_text_contains_key_fields_but_not_the_name():
    analysis = {**SAMPLE, "professional_summary": "Jane Doe is a senior engineer; she led payments."}
    text = tb.build_resume_text(analysis, "Jane Doe")
    assert "Jane" not in text and "Doe" not in text and " she " not in text
    assert "Senior" in text
    assert "Python" in text
    assert "Skills:" in text


def test_build_resume_summary_bounded():
    summary = tb.build_resume_summary(SAMPLE, "Jane Doe")
    assert summary
    assert "Jane" not in summary
    assert len(summary) <= 1200


def test_job_text_normalises_html_and_lists():
    text = tb.build_job_text(JOB)
    # HTML tags from requirements are stripped
    assert "<li>" not in text
    assert "5+ years Python" in text
    assert "Design services" in text
    assert "Required skills:" in text


def test_llm_normalisers():
    assert llm._clamp_score("87") == 87
    assert llm._clamp_score(200) == 100
    assert llm._clamp_score(-5) == 0
    assert llm._clamp_score("nope") == 0
    assert llm._norm_verdict("STRONG") == "strong"
    assert llm._norm_verdict("banana") == "weak"
    assert llm._str_list(["a", "", "b", None]) == ["a", "b"]


def test_skill_lists_drop_placeholder_phrases():
    assert llm._skill_list(["Python", "None significant", "N/A", "none", "No major gaps", "AWS"]) == ["Python", "AWS"]


def test_llm_parse_json_handles_fences():
    assert llm._parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm._parse_json('prefix {"a": 2} suffix') == {"a": 2}


def test_rerank_batches_and_survives_a_failed_batch(monkeypatch):
    import asyncio

    calls: list[list[str]] = []

    async def fake_batch(job_summary, job_skills, batch):
        ids = [c["id"] for c in batch]
        calls.append(ids)
        if "c6" in ids:
            raise RuntimeError("model hiccup")
        return {i: {"fit_score": 80, "qualified": True, "verdict": "strong",
                    "matched_skills": [], "missing_skills": [], "rationale": None} for i in ids}

    monkeypatch.setattr(llm, "_rerank_batch", fake_batch)
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "rerank_batch", 5)
    cands = [{"id": f"c{i}", "name": None, "summary": "", "skills": []} for i in range(12)]
    out = asyncio.run(llm.rerank("job", [], cands))
    # 12 candidates in batches of 5 -> 3 calls; the batch holding c6 failed.
    assert sorted(len(c) for c in calls) == [2, 5, 5]
    assert "c0" in out and "c11" in out
    assert not any(f"c{i}" in out for i in range(5, 10))


# ── Scoping: one table, several unrelated banks ─────────────────────────────

IDS = ["a.pdf", "b.pdf", "resume-bank/old.docx"]
META = {
    "a.pdf": {"source": "truecopy", "owner": "user-1"},
    "b.pdf": {"source": "truecopy", "owner": "user-2"},
    "resume-bank/old.docx": {"source": "bank", "owner": ""},
}


def test_scope_mask_unscoped_sees_everything():
    from app.vectorstores.base import scope_mask

    assert scope_mask(IDS, META, None, None) == [True, True, True]


def test_scope_mask_by_source_excludes_the_other_application():
    from app.vectorstores.base import scope_mask

    assert scope_mask(IDS, META, "truecopy", None) == [True, True, False]


def test_scope_mask_by_owner_is_per_user():
    from app.vectorstores.base import scope_mask

    assert scope_mask(IDS, META, "truecopy", "user-1") == [True, False, False]


def test_scope_mask_untagged_records_match_no_scope():
    from app.vectorstores.base import scope_mask

    # Anything stored before scoping existed carries neither tag, so a scoped
    # query must not pick it up.
    assert scope_mask(["x.pdf"], {"x.pdf": {}}, "truecopy", None) == [False]
    assert scope_mask(["x.pdf"], {"x.pdf": {}}, None, "user-1") == [False]


# ── Blind, skills-based scoring ─────────────────────────────────────────────

def test_redact_strips_identity_and_protected_attributes():
    raw = (
        "Doe, Jane | jane.doe@mail.com | +1 (555) 123-4567 | linkedin.com/in/jd https://jd.dev | "
        "Age: 41 | Marital status: married | She built race-condition-free APIs, 2015 - 2020."
    )
    out = fairness.redact(raw, "Jane Doe")
    for leaked in ("Jane", "Doe", "@", "555", "https://", "41", "married", "She "):
        assert leaked not in out, leaked
    # Job-relevant content survives, including date ranges and hyphenated terms.
    assert "race-condition-free APIs" in out
    assert "2015 - 2020" in out
    assert "They built" in out or "they built" in out


def test_skill_coverage_normalises_and_knows_unknown():
    assert fairness.skill_coverage(["Python", "Node.js", "AWS", "Kafka"], ["python", "NodeJS", "aws"]) == 0.75
    assert fairness.skill_coverage([], ["Python"]) is None
    # A raw-text resume has no skill list: unknown, not 0%.
    assert fairness.skill_coverage(["Python"], []) is None


def test_rerank_prompt_is_anonymous_and_maps_aliases_back(monkeypatch):
    import asyncio

    seen = {}

    async def fake_chat(system, user, **kw):
        seen["user"] = user
        return {"results": [
            {"id": "C1", "fit_score": 90, "verdict": "strong"},
            {"id": "C2", "fit_score": 40, "verdict": "weak"},
            {"id": "resume-bank/jane-doe.pdf", "fit_score": 100},  # invented id: ignored
        ]}

    monkeypatch.setattr(llm, "_chat_json", fake_chat)
    cands = [
        {"id": "resume-bank/jane-doe.pdf", "summary": "Python", "skills": ["Python"]},
        {"id": "resume-bank/john-roe.pdf", "summary": "Java", "skills": ["Java"]},
    ]
    out = asyncio.run(llm._rerank_batch("job", ["Python"], cands))
    assert "jane" not in seen["user"] and "john" not in seen["user"]
    assert out["resume-bank/jane-doe.pdf"]["fit_score"] == 90
    assert out["resume-bank/john-roe.pdf"]["fit_score"] == 40


def test_blend_drops_missing_signals_instead_of_zeroing(monkeypatch):
    from app import matcher
    from app.config import get_settings

    s = get_settings()
    monkeypatch.setattr(s, "sim_weight", 0.25)
    monkeypatch.setattr(s, "skill_weight", 0.25)
    monkeypatch.setattr(s, "llm_weight", 0.5)
    assert matcher._blend(0.8, 1.0, 60) == 75           # 20 + 25 + 30
    assert matcher._blend(0.8, None, 60) == 67          # (20 + 30) / 0.75
    assert matcher._blend(None, 0.5, None) == 50        # coverage alone


def test_auth_fails_closed_without_a_configured_key(monkeypatch):
    import asyncio

    import pytest
    from fastapi import HTTPException

    from app.auth import require_api_key
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "api_key", "")
    with pytest.raises(HTTPException) as e:
        asyncio.run(require_api_key("anything"))
    assert e.value.status_code == 503


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
