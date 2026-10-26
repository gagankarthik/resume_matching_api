"""
Orchestration: turn requests into store reads/writes + embedding + LLM calls.

    embed_and_store         — /embed
    embed_and_store_analysis— /ingest (after parsing)
    match_job               — /match  (job -> ranked candidates)
    score_one               — /score  (one resume vs a job)
    delete_resume           — DELETE /vectors/{id}
"""
from __future__ import annotations

import logging

from app import embedding, llm
from app import text_builder as tb
from app.config import get_settings
from app.fairness import redact, skill_coverage
from app.models import (
    Candidate,
    EmbedRequest,
    EmbedResponse,
    JobInput,
    ScoreRequest,
    ScoreResponse,
)
from app.vectorstores import StoredResume, get_store

logger = logging.getLogger("matching.matcher")


# ── writes ──────────────────────────────────────────────────────────────────

async def embed_and_store(req: EmbedRequest) -> EmbedResponse:
    if req.analysis is not None:
        analysis = req.analysis.model_dump()
        return await embed_and_store_analysis(
            resume_id=req.resume_id,
            candidate_name=req.candidate_name,
            analysis=analysis,
            source=req.source or "application",
            owner=req.owner,
        )

    # Raw-text path: embed the anonymised text, keep a truncated summary.
    text = redact((req.text or "").strip(), req.candidate_name)
    vector = await embedding.embed_text(text)
    store = get_store()
    await store.upsert(
        StoredResume(
            resume_id=req.resume_id,
            vector=vector,
            candidate_name=req.candidate_name,
            summary=text[:1200],
            skills=[],
            source=req.source or "text",
            owner=req.owner,
        )
    )
    return EmbedResponse(resume_id=req.resume_id, dim=len(vector), stored=True)


async def embed_and_store_analysis(
    *,
    resume_id: str,
    candidate_name: str | None,
    analysis: dict,
    source: str | None,
    owner: str | None = None,
) -> EmbedResponse:
    text = tb.build_resume_text(analysis, candidate_name)
    summary = tb.build_resume_summary(analysis, candidate_name)
    skills = tb.resume_skills(analysis)
    vector = await embedding.embed_text(text)

    store = get_store()
    await store.upsert(
        StoredResume(
            resume_id=resume_id,
            vector=vector,
            candidate_name=candidate_name,
            summary=summary,
            skills=skills,
            source=source,
            owner=owner,
        )
    )
    return EmbedResponse(resume_id=resume_id, dim=len(vector), stored=True)


async def delete_resume(resume_id: str) -> bool:
    return await get_store().delete(resume_id)


async def already_indexed(resume_id: str) -> bool:
    return await get_store().exists(resume_id)


async def which_indexed(resume_ids: list[str]) -> dict[str, bool]:
    return await get_store().exists_many(resume_ids)


# ── job resolution (two input types) ────────────────────────────────────────

async def _resolve_job(job: JobInput | None, raw_text: str | None) -> dict:
    """Accept either a structured job (integration) or a raw pasted JD blob
    (copy-paste). For pasted text we run one gpt-4.1-mini pass to structure it;
    any explicit structured fields win and the text fills the gaps."""
    job_dict = job.model_dump() if job is not None else {}
    if raw_text and raw_text.strip():
        parsed = await llm.parse_job(raw_text)
        for key, val in parsed.items():
            if not job_dict.get(key):
                job_dict[key] = val
        if not job_dict.get("description"):
            job_dict["description"] = raw_text.strip()
    return job_dict


def _blend(similarity: float | None, coverage: float | None, llm_score: int | None) -> int:
    """Weighted mean of the signals that are present, 0–100. A missing signal
    drops out rather than counting as zero, so nobody is penalised for an LLM
    hiccup or a job that lists no skills."""
    s = get_settings()
    parts = [
        (s.sim_weight, None if similarity is None else similarity * 100),
        (s.skill_weight, None if coverage is None else coverage * 100),
        (s.llm_weight, llm_score),
    ]
    used = [(w, v) for w, v in parts if v is not None and w > 0]
    total = sum(w for w, _ in used)
    if not total:
        return 0
    return int(round(max(0.0, min(100.0, sum(w * v for w, v in used) / total))))


# ── match: job -> ranked candidates ─────────────────────────────────────────

async def match_job(
    job: JobInput | None,
    raw_text: str | None = None,
    *,
    top_k: int | None = None,
    pool: int | None = None,
    source: str | None = None,
    owner: str | None = None,
) -> list[Candidate]:
    settings = get_settings()
    top_k = top_k or settings.rerank_top
    pool = pool or settings.candidate_pool

    job_dict = await _resolve_job(job, raw_text)
    job_text = tb.build_job_text(job_dict)
    job_summary = tb.build_job_summary(job_dict)
    job_skill_list = tb.job_skills(job_dict)

    # 1. Shortlist by semantic similarity, within the caller's scope.
    job_vec = await embedding.embed_text(job_text)
    hits = await get_store().query(job_vec, pool, source=source, owner=owner)
    if not hits:
        return []

    # 2. LLM re-rank the shortlist.
    # Redact here too: rows stored before blind scoring still carry the name.
    cand_payload = [
        {"id": h.resume_id, "summary": redact(h.summary, h.candidate_name), "skills": h.skills}
        for h in hits
    ]
    verdicts = await llm.rerank(job_summary, job_skill_list, cand_payload)

    # 3. Blend similarity + LLM judgment, then rank.
    candidates: list[Candidate] = []
    for h in hits:
        v = verdicts.get(h.resume_id)
        coverage = skill_coverage(job_skill_list, h.skills)
        cov = None if coverage is None else round(coverage, 4)
        if v is None:
            # LLM dropped this id — fall back to similarity + skill coverage.
            fit = _blend(h.similarity, coverage, None)
            candidates.append(
                Candidate(
                    resume_id=h.resume_id,
                    candidate_name=h.candidate_name,
                    fit_score=fit,
                    similarity=round(h.similarity, 4),
                    skill_coverage=cov,
                    qualified=fit >= 60,
                    verdict="possible" if fit >= 60 else "weak",
                    matched_skills=[],
                    missing_skills=[],
                    rationale=None,
                )
            )
            continue
        candidates.append(
            Candidate(
                resume_id=h.resume_id,
                candidate_name=h.candidate_name,
                fit_score=_blend(h.similarity, coverage, v["fit_score"]),
                similarity=round(h.similarity, 4),
                skill_coverage=cov,
                qualified=v["qualified"],
                verdict=v["verdict"],
                matched_skills=v["matched_skills"],
                missing_skills=v["missing_skills"],
                rationale=v["rationale"],
            )
        )

    # Ties break on resume_id, never on store/insertion order.
    candidates.sort(key=lambda c: (-c.fit_score, c.resume_id))
    return candidates[:top_k]


# ── score: one resume vs a job ──────────────────────────────────────────────

async def score_one(req: ScoreRequest) -> ScoreResponse:
    job_dict = await _resolve_job(req.job, req.job_text)
    job_summary = tb.build_job_summary(job_dict)
    job_skill_list = tb.job_skills(job_dict)

    resume_summary: str
    resume_skills: list[str]
    candidate_name = req.candidate_name
    resume_id = req.resume_id

    if req.analysis is not None:
        analysis = req.analysis.model_dump()
        resume_summary = tb.build_resume_summary(analysis, candidate_name)
        resume_skills = tb.resume_skills(analysis)
    elif req.text and req.text.strip():
        resume_summary = redact(req.text.strip(), candidate_name)[:1500]
        resume_skills = []
    elif req.resume_id:
        stored = await get_store().get(req.resume_id)
        if stored is None:
            raise LookupError(f"Resume '{req.resume_id}' not found in the store.")
        candidate_name = candidate_name or stored.candidate_name
        resume_summary = redact(stored.summary, candidate_name)
        resume_skills = stored.skills
    else:  # guarded in the route, but be explicit
        raise ValueError("Provide resume_id, analysis, or text.")

    verdict = await llm.score_one(job_summary, job_skill_list, resume_summary, resume_skills)
    coverage = skill_coverage(job_skill_list, resume_skills)
    return ScoreResponse(
        resume_id=resume_id,
        candidate_name=candidate_name,
        fit_score=_blend(None, coverage, verdict["fit_score"]),
        skill_coverage=None if coverage is None else round(coverage, 4),
        qualified=verdict["qualified"],
        verdict=verdict["verdict"],
        matched_skills=verdict["matched_skills"],
        missing_skills=verdict["missing_skills"],
        rationale=verdict["rationale"],
    )
