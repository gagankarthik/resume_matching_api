"""
Pydantic request / response models.

`ResumeAnalysis` is intentionally permissive (`extra="allow"`) — it mirrors the
extraction engine's output, and we only read a handful of fields for matching,
so we never want an unexpected key to reject the payload.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# Request bounds. Every candidate in `pool` costs LLM tokens, and every text field
# is sent to OpenAI, so unbounded inputs are a cost/DoS lever for any key holder.
_ID = 512
_NAME = 200
_TAG = 100
_TEXT = 50_000

# ── Structured resume (subset of the extraction engine output) ──────────────

class ResumeAnalysis(BaseModel):
    model_config = ConfigDict(extra="allow")

    professional_summary: str | None = None
    objective: str | None = None
    work_experience: list[dict[str, Any]] = Field(default_factory=list)
    education: list[dict[str, Any]] = Field(default_factory=list)
    skills: dict[str, Any] | None = None
    certifications: list[dict[str, Any]] = Field(default_factory=list)
    projects: list[dict[str, Any]] = Field(default_factory=list)
    analytics: dict[str, Any] | None = None


# ── Job description ─────────────────────────────────────────────────────────

class JobInput(BaseModel):
    """A job to match against. Supply structured fields, a free-text blob, or
    both — whatever is available. `requirements`/`responsibilities` accept a
    string (rich-text/HTML or plain) or a list of strings."""
    model_config = ConfigDict(extra="allow")

    title: str | None = None
    description: str | None = None
    requirements: str | list[str] | None = None
    responsibilities: str | list[str] | None = None
    skills: list[str] | None = None
    location: str | None = None
    employment_type: str | None = None
    seniority: str | None = None


# ── /embed ──────────────────────────────────────────────────────────────────

class EmbedRequest(BaseModel):
    resume_id: str = Field(..., min_length=1, max_length=_ID, description="Stable unique id for this resume (S3 key, application id, …)")
    candidate_name: str | None = Field(None, max_length=_NAME)
    analysis: ResumeAnalysis | None = Field(None, description="Structured resume; provide this OR `text`")
    text: str | None = Field(None, max_length=_TEXT, description="Raw resume text, if no structured analysis is available")
    source: str | None = Field(None, max_length=_TAG, description="Which application stored this: 'application' | 'bank' | 'truecopy' | …")
    owner: str | None = Field(None, max_length=_NAME, description="Who stored it (e.g. a user id). Scopes /match to one person's uploads.")


class EmbedResponse(BaseModel):
    success: bool = True
    resume_id: str
    dim: int
    stored: bool
    skipped: bool = Field(False, description="True if it was already indexed and skipped (idempotent ingest)")


# ── /vectors/exists (batch) ──────────────────────────────────────────────────

class ExistsRequest(BaseModel):
    resume_ids: list[str] = Field(..., max_length=1000, description="Resume ids to check (ids may contain slashes, hence a POST body)")


class ExistsResponse(BaseModel):
    indexed: dict[str, bool]


# ── /match ──────────────────────────────────────────────────────────────────

class MatchRequest(BaseModel):
    # Provide EITHER a structured `job` (app-to-app integration) OR a raw pasted
    # `job_text` (copy-paste). If both are given, structured fields win and the
    # text fills the gaps.
    job: JobInput | None = None
    job_text: str | None = Field(None, max_length=_TEXT, description="Raw pasted job description; structured with an LLM pass")
    top_k: int | None = Field(None, ge=1, le=50, description="How many ranked candidates to return (defaults to server config)")
    pool: int | None = Field(None, ge=1, le=100, description="How many nearest neighbours to shortlist before re-ranking")
    # Scoping. One table can hold several unrelated banks; these say which one
    # this job is being matched against. Both unset = the whole store.
    source: str | None = Field(None, max_length=_TAG, description="Only rank resumes stored with this source tag")
    owner: str | None = Field(None, max_length=_NAME, description="Only rank resumes stored with this owner")


class Candidate(BaseModel):
    resume_id: str
    candidate_name: str | None = None
    fit_score: int = Field(..., description="0–100 blended score (similarity + skill coverage + LLM judgment)")
    similarity: float = Field(..., description="Raw cosine similarity, 0–1")
    skill_coverage: float | None = Field(None, description="Share of the job's listed skills the resume holds, 0–1")
    qualified: bool
    verdict: str = Field(..., description="strong | possible | weak")
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    rationale: str | None = None


class MatchResponse(BaseModel):
    success: bool = True
    count: int
    candidates: list[Candidate]


# ── /score (single resume vs a job) ─────────────────────────────────────────

class ScoreRequest(BaseModel):
    job: JobInput | None = None
    job_text: str | None = Field(None, max_length=_TEXT, description="Raw pasted job description (alternative to structured `job`)")
    resume_id: str | None = Field(None, max_length=_ID, description="Use a stored resume by id …")
    analysis: ResumeAnalysis | None = Field(None, description="… or pass the structured resume inline")
    text: str | None = Field(None, max_length=_TEXT, description="… or raw resume text")
    candidate_name: str | None = Field(None, max_length=_NAME)


class ScoreResponse(BaseModel):
    success: bool = True
    resume_id: str | None = None
    candidate_name: str | None = None
    fit_score: int
    skill_coverage: float | None = Field(None, description="Share of the job's listed skills the resume holds, 0–1")
    qualified: bool
    verdict: str
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    rationale: str | None = None
