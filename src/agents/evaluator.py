from typing import Literal, Optional

import anthropic
from pydantic import BaseModel, Field, computed_field

from src.agents.ingestion import ParsedResume
from src.agents.jd_parser import ParsedJobDescription
from src.utils.client import get_client

_MODEL = "claude-sonnet-4-6"
_MAX_ATTEMPTS = 2

# ---------------------------------------------------------------------------
# Tool definition — Claude must call this; the schema enforces all types/enums.
# ---------------------------------------------------------------------------
_TOOL_NAME = "submit_evaluation"

_EVALUATE_TOOL: dict = {
    "name": _TOOL_NAME,
    "description": (
        "Submit a structured evaluation of a candidate's resume against a job description. "
        "Call this tool once with your complete assessment."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "candidate_name": {
                "type": "string",
                "description": "Full name of the candidate as it appears in the resume.",
            },
            "skills_score": {
                "type": "integer",
                "description": (
                    "How well the candidate's skills match required and nice-to-have skills. "
                    "0 = no relevant skills; 40 = all required skills clearly present "
                    "plus most nice-to-have skills."
                ),
                "minimum": 0,
                "maximum": 40,
            },
            "experience_score": {
                "type": "integer",
                "description": (
                    "Relevance and depth of work experience for this role. "
                    "0 = no relevant experience; 30 = directly relevant experience "
                    "that clearly exceeds the role's requirements."
                ),
                "minimum": 0,
                "maximum": 30,
            },
            "seniority_score": {
                "type": "integer",
                "description": (
                    "Alignment of candidate seniority with what the role requires. "
                    "0 = serious mismatch; 20 = candidate operates exactly at the level demanded."
                ),
                "minimum": 0,
                "maximum": 20,
            },
            "domain_score": {
                "type": "integer",
                "description": (
                    "Industry or domain knowledge relevant to the company or role context. "
                    "0 = no domain knowledge; 10 = strong, directly applicable domain expertise."
                ),
                "minimum": 0,
                "maximum": 10,
            },
            "matched_skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Skills from the job description that the candidate clearly demonstrates. "
                    "Only include skills with direct, unambiguous evidence in the resume."
                ),
            },
            "partial_matches": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Skills the candidate has adjacent or transferable evidence for — "
                    "e.g. a similar framework, a related technology, or demonstrated "
                    "ability to ramp up quickly. Do not duplicate in matched_skills or missing_skills."
                ),
            },
            "missing_skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Required skills from the job description with no relevant evidence "
                    "in the resume. Only mark as missing if there is truly no adjacent "
                    "or transferable skill."
                ),
            },
            "notable_strengths": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Standout achievements, rare skills, or qualities that make this "
                    "candidate compelling — even if not explicitly required by the JD."
                ),
            },
            "flags": {
                "type": "array",
                "description": (
                    "Notable observations a recruiter should be aware of. "
                    "Leave as an empty list if nothing stands out. "
                    "Examples: career gaps, over/under qualification, domain mismatch."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "description": (
                                "Short category label, e.g. 'career_gap', "
                                "'overqualified', 'domain_mismatch', 'relocation_needed'."
                            ),
                        },
                        "detail": {
                            "type": "string",
                            "description": "One sentence explaining the flag.",
                        },
                    },
                    "required": ["type", "detail"],
                },
            },
            "years_of_experience": {
                "type": "integer",
                "description": "Estimated total years of relevant professional experience.",
                "minimum": 0,
            },
            "seniority_level": {
                "type": "string",
                "enum": ["junior", "mid", "senior", "staff"],
                "description": (
                    "'junior' — 0–2 yrs, limited independent ownership; "
                    "'mid' — 2–5 yrs, independent contributor; "
                    "'senior' — 5–10 yrs, leads projects, mentors others; "
                    "'staff' — 10+ yrs, cross-team technical leadership."
                ),
            },
            "experience_match": {
                "type": "boolean",
                "description": (
                    "True if the candidate's years_of_experience meets or exceeds "
                    "the minimum stated in the job description."
                ),
            },
            "recommendation": {
                "type": "string",
                "enum": ["strong yes", "yes", "no"],
                "description": (
                    "'strong yes' — candidate clearly exceeds the bar; "
                    "'yes' — candidate meets requirements; "
                    "'no' — significant gaps make the candidate unsuitable."
                ),
            },
            "explanation": {
                "type": "string",
                "description": (
                    "2-3 sentences summarising why the candidate received this score "
                    "and recommendation. Be specific about strengths and gaps."
                ),
            },
        },
        "required": [
            "candidate_name",
            "skills_score",
            "experience_score",
            "seniority_score",
            "domain_score",
            "matched_skills",
            "partial_matches",
            "missing_skills",
            "notable_strengths",
            "flags",
            "years_of_experience",
            "seniority_level",
            "experience_match",
            "recommendation",
            "explanation",
        ],
    },
}

_SYSTEM_PROMPT = """\
You are a senior technical recruiter evaluating a candidate's resume against a job description.

Call the submit_evaluation tool once with your complete structured assessment.

## Scoring — four independent components

- skills_score (0–40): Match of candidate skills against required and nice-to-have skills.
  40 = all required skills clearly present plus most nice-to-have skills.
- experience_score (0–30): Relevance and depth of work experience.
  30 = directly relevant experience that clearly exceeds the role's requirements.
- seniority_score (0–20): Alignment of candidate seniority with the role's expectations.
  20 = candidate operates exactly at the level the role demands.
- domain_score (0–10): Industry or domain knowledge relevant to the company or role context.
  10 = strong, directly applicable domain expertise.

## Skill classification — three buckets, every JD skill goes in exactly one

- matched_skills: Clear, direct evidence in the resume — the candidate named the technology
  and described using it in a project or role.
- partial_matches: Adjacent or transferable evidence — similar framework, related technology,
  or demonstrated ability to ramp up quickly. Use this generously: if a candidate knows
  React and the role requires Vue, that is a partial match, not missing.
  Only mark as missing if you cannot identify any adjacent or transferable skill.
- missing_skills: No relevant evidence whatsoever. Reserve for true gaps.

## Other fields

- notable_strengths: Standout achievements or qualities beyond the explicit requirements.
- flags: Observations a recruiter should know (career gaps, over/under qualification, domain
  mismatch, relocation needed, etc.). Empty list if nothing notable.
- years_of_experience: Estimated total years of relevant professional experience.
- seniority_level: junior (0–2 yrs) / mid (2–5 yrs) / senior (5–10 yrs) / staff (10+ yrs).
- experience_match: True if years_of_experience >= min_years_experience from the job description.
"""


class EvaluationFlag(BaseModel):
    type: str
    detail: str


class EvaluationResult(BaseModel):
    candidate_name: str
    skills_score: int = Field(ge=0, le=40)
    experience_score: int = Field(ge=0, le=30)
    seniority_score: int = Field(ge=0, le=20)
    domain_score: int = Field(ge=0, le=10)

    @computed_field
    @property
    def overall_score(self) -> int:
        return self.skills_score + self.experience_score + self.seniority_score + self.domain_score

    matched_skills: list[str]
    partial_matches: list[str]
    missing_skills: list[str]
    notable_strengths: list[str]
    flags: list[EvaluationFlag]
    years_of_experience: int
    seniority_level: Literal["junior", "mid", "senior", "staff"]
    experience_match: bool
    recommendation: Literal["strong yes", "yes", "no"]
    explanation: str
    error: Optional[str] = None


class EvaluatorError(Exception):
    pass


def _build_prompt(resume: ParsedResume, jd: ParsedJobDescription) -> str:
    """Render both models as a clear, structured prompt for Claude."""
    if resume.sections:
        resume_body = "\n\n".join(
            f"[{section.upper()}]\n{content}"
            for section, content in resume.sections.items()
            if content.strip()
        )
    else:
        resume_body = resume.raw_text

    required = ", ".join(jd.required_skills) if jd.required_skills else "Not specified"
    nice_to_have = ", ".join(jd.nice_to_have_skills) if jd.nice_to_have_skills else "None listed"
    responsibilities = (
        "\n".join(f"- {r}" for r in jd.responsibilities)
        if jd.responsibilities
        else "Not specified"
    )

    return f"""\
=== RESUME ===
{resume_body}

=== JOB DESCRIPTION ===
Role: {jd.role_title}
Summary: {jd.role_summary}

Responsibilities:
{responsibilities}

Required skills: {required}
Nice-to-have skills: {nice_to_have}
Minimum years of experience: {jd.min_years_experience}
"""


def _call_api(client: anthropic.Anthropic, prompt: str) -> dict:
    response = client.messages.create(
        model=_MODEL,
        max_tokens=2048,
        system=_SYSTEM_PROMPT,
        tools=[_EVALUATE_TOOL],
        tool_choice={"type": "tool", "name": _TOOL_NAME},
        messages=[{"role": "user", "content": prompt}],
    )
    for block in response.content:
        if block.type == "tool_use" and block.name == _TOOL_NAME:
            return block.input  # type: ignore[return-value]
    raise EvaluatorError("API response contained no tool_use block.")


def evaluate_candidate(
    resume: ParsedResume,
    jd: ParsedJobDescription,
    *,
    client: Optional[anthropic.Anthropic] = None,
) -> EvaluationResult:
    """
    Evaluate a candidate's resume against a job description.

    Retries once on failure. Errors are captured in EvaluationResult.error
    rather than raised so callers never need a try/except.

    Pass *client* explicitly in tests to avoid real API calls.
    """
    if client is None:
        client = get_client()

    prompt = _build_prompt(resume, jd)
    last_error: Optional[Exception] = None

    for _ in range(_MAX_ATTEMPTS):
        try:
            data = _call_api(client, prompt)
            return EvaluationResult(**data)
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    return EvaluationResult(
        candidate_name="",
        skills_score=0,
        experience_score=0,
        seniority_score=0,
        domain_score=0,
        matched_skills=[],
        partial_matches=[],
        missing_skills=[],
        notable_strengths=[],
        flags=[],
        years_of_experience=0,
        seniority_level="junior",
        experience_match=False,
        recommendation="no",
        explanation="",
        error=f"Failed after {_MAX_ATTEMPTS} attempts: {last_error}",
    )
