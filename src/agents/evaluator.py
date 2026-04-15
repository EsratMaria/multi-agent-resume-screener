from typing import Literal, Optional

import anthropic
from pydantic import BaseModel, Field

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
            "overall_score": {
                "type": "integer",
                "description": "Overall fit score from 0 (no fit) to 100 (perfect fit).",
                "minimum": 0,
                "maximum": 100,
            },
            "matched_skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Skills from the job description's required or nice-to-have list "
                    "that the candidate demonstrably has. Only list skills with clear "
                    "evidence in the resume."
                ),
            },
            "missing_skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Required skills from the job description that are absent from "
                    "the resume."
                ),
            },
            "experience_match": {
                "type": "boolean",
                "description": (
                    "True if the candidate's total years of relevant experience meets "
                    "or exceeds the minimum stated in the job description."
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
            "overall_score",
            "matched_skills",
            "missing_skills",
            "experience_match",
            "recommendation",
            "explanation",
        ],
    },
}

_SYSTEM_PROMPT = """\
You are a senior technical recruiter evaluating a candidate's resume against a job description.

Your job is to assess the candidate fairly and call the submit_evaluation tool with your
structured assessment. Base your evaluation on:

1. Skills match — compare the candidate's demonstrated skills against required and
   nice-to-have skills. Only mark a skill as matched if there is clear evidence in the resume.
2. Experience — does the candidate meet the minimum years of experience?
3. Overall suitability — considering both skills match and experience together.

Scoring guide:
  90-100  Exceptional match, exceeds most requirements
  70-89   Strong match, meets all or nearly all requirements
  50-69   Partial match, meets some requirements but has notable gaps
  0-49    Poor match, missing critical requirements
"""


class EvaluationResult(BaseModel):
    candidate_name: str
    overall_score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    experience_match: bool
    recommendation: Literal["strong yes", "yes", "no"]
    explanation: str
    error: Optional[str] = None


class EvaluatorError(Exception):
    pass


def _build_prompt(resume: ParsedResume, jd: ParsedJobDescription) -> str:
    """Render both models as a clear, structured prompt for Claude."""
    # Present resume as labelled sections when available, raw text as fallback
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
        max_tokens=1024,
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
        overall_score=0,
        matched_skills=[],
        missing_skills=[],
        experience_match=False,
        recommendation="no",
        explanation="",
        error=f"Failed after {_MAX_ATTEMPTS} attempts: {last_error}",
    )
