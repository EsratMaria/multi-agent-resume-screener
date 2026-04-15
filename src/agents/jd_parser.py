import json
import re
from typing import Optional

import anthropic
from pydantic import BaseModel

from src.utils.client import get_client

_MODEL = "claude-haiku-4-5-20251001"
_MAX_ATTEMPTS = 2  # 1 initial attempt + 1 retry

_SYSTEM_PROMPT = """\
You are a job description parser. Job descriptions typically follow this structure:

  1. Company introduction — who the company is, what they do, their mission.
  2. Role summary — what the position is and why it exists.
  3. Responsibilities — what the candidate will do day-to-day ("You will...", "What you'll do").
  4. Candidate profile / Requirements — skills, qualifications, and experience the company
     is looking for. Often split into "Required" and "Nice to have" / "Preferred" subsections.
  5. Team or culture section — who the candidate will work with (optional).
  6. Benefits / compensation — perks, salary, location info (optional).

Extract the following information and return it as a single JSON object:

{
  "role_title": "<string>  — the job title",
  "role_summary": "<string>  — one or two sentences about the role itself (not the company intro)",
  "responsibilities": ["<string>", ...]  — key things the candidate will do; each item is a short phrase",
  "required_skills": ["<string>", ...]  — must-have skills or qualifications from the requirements section",
  "nice_to_have_skills": ["<string>", ...]  — preferred / bonus skills; empty list if none are listed",
  "min_years_experience": <int>  — minimum years of experience stated (0 if not mentioned)"
}

Rules:
- Return only the JSON object. No markdown fences, no explanation, no extra keys.
- Every field must be present even if the value is an empty list or zero.
- Pull role_summary from the role description, not from the company introduction.
- Skills should be short individual items (e.g. "Python", "stakeholder management"),
  not full sentences.
- If a skill appears under both required and nice-to-have, list it only under required.
- Ignore company intro, team descriptions, and benefits sections — they are context,
  not candidate requirements.
"""


class ParsedJobDescription(BaseModel):
    role_title: str
    role_summary: str
    responsibilities: list[str]
    required_skills: list[str]
    nice_to_have_skills: list[str]
    min_years_experience: int
    error: Optional[str] = None


class JDParserError(Exception):
    pass


def _call_api(client: anthropic.Anthropic, jd_text: str) -> str:
    message = client.messages.create(
        model=_MODEL,
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": jd_text}],
    )
    return message.content[0].text


def _parse_response(text: str) -> dict:
    """Strip optional markdown fences and parse JSON."""
    cleaned = text.strip()
    # Remove ```json ... ``` or ``` ... ``` wrappers if Claude adds them
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    data = json.loads(cleaned)
    # Normalise min_years_experience: Claude may return null or a string
    data["min_years_experience"] = int(data.get("min_years_experience") or 0)
    return data


def parse_job_description(
    jd_text: str,
    *,
    client: Optional[anthropic.Anthropic] = None,
) -> ParsedJobDescription:
    """
    Parse a raw job description string and return a ParsedJobDescription.

    Retries the API call once on any failure.  If both attempts fail, the
    error is captured in ParsedJobDescription.error rather than raised.

    Pass *client* explicitly in tests to avoid real API calls.
    """
    if client is None:
        client = get_client()

    last_error: Optional[Exception] = None

    for attempt in range(_MAX_ATTEMPTS):
        try:
            raw = _call_api(client, jd_text)
            data = _parse_response(raw)
            return ParsedJobDescription(**data)
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    return ParsedJobDescription(
        role_title="",
        role_summary="",
        responsibilities=[],
        required_skills=[],
        nice_to_have_skills=[],
        min_years_experience=0,
        error=f"Failed after {_MAX_ATTEMPTS} attempts: {last_error}",
    )
