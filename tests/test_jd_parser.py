"""
Tests for src/agents/jd_parser.py.

All tests use a mock Anthropic client so no real API calls are made.
"""
import json
from typing import Optional
from unittest.mock import MagicMock, call

import pytest

from src.agents.jd_parser import ParsedJobDescription, parse_job_description

# ---------------------------------------------------------------------------
# Fake job description — realistic structure with company intro, role summary,
# responsibilities, requirements (required + nice-to-have), team, and benefits.
# ---------------------------------------------------------------------------
SAMPLE_JD = """
About TechCorp
TechCorp is a fast-growing fintech company headquartered in Berlin, building
next-generation payment infrastructure for European SMEs. We are backed by
Tier-1 VCs and have grown from 10 to 150 employees in two years.

The Role
We are looking for a Senior Backend Engineer to join our Payments Platform team.
You will own core services that process millions of transactions daily and play
a key role in shaping the technical direction of the platform.

What you'll do
- Design and build high-throughput, fault-tolerant microservices in Python
- Own the full lifecycle of services from design through deployment and on-call
- Collaborate with product managers and frontend engineers to deliver features
- Define and uphold engineering best practices through code reviews and RFCs
- Mentor junior engineers and participate in technical hiring

What we're looking for
Required:
- 5+ years of professional software engineering experience
- Strong Python skills (FastAPI, asyncio)
- Experience designing and operating production microservices
- Solid understanding of relational databases (PostgreSQL) and caching (Redis)
- Familiarity with Docker and Kubernetes

Nice to have:
- Experience with event-driven architectures (Kafka, RabbitMQ)
- Knowledge of PCI-DSS or payment regulations
- Prior experience in fintech or payments

The Team
You'll work within a squad of 6 engineers reporting to the VP of Engineering.
We follow Scrum with two-week sprints and ship to production multiple times per week.

Benefits
- Competitive salary + equity
- 30 days PTO
- Remote-friendly (CET ± 2 h)
- Learning budget of €2 000 per year
"""

# The JSON we expect Claude to return for SAMPLE_JD
_EXPECTED_RESPONSE = {
    "role_title": "Senior Backend Engineer",
    "role_summary": (
        "Own core services processing millions of transactions daily and shape "
        "the technical direction of the Payments Platform."
    ),
    "responsibilities": [
        "Design and build high-throughput microservices in Python",
        "Own services from design through deployment and on-call",
        "Collaborate with product managers and frontend engineers",
        "Define engineering best practices and conduct code reviews",
        "Mentor junior engineers",
    ],
    "required_skills": [
        "Python",
        "FastAPI",
        "asyncio",
        "Microservices",
        "PostgreSQL",
        "Redis",
        "Docker",
        "Kubernetes",
    ],
    "nice_to_have_skills": [
        "Kafka",
        "RabbitMQ",
        "PCI-DSS",
        "Fintech domain knowledge",
    ],
    "min_years_experience": 5,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_client(response: Optional[dict] = None, *, side_effect=None) -> MagicMock:
    """
    Build a mock anthropic.Anthropic client.

    - response: dict that will be JSON-serialised as the API response text
    - side_effect: exception (or list of exceptions) to raise instead
    """
    mock_client = MagicMock()
    if side_effect is not None:
        mock_client.messages.create.side_effect = side_effect
    else:
        mock_content = MagicMock()
        mock_content.text = json.dumps(response)
        mock_message = MagicMock()
        mock_message.content = [mock_content]
        mock_client.messages.create.return_value = mock_message
    return mock_client


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------

def test_returns_parsed_jd_model():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert isinstance(result, ParsedJobDescription)


def test_no_error_on_success():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert result.error is None


def test_role_title_extracted():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert result.role_title == "Senior Backend Engineer"


def test_role_summary_extracted():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert len(result.role_summary) > 0


def test_required_skills_is_list_of_strings():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert isinstance(result.required_skills, list)
    assert all(isinstance(s, str) for s in result.required_skills)


def test_required_skills_populated():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert len(result.required_skills) > 0
    assert "Python" in result.required_skills


def test_nice_to_have_skills_is_list():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert isinstance(result.nice_to_have_skills, list)


def test_nice_to_have_populated():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert len(result.nice_to_have_skills) > 0


def test_min_years_experience_is_int():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert isinstance(result.min_years_experience, int)


def test_min_years_experience_value():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert result.min_years_experience == 5


def test_responsibilities_populated():
    client = _make_client(_EXPECTED_RESPONSE)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert isinstance(result.responsibilities, list)
    assert len(result.responsibilities) > 0


# ---------------------------------------------------------------------------
# Edge-case response handling
# ---------------------------------------------------------------------------

def test_null_min_years_defaults_to_zero():
    """Claude sometimes returns null when experience is not mentioned."""
    response = {**_EXPECTED_RESPONSE, "min_years_experience": None}
    client = _make_client(response)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert result.min_years_experience == 0


def test_markdown_fences_stripped():
    """Claude occasionally wraps its JSON in ```json ... ```."""
    raw_json = json.dumps(_EXPECTED_RESPONSE)
    mock_content = MagicMock()
    mock_content.text = f"```json\n{raw_json}\n```"
    mock_message = MagicMock()
    mock_message.content = [mock_content]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message

    result = parse_job_description(SAMPLE_JD, client=mock_client)
    assert result.error is None
    assert result.role_title == "Senior Backend Engineer"


def test_empty_nice_to_have_is_valid():
    response = {**_EXPECTED_RESPONSE, "nice_to_have_skills": []}
    client = _make_client(response)
    result = parse_job_description(SAMPLE_JD, client=client)
    assert result.nice_to_have_skills == []
    assert result.error is None


# ---------------------------------------------------------------------------
# Retry and error-state tests
# ---------------------------------------------------------------------------

def test_retries_once_on_api_error():
    """A single API failure should trigger exactly one retry (2 calls total)."""
    import anthropic as anthropic_module

    good_content = MagicMock()
    good_content.text = json.dumps(_EXPECTED_RESPONSE)
    good_message = MagicMock()
    good_message.content = [good_content]

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [
        anthropic_module.APIConnectionError(request=MagicMock()),
        good_message,
    ]

    result = parse_job_description(SAMPLE_JD, client=mock_client)
    assert mock_client.messages.create.call_count == 2
    assert result.error is None
    assert result.role_title == "Senior Backend Engineer"


def test_returns_error_state_after_two_failures():
    """Two consecutive failures should produce an error state, not raise."""
    import anthropic as anthropic_module

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = anthropic_module.APIConnectionError(
        request=MagicMock()
    )

    result = parse_job_description(SAMPLE_JD, client=mock_client)
    assert result.error is not None
    assert result.role_title == ""
    assert result.required_skills == []


def test_json_parse_error_triggers_retry():
    """If the first response is unparseable JSON, it should retry."""
    good_content = MagicMock()
    good_content.text = json.dumps(_EXPECTED_RESPONSE)
    good_message = MagicMock()
    good_message.content = [good_content]

    bad_content = MagicMock()
    bad_content.text = "Sorry, I cannot help with that."
    bad_message = MagicMock()
    bad_message.content = [bad_content]

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [bad_message, good_message]

    result = parse_job_description(SAMPLE_JD, client=mock_client)
    assert mock_client.messages.create.call_count == 2
    assert result.error is None


def test_two_bad_json_responses_yield_error_state():
    bad_content = MagicMock()
    bad_content.text = "not json at all"
    bad_message = MagicMock()
    bad_message.content = [bad_content]

    mock_client = MagicMock()
    mock_client.messages.create.return_value = bad_message

    result = parse_job_description(SAMPLE_JD, client=mock_client)
    assert result.error is not None
    assert "Failed after" in result.error
