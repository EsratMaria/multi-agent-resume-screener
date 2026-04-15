"""
Tests for src/agents/evaluator.py.

The integration test chains real ingestion (sample_cv.txt) into a mocked
evaluation so no real API calls are made.
"""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.agents.evaluator import EvaluationResult, evaluate_candidate
from src.agents.ingestion import ParsedResume, parse_resume
from src.agents.jd_parser import ParsedJobDescription

SAMPLE_CV = Path(__file__).parent.parent / "data" / "sample_resumes" / "sample_cv.txt"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# A job description that is a good match for Alex Morgan in sample_cv.txt.
SAMPLE_JD = ParsedJobDescription(
    role_title="Senior Backend Engineer",
    role_summary=(
        "Own core services processing millions of transactions daily and shape "
        "the technical direction of the Payments Platform."
    ),
    responsibilities=[
        "Design and build high-throughput microservices in Python",
        "Own services from design through deployment and on-call",
        "Mentor junior engineers",
    ],
    required_skills=["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"],
    nice_to_have_skills=["Go", "Redis", "Kafka"],
    min_years_experience=5,
)

# Realistic tool-use response the mock will return.
_MOCK_TOOL_INPUT = {
    "candidate_name": "Alex Morgan",
    "overall_score": 88,
    "matched_skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes", "Redis", "Go"],
    "missing_skills": ["Kafka"],
    "experience_match": True,
    "recommendation": "strong yes",
    "explanation": (
        "Alex Morgan has direct experience with every required skill and several "
        "nice-to-have skills. With 5+ years of experience and a track record of "
        "delivering at scale, they are a strong fit for this role."
    ),
}


def _make_eval_client(tool_input: dict) -> MagicMock:
    """Return a mock Anthropic client that yields a tool_use block."""
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.name = "submit_evaluation"
    tool_block.input = tool_input

    mock_response = MagicMock()
    mock_response.content = [tool_block]

    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response
    return mock_client


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------

def test_returns_evaluation_result_model():
    resume = ParsedResume(
        file_name="test.txt",
        raw_text="Jane Doe\nPython developer",
        sections={"contact": "Jane Doe"},
        char_count=20,
    )
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)
    assert isinstance(result, EvaluationResult)


def test_no_error_on_success():
    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)
    assert result.error is None


def test_candidate_name():
    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)
    assert result.candidate_name == "Alex Morgan"


def test_overall_score_is_int_in_range():
    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)
    assert isinstance(result.overall_score, int)
    assert 0 <= result.overall_score <= 100


def test_matched_skills_is_list_of_strings():
    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)
    assert isinstance(result.matched_skills, list)
    assert all(isinstance(s, str) for s in result.matched_skills)


def test_missing_skills_is_list_of_strings():
    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)
    assert isinstance(result.missing_skills, list)
    assert all(isinstance(s, str) for s in result.missing_skills)


def test_experience_match_is_bool():
    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)
    assert isinstance(result.experience_match, bool)


def test_recommendation_is_valid_enum():
    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)
    assert result.recommendation in ("strong yes", "yes", "no")


def test_explanation_is_non_empty_string():
    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)
    assert isinstance(result.explanation, str)
    assert len(result.explanation) > 0


# ---------------------------------------------------------------------------
# Enum / validation edge cases
# ---------------------------------------------------------------------------

def test_pydantic_rejects_invalid_recommendation():
    """EvaluationResult must not accept a recommendation outside the enum."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        EvaluationResult(
            candidate_name="X",
            overall_score=50,
            matched_skills=[],
            missing_skills=[],
            experience_match=True,
            recommendation="maybe",   # invalid
            explanation="test",
        )


def test_pydantic_rejects_score_above_100():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        EvaluationResult(
            candidate_name="X",
            overall_score=101,
            matched_skills=[],
            missing_skills=[],
            experience_match=True,
            recommendation="yes",
            explanation="test",
        )


def test_pydantic_rejects_score_below_zero():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        EvaluationResult(
            candidate_name="X",
            overall_score=-1,
            matched_skills=[],
            missing_skills=[],
            experience_match=True,
            recommendation="yes",
            explanation="test",
        )


# ---------------------------------------------------------------------------
# Retry and error-state tests
# ---------------------------------------------------------------------------

def test_retries_once_on_api_error():
    """A single API failure should trigger one retry (2 total calls)."""
    good_client = _make_eval_client(_MOCK_TOOL_INPUT)

    # First call raises, second succeeds
    good_response = good_client.messages.create.return_value
    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [
        anthropic_connection_error(),
        good_response,
    ]

    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    result = evaluate_candidate(resume, SAMPLE_JD, client=mock_client)
    assert mock_client.messages.create.call_count == 2
    assert result.error is None


def test_returns_error_state_after_two_failures():
    mock_client = MagicMock()
    mock_client.messages.create.side_effect = anthropic_connection_error()

    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    result = evaluate_candidate(resume, SAMPLE_JD, client=mock_client)
    assert result.error is not None
    assert result.candidate_name == ""
    assert result.overall_score == 0
    assert result.recommendation == "no"


def test_missing_tool_use_block_triggers_retry():
    """If the response has no tool_use block, it should retry."""
    # First response has no tool_use block; second is good.
    bad_block = MagicMock()
    bad_block.type = "text"   # not tool_use
    bad_response = MagicMock()
    bad_response.content = [bad_block]

    good_block = MagicMock()
    good_block.type = "tool_use"
    good_block.name = "submit_evaluation"
    good_block.input = _MOCK_TOOL_INPUT
    good_response = MagicMock()
    good_response.content = [good_block]

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [bad_response, good_response]

    resume = ParsedResume(
        file_name="test.txt", raw_text="Jane Doe", sections={}, char_count=8
    )
    result = evaluate_candidate(resume, SAMPLE_JD, client=mock_client)
    assert mock_client.messages.create.call_count == 2
    assert result.error is None


# ---------------------------------------------------------------------------
# Integration test: real ingestion → mocked evaluation
# ---------------------------------------------------------------------------

def test_ingestion_to_evaluation_pipeline():
    """
    Chains the real ingestion agent (reads sample_cv.txt from disk) with a
    mocked evaluation call. Verifies that data flows correctly between the
    two agents.
    """
    # Step 1 — real ingestion (file I/O only, no API call)
    resume = parse_resume(SAMPLE_CV)
    assert resume.error is None, f"Ingestion failed: {resume.error}"
    assert resume.char_count > 0

    # Step 2 — mocked evaluation
    client = _make_eval_client(_MOCK_TOOL_INPUT)
    result = evaluate_candidate(resume, SAMPLE_JD, client=client)

    assert result.error is None
    assert result.candidate_name == "Alex Morgan"
    assert result.overall_score == 88
    assert result.experience_match is True
    assert result.recommendation == "strong yes"
    assert "Python" in result.matched_skills


def test_pipeline_prompt_includes_resume_content():
    """The API call should receive a prompt that contains the resume text."""
    resume = parse_resume(SAMPLE_CV)
    client = _make_eval_client(_MOCK_TOOL_INPUT)

    evaluate_candidate(resume, SAMPLE_JD, client=client)

    call_kwargs = client.messages.create.call_args
    user_message = call_kwargs[1]["messages"][0]["content"]
    assert "Alex Morgan" in user_message
    assert "Senior Backend Engineer" in user_message


def test_pipeline_tool_choice_is_forced():
    """tool_choice must force the submit_evaluation tool, not leave it optional."""
    resume = parse_resume(SAMPLE_CV)
    client = _make_eval_client(_MOCK_TOOL_INPUT)

    evaluate_candidate(resume, SAMPLE_JD, client=client)

    call_kwargs = client.messages.create.call_args[1]
    assert call_kwargs["tool_choice"] == {"type": "tool", "name": "submit_evaluation"}


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def anthropic_connection_error():
    import anthropic as anthropic_module
    return anthropic_module.APIConnectionError(request=MagicMock())
