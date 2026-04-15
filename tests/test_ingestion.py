import textwrap
from pathlib import Path

import pytest

from src.agents.ingestion import ParsedResume, parse_resume


SAMPLE_CV = Path(__file__).parent.parent / "data" / "sample_resumes" / "sample_cv.txt"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_resume_file(tmp_path: Path, content: str, name: str = "resume.txt") -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(content), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------

def test_returns_parsed_resume_model(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe
        jane@example.com

        EXPERIENCE
        Engineer at Acme Corp 2020-2024

        EDUCATION
        B.S. Computer Science, MIT 2020
    """)
    result = parse_resume(f)
    assert isinstance(result, ParsedResume)


def test_file_name_is_set(tmp_path):
    f = make_resume_file(tmp_path, "Jane Doe\njane@example.com\n", name="jane_doe.txt")
    result = parse_resume(f)
    assert result.file_name == "jane_doe.txt"


def test_raw_text_is_populated(tmp_path):
    f = make_resume_file(tmp_path, "Jane Doe\njane@example.com\n")
    result = parse_resume(f)
    assert len(result.raw_text) > 0


def test_char_count_matches_raw_text(tmp_path):
    f = make_resume_file(tmp_path, "Jane Doe\njane@example.com\n")
    result = parse_resume(f)
    assert result.char_count == len(result.raw_text)


def test_no_error_on_valid_file(tmp_path):
    f = make_resume_file(tmp_path, "Jane Doe\n\nEXPERIENCE\nEngineer at Acme\n")
    result = parse_resume(f)
    assert result.error is None


# ---------------------------------------------------------------------------
# Section detection tests
# ---------------------------------------------------------------------------

def test_contact_preamble_captured(tmp_path):
    """Text before the first heading ends up in the contact section."""
    f = make_resume_file(tmp_path, """
        Jane Doe
        jane@example.com | 555-1234

        EXPERIENCE
        Engineer at Acme Corp
    """)
    result = parse_resume(f)
    assert "contact" in result.sections
    assert "Jane Doe" in result.sections["contact"]


def test_all_caps_headings_detected(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe

        EXPERIENCE
        Engineer at Acme

        EDUCATION
        B.S. MIT
    """)
    result = parse_resume(f)
    assert "experience" in result.sections
    assert "education" in result.sections


def test_title_case_headings_detected(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe

        Experience
        Engineer at Acme

        Education
        B.S. MIT
    """)
    result = parse_resume(f)
    assert "experience" in result.sections
    assert "education" in result.sections


def test_professional_experience_heading(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe

        PROFESSIONAL EXPERIENCE
        Senior Engineer at BigCo
    """)
    result = parse_resume(f)
    assert "experience" in result.sections
    assert "Senior Engineer" in result.sections["experience"]


def test_professional_summary_heading(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe

        PROFESSIONAL SUMMARY
        A driven engineer with 10 years experience.

        EXPERIENCE
        Engineer at Acme
    """)
    result = parse_resume(f)
    assert "summary" in result.sections
    assert "driven engineer" in result.sections["summary"]


def test_objective_heading(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe

        Objective
        Seeking a senior role in a fast-paced environment.

        Experience
        Engineer at Acme
    """)
    result = parse_resume(f)
    assert "summary" in result.sections


def test_about_me_heading(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe

        ABOUT ME
        Passionate software engineer.

        EXPERIENCE
        Engineer at Acme
    """)
    result = parse_resume(f)
    assert "summary" in result.sections


def test_awards_and_honors_heading(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe

        EXPERIENCE
        Engineer at Acme

        AWARDS & HONORS
        Dean's List 2019
    """)
    result = parse_resume(f)
    assert "awards" in result.sections
    assert "Dean's List" in result.sections["awards"]


def test_certifications_heading(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe

        CERTIFICATIONS
        AWS Certified Solutions Architect
    """)
    result = parse_resume(f)
    assert "certifications" in result.sections


def test_heading_with_trailing_colon(tmp_path):
    """Headings followed by a colon should still be recognised."""
    f = make_resume_file(tmp_path, """
        Jane Doe

        Skills:
        Python, Docker, Kubernetes
    """)
    result = parse_resume(f)
    assert "skills" in result.sections


def test_section_body_is_correct(tmp_path):
    f = make_resume_file(tmp_path, """
        Jane Doe

        SKILLS
        Python, Go, Docker
    """)
    result = parse_resume(f)
    assert "Python" in result.sections["skills"]


def test_no_section_headings_returns_content_key(tmp_path):
    """When no headings are found the text goes into a generic 'content' key."""
    f = make_resume_file(tmp_path, "Jane Doe\njane@example.com\nSome random text.\n")
    result = parse_resume(f)
    assert "content" in result.sections


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------

def test_missing_file_sets_error():
    result = parse_resume("/nonexistent/path/resume.txt")
    assert result.error is not None
    assert result.raw_text == ""
    assert result.sections == {}


def test_unsupported_extension_sets_error(tmp_path):
    f = tmp_path / "resume.docx"
    f.write_bytes(b"fake docx content")
    result = parse_resume(f)
    assert result.error is not None
    assert ".docx" in result.error


def test_empty_file_sets_error(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("", encoding="utf-8")
    result = parse_resume(f)
    assert result.error is not None


# ---------------------------------------------------------------------------
# Integration test against the bundled sample resume
# ---------------------------------------------------------------------------

def test_sample_cv_parses_cleanly():
    result = parse_resume(SAMPLE_CV)
    assert result.error is None
    assert result.char_count > 0


def test_sample_cv_has_expected_sections():
    result = parse_resume(SAMPLE_CV)
    for section in ("contact", "summary", "experience", "education", "skills"):
        assert section in result.sections, f"Expected section '{section}' not found"


def test_sample_cv_experience_contains_job(tmp_path):
    result = parse_resume(SAMPLE_CV)
    assert "TechCorp" in result.sections.get("experience", "")


def test_sample_cv_awards_detected():
    result = parse_resume(SAMPLE_CV)
    assert "awards" in result.sections
