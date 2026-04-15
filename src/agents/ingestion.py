import re
from pathlib import Path
from typing import Optional

import pdfplumber
from pydantic import BaseModel


class ParsedResume(BaseModel):
    file_name: str
    raw_text: str
    sections: dict[str, str]
    char_count: int
    error: Optional[str] = None


class IngestionError(Exception):
    pass


# ---------------------------------------------------------------------------
# Section heading patterns (case-insensitive, matched against a stripped line
# with trailing punctuation removed).  Each value is a single regex alternation
# that re.fullmatch must cover the entire (normalised) heading line.
# ---------------------------------------------------------------------------
_SECTION_PATTERNS: dict[str, str] = {
    # Summary / objective block — often absent; sometimes just a short paragraph
    # right below the name with no label at all (handled as preamble).
    "summary": (
        r"(professional\s+|career\s+)?summary"
        r"|objective"
        r"|professional\s+profile"
        r"|about\s+me"
        r"|profile"
        r"|self\s+appraisal"
        r"|commitment"
        r"|personal\s+statement"
    ),
    # Work experience — many naming conventions
    "experience": (
        r"(professional\s+)?experience(\s*/\s*employment(\s+history)?)?"
        r"|(employment|work)(\s+history)?"
        r"|work\s+experience"
        r"|career(\s+history)?"
        r"|professional\s+background"
    ),
    # Education — sometimes combined with honours/awards in one heading
    "education": (
        r"education(\s+and\s+(honors?|honours?|awards?))?"
        r"|academic(\s+background)?"
        r"|qualifications?"
        r"|(educational\s+)?qualifications?"
        r"|degrees?"
    ),
    # Skills — broad: technical skills, language skills, tools, competencies
    "skills": (
        r"(technical\s+|core\s+)?skills?(\s+and\s+\w+(\s+\w+)*)?"
        r"|competencies"
        r"|technologies(\s+and\s+tools?)?"
        r"|tools?(\s+and\s+technologies?)?"
        r"|language\s+skills?"
        r"|communication\s+skills?"
        r"|field\s+of\s+interests?"
        r"|languages?"
        r"|programming\s+languages?"
    ),
    # Projects — standalone or combined (e.g. "PROJECTS AND LEADERSHIP")
    "projects": (
        r"(notable\s+|academic\s+|key\s+)?projects?(\s+and\s+\w+(\s+\w+)*)?"
        r"|project\s+works?"
        r"|academic\s+project\s+works?"
        r"|(bsc|msc|phd)\s+thesis(\s*/\s*project)?"
        r"|thesis"
    ),
    # Awards, honours, achievements
    "awards": (
        r"awards?(\s+(and|&)\s+honors?)?"
        r"|(awards?\s+(and|&)\s+)?honors?"
        r"|achievements?"
        r"|accomplishments?"
        r"|recognitions?"
    ),
    # Certifications
    "certifications": (
        r"certificates?"
        r"|certifications?"
        r"|licenses?\s*(and\s+certifications?)?"
        r"|professional\s+certifications?"
    ),
    # References
    "references": r"references?",
}

# Maximum character length for a line to be considered a heading
_MAX_HEADING_LEN = 60


def _detect_column_split(page) -> Optional[float]:
    """
    Return the x-coordinate of the gutter between two columns, or None for
    single-column pages.

    Strategy: build a histogram of word *left-edge* (x0) positions across
    20 equal-width bins.  If any bin in the middle 20-80% of the page has
    zero words AND at least 10% of all words sit on each side of it, we
    treat that as a column gutter and return its centre x.
    """
    words = page.extract_words()
    if not words:
        return None

    W       = page.width
    n_bins  = 20
    bin_w   = W / n_bins
    counts  = [0] * n_bins

    for w in words:
        b = min(int(w["x0"] / W * n_bins), n_bins - 1)
        counts[b] += 1

    total  = len(words)
    margin = int(n_bins * 0.20)   # ignore outermost 20% (margins)

    for i in range(margin, n_bins - margin):
        if counts[i] > 0:
            continue
        left_count  = sum(counts[:i])
        right_count = sum(counts[i + 1:])
        # Require a meaningful amount of text on both sides
        if left_count >= total * 0.10 and right_count >= total * 0.10:
            return (i + 0.5) * bin_w   # midpoint of the empty bin

    return None


def _extract_page_text(page) -> str:
    """
    Extract text from a single pdfplumber page.

    For two-column pages the page is cropped at the detected gutter and each
    half is extracted independently.  The column with more words (main content)
    is placed first so section headings arrive in a logical order for the
    splitter.  Single-column pages fall back to the standard extraction path.
    """
    split_x = _detect_column_split(page)
    if split_x is None:
        return page.extract_text() or ""

    # Use the page's own bbox so crops are always within bounds
    bx0, btop, bx1, bbot = page.bbox
    left_page  = page.crop((bx0,     btop, split_x, bbot))
    right_page = page.crop((split_x, btop, bx1,     bbot))

    left_text  = left_page.extract_text()  or ""
    right_text = right_page.extract_text() or ""

    # Put the denser column first (it's usually the main-content column)
    left_words  = len(left_page.extract_words())
    right_words = len(right_page.extract_words())

    if right_words >= left_words:
        return right_text + "\n\n" + left_text
    return left_text + "\n\n" + right_text


def _extract_text_from_pdf(path: Path) -> str:
    with pdfplumber.open(path) as pdf:
        pages = [_extract_page_text(page) for page in pdf.pages]
    return "\n".join(pages)


def _extract_text_from_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove non-printable characters except newlines and tabs
    text = re.sub(r"[^\x09\x0A\x20-\x7E\u00A0-\uFFFF]", " ", text)
    # Collapse runs of spaces / tabs within a line
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Collapse more than two consecutive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _classify_heading(line: str) -> Optional[str]:
    """
    Return the section name if *line* looks like a section heading, else None.

    Handles:
    - ALL CAPS and Title Case headings
    - Trailing punctuation (colon, dash, underscore, period)
    - Short lines only (up to _MAX_HEADING_LEN characters)
    """
    stripped = line.strip()
    if not stripped or len(stripped) > _MAX_HEADING_LEN:
        return None

    # Remove trailing punctuation / decorators
    normalised = re.sub(r"[\s:_\-\.]+$", "", stripped)
    if not normalised:
        return None

    for section, pattern in _SECTION_PATTERNS.items():
        if re.fullmatch(pattern, normalised, re.IGNORECASE):
            return section

    return None


def _split_sections(text: str) -> dict[str, str]:
    """
    Walk the lines looking for section headings.

    Text before the first recognised heading is placed in 'contact' — this is
    the typical name / address / email / phone block that most resumes do not
    label with an explicit heading.

    If a section heading appears a second time its content is appended rather
    than overwritten.
    """
    lines = text.splitlines()

    # Identify heading positions: list of (line_index, section_name)
    heading_positions: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        section = _classify_heading(line)
        if section is not None:
            heading_positions.append((i, section))

    sections: dict[str, str] = {}

    if not heading_positions:
        # No headings at all — store everything as generic content
        sections["content"] = text
        return sections

    # Preamble before the first heading → contact block
    preamble = "\n".join(lines[: heading_positions[0][0]]).strip()
    if preamble:
        sections["contact"] = preamble

    for idx, (line_no, section_name) in enumerate(heading_positions):
        next_line_no = (
            heading_positions[idx + 1][0]
            if idx + 1 < len(heading_positions)
            else len(lines)
        )
        body = "\n".join(lines[line_no + 1 : next_line_no]).strip()

        if section_name in sections and sections[section_name]:
            sections[section_name] += "\n" + body
        else:
            sections[section_name] = body

    return sections


def parse_resume(file_path: "str | Path") -> ParsedResume:
    """
    Parse a resume from a PDF or .txt file and return a ParsedResume.

    Parsing errors are captured in ParsedResume.error rather than raised,
    so callers can handle them without a try/except.
    """
    path = Path(file_path)
    file_name = path.name

    try:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            raw = _extract_text_from_pdf(path)
        elif suffix == ".txt":
            raw = _extract_text_from_txt(path)
        else:
            raise IngestionError(
                f"Unsupported file type: '{suffix}'. Expected .pdf or .txt"
            )

        if not raw.strip():
            raise IngestionError("File produced no extractable text.")

        cleaned = _clean_text(raw)
        sections = _split_sections(cleaned)

        return ParsedResume(
            file_name=file_name,
            raw_text=cleaned,
            sections=sections,
            char_count=len(cleaned),
        )

    except IngestionError as exc:
        return ParsedResume(
            file_name=file_name,
            raw_text="",
            sections={},
            char_count=0,
            error=str(exc),
        )
    except Exception as exc:
        return ParsedResume(
            file_name=file_name,
            raw_text="",
            sections={},
            char_count=0,
            error=f"Unexpected error while parsing '{file_name}': {exc}",
        )
