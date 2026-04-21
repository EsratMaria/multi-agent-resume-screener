# CLAUDE.md — Resume Screener

## What this project does

Multi-agent pipeline that screens resumes against a job description using Claude.
Each agent handles one responsibility and passes a typed Pydantic model to the next
stage. Results are served via a FastAPI web UI, a REST API, or printed to the terminal.

## Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.9 (venv) |
| API framework | FastAPI |
| AI SDK | Anthropic Python SDK (`anthropic`) |
| PDF parsing | pdfplumber |
| Config | python-dotenv + `.env` |
| Validation | Pydantic v2 |
| Terminal UI | rich |
| Tests | pytest |

## Status

All 4 agents are complete and working. Web UI, CLI demo, and REST API are live.
70 tests, all passing.

| Module | Input | Output model | API call |
|--------|-------|--------------|----------|
| `src/agents/ingestion.py` | PDF or `.txt` file path | `ParsedResume` | No |
| `src/agents/jd_parser.py` | Raw JD string | `ParsedJobDescription` | Yes |
| `src/agents/evaluator.py` | `ParsedResume` + `ParsedJobDescription` | `EvaluationResult` | Yes |
| `src/agents/ranker.py` | `list[EvaluationResult]` | `RankedReport` | No |
| `src/api.py` | HTTP requests | JSON responses | Orchestrates agents |
| `main.py` | — | Printed report | CLI pipeline |
| `demo.py` | — | Rich terminal report | CLI pipeline (coloured) |

Tests exist in `tests/` for every agent. Sample data is in `data/sample_resumes/`
and `data/job_descriptions/`.

## Project layout

```
src/
  agents/
    ingestion.py   — PDF/txt → ParsedResume  (column-aware PDF extraction)
    jd_parser.py   — raw JD text → ParsedJobDescription  (Claude API, JSON)
    evaluator.py   — ParsedResume + ParsedJobDescription → EvaluationResult  (Claude API, tool use)
    ranker.py      — list[EvaluationResult] → RankedReport  (pure Python, no API)
  utils/
    client.py      — shared Anthropic client factory (reads .env)
  api.py           — FastAPI app: GET /, GET /health, POST /evaluate, POST /rank
templates/
  index.html       — Jinja2 web UI (inline CSS, vanilla JS, calls /rank)
main.py            — CLI pipeline entry point (plain printed report)
demo.py            — CLI pipeline entry point (rich coloured report)
data/
  sample_resumes/  — .pdf and .txt resumes (real people's PDFs are gitignored)
  job_descriptions/— .txt job descriptions
  img/             — README assets (screenshot + demo.mp4; .mov files are gitignored)
tests/
  test_imports.py
  test_ingestion.py
  test_jd_parser.py
  test_evaluator.py
```

## Pipeline flow

```
data/sample_resumes/*
        │
        ▼
  ingestion.parse_resume()          — pdfplumber / file I/O, no API call
        │  ParsedResume
        ▼
  evaluator.evaluate_candidate()    — Claude (claude-sonnet-4-6), tool use
        │  EvaluationResult
        ▼
  ranker.rank_candidates()          — pure Python sort, no API call
        │  RankedReport
        ▼
  print_report() / web UI           — terminal output or browser
```

The job description is parsed once up front:
```
data/job_descriptions/senior_backend_engineer.txt
        │
        ▼
  jd_parser.parse_job_description() — Claude (claude-haiku-4-5-20251001), JSON output
        │  ParsedJobDescription
        └──► passed to every evaluate_candidate() call
```

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Start the web UI (preferred)
uvicorn src.api:app --reload --port 8000

# Run the rich terminal demo
python demo.py

# Run the plain CLI pipeline
python main.py

# Run all tests (no API calls — all mocked)
pytest

# Run tests with output
pytest -s -v
```

## Credentials

All secrets live in `.env` (never committed). Copy `.env.example` to `.env` and fill
in your API credentials. `src/utils/client.py:get_client()` reads the values
automatically — never instantiate `anthropic.Anthropic` directly in agent code.

## Conventions

### Agents

- Every agent lives in `src/agents/` as its own module.
- Every agent function returns a **Pydantic model**, never a raw dict or string.
- All agents accept an optional `client: anthropic.Anthropic = None` parameter for
  test injection. When `None`, they call `get_client()` from `src/utils/client.py`.
- Errors are **captured in the model** (`error: Optional[str]`), never raised to the
  caller. This keeps the pipeline running even when one candidate fails.
- Retry policy: every API-calling agent retries once (`_MAX_ATTEMPTS = 2`) before
  setting the error field.

### EvaluationResult schema

The evaluator returns a rich, nuanced assessment — not just a single score:

```
candidate_name        str
skills_score          int  0–40   ← Claude fills (skills match)
experience_score      int  0–30   ← Claude fills (experience depth)
seniority_score       int  0–20   ← Claude fills (seniority alignment)
domain_score          int  0–10   ← Claude fills (domain knowledge)
overall_score         int  0–100  ← computed_field (sum of four components)
matched_skills        list[str]   ← clear evidence in resume
partial_matches       list[str]   ← adjacent/transferable evidence
missing_skills        list[str]   ← no relevant evidence at all
notable_strengths     list[str]   ← standout qualities beyond requirements
flags                 list[EvaluationFlag]  ← {type, detail} observations
years_of_experience   int
seniority_level       "junior" | "mid" | "senior" | "staff"
experience_match      bool        ← years >= JD minimum
recommendation        "strong yes" | "yes" | "no"
explanation           str
error                 Optional[str]
```

`overall_score` is a Pydantic `computed_field` — it is never passed to Claude and is
always the exact sum of the four sub-scores. Skill classification uses three buckets:
mark as `matched` only with clear direct evidence, `partial` for adjacent/transferable
skills, and `missing` only when there is truly no relevant evidence.

### Structured outputs

- **`jd_parser`** uses a plain JSON system prompt — Claude returns a JSON object,
  the agent strips any markdown fences and calls `json.loads()`.
- **`evaluator`** uses **Anthropic tool use** (`tools` + `tool_choice`) with a full
  JSON Schema. This enforces types and enum values at the API level, not just in
  Pydantic. Always use tool use when you need enums or numeric constraints.

### PDF extraction — two-column layout handling

Standard `pdfplumber` extraction reads left-to-right across the full page, which
interleaves text from side-by-side columns. `ingestion._detect_column_split()` detects
this by building a 20-bin histogram of word left-edge (x0) positions. If any bin in
the middle 20–80% of the page is empty while ≥10% of words sit on each side, that bin
is the column gutter. The page is then cropped into two halves at that point and each
half is extracted independently. The denser column (more words = main content) is placed
first. Single-column pages produce no empty middle bin and fall straight through to
`page.extract_text()` unchanged.

### Models in use

| Agent | Model | Reason |
|-------|-------|--------|
| `jd_parser` | `claude-haiku-4-5-20251001` | Simple extraction, speed + cost |
| `evaluator` | `claude-sonnet-4-6` | Nuanced multi-criteria judgement |

### Error handling

- Agents set `result.error` on failure; they do not raise.
- `main.py` / `src/api.py` check `resume.error` / `result.error` after each step and
  skip or report the candidate rather than crashing the pipeline.
- The only place the pipeline calls `sys.exit()` is on unrecoverable startup failures
  (missing directory, no API key, JD parse failure).

### Data files

- Sample resumes go in `data/sample_resumes/` (PDF or `.txt`).
- Sample job descriptions go in `data/job_descriptions/` (`.txt`).
- The runtime scans `data/sample_resumes/` for all `.pdf` and `.txt` files
  automatically — no hardcoded file list.
- **Real people's resumes are gitignored.** Only `sample_cv.txt` (synthetic) and
  `Tina_Huang_Resume_i.pdf` (consented) are tracked. Add any new real resumes to
  `.gitignore` before committing.
- `data/img/` holds README assets: `image.png` (screenshot of web UI output) and
  `resume-screener-demo.mp4` (video walkthrough). `.mov` files are gitignored — only
  the compressed `.mp4` is committed.

### Tests

- All tests use mock Anthropic clients — no real API calls in the test suite.
- Tests inject the mock via the `client=` keyword argument on each agent function.
- Use `unittest.mock.MagicMock` to build mock clients; for tool-use responses set
  `block.type = "tool_use"` and `block.input = {...}` on the mock content block.
- Python 3.9 compatibility: use `Optional[X]` not `X | None`; `list[str]` and
  `dict[k, v]` generics are fine (PEP 585).
