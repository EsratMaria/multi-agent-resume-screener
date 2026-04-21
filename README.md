# Resume Screener

An AI-powered resume screening tool that accepts a job description and one or more
resumes (PDF or text), then routes each resume through a pipeline of specialised agents
that extract, evaluate, and rank candidates — returning structured results via a web UI,
REST API, or terminal report.

## Demo

The screenshot below shows the web UI output for a top-ranked candidate. Each card
displays the candidate's overall score (out of 100), four weighted sub-scores
(Skills 0–40, Experience 0–30, Seniority 0–20, Domain 0–10), and a colour-coded
breakdown of matched skills, partial matches, missing skills, notable strengths, and
any flags raised by the evaluator (e.g. `LANGUAGE_MISMATCH`, `OVERQUALIFIED_IN_AI`).

![Resume Screener output — ranked candidate card showing scores, skill classification, and flags](data/img/image.png)

### Video walkthrough

<video src="https://github.com/user-attachments/assets/7642524a-78cc-4bb1-ba96-1c048e2901e1" controls width="800"></video>

## How to run locally

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API key
cp .env.example .env
# Edit .env and fill in your credentials

# 4. Start the web interface
uvicorn src.api:app --reload --port 8000
# Open http://localhost:8000 in your browser

# 5. Or run the terminal demo (rich-formatted, coloured output)
python demo.py

# 6. Or run the plain CLI pipeline
python main.py

# 7. Run the test suite (no real API calls — everything is mocked)
pytest
```

## Architecture

The pipeline is built from four single-responsibility agents, each returning a Pydantic
model to the next stage.

```
Resume files (PDF / txt)
        │
        ▼
┌─────────────────────┐
│  ingestion.py       │  Extracts text with pdfplumber (column-aware for
│  → ParsedResume     │  two-column layouts), cleans it, splits into sections
└─────────┬───────────┘  (contact, experience, education, skills…). No API call.
          │
          ▼
┌─────────────────────┐
│  evaluator.py       │  Scores the candidate against the JD using Claude
│  → EvaluationResult │  (claude-sonnet-4-6) via Anthropic tool use. Returns
└─────────┬───────────┘  four sub-scores, skill classification, seniority,
          │              flags, strengths, and a recommendation.
          ▼
┌─────────────────────┐
│  ranker.py          │  Sorts EvaluationResults by overall_score descending.
│  → RankedReport     │  Pure Python — no API call.
└─────────────────────┘

Job description (parsed once, shared across all evaluations):
        │
        ▼
┌─────────────────────┐
│  jd_parser.py       │  Calls Claude (claude-haiku-4-5-20251001) to extract
│  → ParsedJobDesc.   │  role title, required skills, nice-to-have skills,
└─────────────────────┘  responsibilities, and min experience as structured JSON.
```

Results are exposed in three ways:

| Interface | Entry point | How |
|-----------|-------------|-----|
| Web UI | `uvicorn src.api:app --port 8000` | Browser form → `/rank` endpoint → rendered results |
| Rich terminal | `python demo.py` | Coloured tables and panels via the `rich` library |
| Plain terminal | `python main.py` | Simple printed report |

### API endpoints (`src/api.py`)

| Method | Path | Input | Output |
|--------|------|-------|--------|
| `GET` | `/` | — | Web UI (HTML) |
| `GET` | `/health` | — | `{"status": "ok"}` |
| `POST` | `/evaluate` | Single resume file + JD text | `EvaluationResult` JSON |
| `POST` | `/rank` | Multiple resume files + JD text | `RankedReport` JSON |

## Design decisions

**Why Pydantic models throughout?**
Every agent returns a typed Pydantic model, never a raw dict or string. This means
every field is validated at the point it is produced, IDE auto-complete works across
the whole pipeline, and downstream agents can rely on the shape of their input without
defensive checks. When a model field is wrong the error surfaces immediately with a
clear message rather than failing silently later.

**Why structured JSON / tool use for LLM outputs?**
The JD parser uses a JSON system prompt so Claude returns a machine-readable object
directly. The evaluator goes further and uses Anthropic's *tool use* API with a full
JSON Schema — this enforces types and enum values at the API level, not just
client-side. Using tool use eliminates an entire class of output-parsing bugs: if Claude
returns the wrong type or an invalid enum value, the API rejects it before the response
even reaches our code.

**Why four sub-scores instead of a single overall score?**
A single 0–100 number loses information — two candidates can score 65 for completely
different reasons. The evaluator breaks the score into four weighted components:
skills match (0–40), experience depth (0–30), seniority alignment (0–20), and domain
knowledge (0–10). The overall score is a Pydantic `computed_field` — the sum of the
four components — so it is always consistent and never passed to Claude separately.
This also lets the web UI show where a candidate is strong vs. weak at a glance.

**Why partial matches alongside matched and missing skills?**
Binary matched/missing classification penalises candidates unfairly for transferable
skills. A React developer applying to a Vue.js role has relevant frontend experience —
marking Vue as "missing" overstates the gap. The `partial_matches` field captures
adjacent evidence so recruiters see the full picture rather than an artificially low
score.

**What happens when the LLM fails?**
Every API-calling agent retries once (`_MAX_ATTEMPTS = 2`). If both attempts fail, the
error is captured in the model's `error: Optional[str]` field rather than raised as an
exception. This means a single bad API response or network hiccup never crashes the
whole pipeline — the candidate is flagged as failed, the rest continue, and the ranker
places failed entries at the bottom of the report.

**How does the ingestion agent handle two-column PDFs?**
Standard `pdfplumber` extraction reads left-to-right across the full page width, which
interleaves text from both columns. The ingestion agent detects two-column layouts by
building a histogram of where words start horizontally — if any slice of the page has
zero words starting there while meaningful content sits on both sides, that's the
column gutter. The page is then cropped into two halves at that point, each extracted
independently, and joined with the denser (main-content) column first. Single-column
CVs produce no empty slice so they fall straight through to the standard path.
