import sys
import textwrap
from pathlib import Path

from fastapi import FastAPI

from src.agents.evaluator import EvaluationResult, evaluate_candidate
from src.agents.ingestion import parse_resume
from src.agents.jd_parser import ParsedJobDescription, parse_job_description
from src.agents.ranker import RankedReport, rank_candidates
from src.utils.client import get_client

app = FastAPI(title="Resume Screener", version="0.1.0")

RESUMES_DIR = Path("data/sample_resumes")
JD_FILE = Path("data/job_descriptions/senior_backend_engineer.txt")

_W = 80  # report width


# ---------------------------------------------------------------------------
# FastAPI routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def _wrap(text: str, indent: str = "     ") -> str:
    return textwrap.fill(
        text,
        width=_W,
        initial_indent=indent,
        subsequent_indent=indent,
    )


def _skills_line(label: str, skills: list[str]) -> str:
    if not skills:
        return f"     {label:<18}: —"
    line = f"     {label:<18}: " + ", ".join(skills)
    if len(line) <= _W:
        return line
    # Wrap long skill lists
    prefix = f"     {label:<18}: "
    return textwrap.fill(
        ", ".join(skills),
        width=_W,
        initial_indent=prefix,
        subsequent_indent=" " * len(prefix),
    )


def print_report(report: RankedReport, jd: ParsedJobDescription) -> None:
    sep = "=" * _W
    thin = "-" * _W

    print()
    print(sep)
    print(f"  RESUME SCREENING REPORT")
    print(f"  Role       : {jd.role_title}")
    print(f"  Candidates : {len(report.ranked_candidates)}")
    print(sep)

    if not report.ranked_candidates:
        print("\n  No candidates to display.\n")
        print(sep)
        return

    print()
    print("  RANKINGS")
    print()

    for i, candidate in enumerate(report.ranked_candidates, 1):
        print(thin)
        print()

        if candidate.error:
            name = candidate.candidate_name or "Unknown"
            print(f"  #{i}  {name}")
            print(_wrap(f"ERROR: {candidate.error}", indent="       "))
            print()
            continue

        # ── Rank + score header ──────────────────────────────────────────
        rank_label = f"  #{i}  {candidate.candidate_name}"
        score_label = f"Score: {candidate.overall_score} / 100"
        print(f"{rank_label:<55}{score_label:>25}")
        print()

        # ── Sub-scores ───────────────────────────────────────────────────
        print(
            f"     Skills: {candidate.skills_score}/40"
            f"  Experience: {candidate.experience_score}/30"
            f"  Seniority: {candidate.seniority_score}/20"
            f"  Domain: {candidate.domain_score}/10"
        )
        print()

        # ── Recommendation + experience + seniority ──────────────────────
        rec = candidate.recommendation.upper()
        exp = "YES" if candidate.experience_match else "NO"
        yrs = candidate.years_of_experience
        lvl = candidate.seniority_level.capitalize()
        print(f"     {'Recommendation':<18}: {rec:<20}  Experience : {exp}")
        print(f"     {'Seniority':<18}: {lvl:<20}  Years exp  : {yrs}")

        # ── Skills ───────────────────────────────────────────────────────
        print(_skills_line("Matched skills", candidate.matched_skills))
        if candidate.partial_matches:
            print(_skills_line("Partial matches", candidate.partial_matches))
        print(_skills_line("Missing skills", candidate.missing_skills))

        # ── Notable strengths ─────────────────────────────────────────────
        if candidate.notable_strengths:
            print(_skills_line("Strengths", candidate.notable_strengths))

        # ── Flags ────────────────────────────────────────────────────────
        if candidate.flags:
            for flag in candidate.flags:
                print(_wrap(f"[{flag.type.upper()}] {flag.detail}", indent="     "))

        # ── Explanation ──────────────────────────────────────────────────
        print()
        print(_wrap(candidate.explanation))
        print()

    print(thin)
    print()
    print(f"  TOP PICK  : {report.top_pick}")
    print(f"  SUMMARY   : {report.summary}")
    print()
    print(sep)
    print()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_screening_pipeline() -> None:
    # ── Pre-flight checks ────────────────────────────────────────────────
    if not RESUMES_DIR.exists():
        print(f"ERROR: {RESUMES_DIR} not found.", file=sys.stderr)
        sys.exit(1)
    if not JD_FILE.exists():
        print(f"ERROR: {JD_FILE} not found.", file=sys.stderr)
        sys.exit(1)
    try:
        client = get_client()
    except EnvironmentError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    # ── Step 1: Parse job description ───────────────────────────────────
    print(f"\n[1/4] Parsing job description: {JD_FILE.name}")
    jd_text = JD_FILE.read_text(encoding="utf-8")
    jd = parse_job_description(jd_text, client=client)
    # print("the parsed job description: ")
    # print(jd)
    if jd.error:
        print(f"ERROR: {jd.error}", file=sys.stderr)
        sys.exit(1)
    print(f"      Role    : {jd.role_title}")
    print(f"      Required: {', '.join(jd.required_skills)}")

    # ── Step 2: Discover resume files ───────────────────────────────────
    resume_files = sorted(
        f for f in RESUMES_DIR.iterdir()
        if f.suffix.lower() in (".pdf", ".txt")
    )
    print(f"\n[2/4] Found {len(resume_files)} resume file(s):")
    for f in resume_files:
        print(f"      - {f.name}")

    # ── Step 3: Ingest & evaluate ────────────────────────────────────────
    print(f"\n[3/4] Evaluating candidates ...\n")
    evaluations: list[EvaluationResult] = []

    for resume_file in resume_files:
        print(f"  {resume_file.name:<45}", end=" ", flush=True)

        resume = parse_resume(resume_file)
        print("parsed resume..")
        print(resume.model_dump_json(indent=4))
        if resume.error:
            print(f"  ✗  ingestion failed: {resume.error}")
            continue

        result = evaluate_candidate(resume, jd, client=client)
        print("evaluated candidates result: ")
        print(result.model_dump_json(indent=4))
        evaluations.append(result)
        print("evaluation array: ")
        print(evaluations)

        if result.error:
            print(f"  ✗  evaluation failed: {result.error}")
        else:
            exp_tag = "exp ✓" if result.experience_match else "exp ✗"
            print(f"  {result.overall_score:>3}/100  {result.recommendation:<12}  {exp_tag}  → {result.candidate_name}")

    # ── Step 4: Rank & print ─────────────────────────────────────────────
    print(f"\n[4/4] Ranking {len(evaluations)} candidate(s) ...")
    report = rank_candidates(evaluations)
    print_report(report, jd)


if __name__ == "__main__":
    run_screening_pipeline()
