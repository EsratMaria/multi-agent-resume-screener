import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from src.agents.evaluator import EvaluationResult, evaluate_candidate
from src.agents.ingestion import parse_resume
from src.agents.jd_parser import parse_job_description
from src.agents.ranker import RankedReport, rank_candidates
from src.utils.client import get_client

BASE_DIR = Path(__file__).parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the Anthropic client once at startup and share it via app.state."""
    app.state.client = get_client()
    yield


app = FastAPI(title="Resume Screener", version="0.1.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/evaluate", response_model=EvaluationResult)
async def evaluate(
    request: Request,
    file: UploadFile = File(...),
    jd_text: str = Form(...),
):
    """
    Accept a single resume file + job description text.
    Returns an EvaluationResult as JSON.
    """
    client = request.app.state.client

    jd = parse_job_description(jd_text, client=client)
    if jd.error:
        raise HTTPException(status_code=422, detail=f"Could not parse job description: {jd.error}")

    suffix = Path(file.filename or "resume.txt").suffix.lower() or ".txt"
    contents = await file.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        resume = parse_resume(tmp_path)
        if resume.error:
            raise HTTPException(status_code=422, detail=f"Could not parse resume: {resume.error}")
        return evaluate_candidate(resume, jd, client=client)
    finally:
        os.unlink(tmp_path)


@app.post("/rank", response_model=RankedReport)
async def rank(
    request: Request,
    files: List[UploadFile] = File(...),
    jd_text: str = Form(...),
):
    """
    Accept multiple resume files + job description text.
    Returns a RankedReport (all candidates sorted by score) as JSON.
    """
    client = request.app.state.client

    jd = parse_job_description(jd_text, client=client)
    if jd.error:
        raise HTTPException(status_code=422, detail=f"Could not parse job description: {jd.error}")

    evaluations: List[EvaluationResult] = []
    tmp_paths: List[str] = []

    try:
        for upload in files:
            suffix = Path(upload.filename or "resume.txt").suffix.lower() or ".txt"
            contents = await upload.read()

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(contents)
                tmp_paths.append(tmp.name)

            resume = parse_resume(tmp_paths[-1])
            if resume.error:
                continue  # unreadable file — skip without crashing the batch

            result = evaluate_candidate(resume, jd, client=client)
            evaluations.append(result)

    finally:
        for path in tmp_paths:
            try:
                os.unlink(path)
            except OSError:
                pass

    if not evaluations:
        raise HTTPException(
            status_code=422,
            detail="None of the uploaded files could be parsed as resumes.",
        )

    return rank_candidates(evaluations)
