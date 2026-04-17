#!/usr/bin/env python3
"""
demo.py — runs the full screening pipeline against sample data
and prints a rich-formatted report to the terminal.

Usage:
    python demo.py
"""
import sys
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

from src.agents.evaluator import evaluate_candidate
from src.agents.ingestion import parse_resume
from src.agents.jd_parser import parse_job_description
from src.agents.ranker import rank_candidates
from src.utils.client import get_client

RESUMES_DIR = Path("data/sample_resumes")
JD_FILE = Path("data/job_descriptions/senior_backend_engineer.txt")

console = Console()

_REC_STYLE = {
    "strong yes": "bold green",
    "yes":        "bold yellow",
    "no":         "bold red",
}
_REC_BORDER = {
    "strong yes": "green",
    "yes":        "yellow",
    "no":         "red",
}


def main() -> None:
    # ── Pre-flight ────────────────────────────────────────────────
    if not RESUMES_DIR.exists():
        console.print(f"[red]ERROR:[/red] {RESUMES_DIR} not found. Run from the project root.")
        sys.exit(1)
    if not JD_FILE.exists():
        console.print(f"[red]ERROR:[/red] {JD_FILE} not found.")
        sys.exit(1)

    client = get_client()
    resume_files = sorted(
        f for f in RESUMES_DIR.iterdir() if f.suffix.lower() in (".pdf", ".txt")
    )

    console.rule("[bold blue]Resume Screener[/bold blue]")
    console.print()

    # ── Step 1: Parse JD ──────────────────────────────────────────
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                  console=console, transient=True) as progress:
        t = progress.add_task("Parsing job description …", total=None)
        jd_text = JD_FILE.read_text(encoding="utf-8")
        jd = parse_job_description(jd_text, client=client)
        progress.update(t, completed=True)

    if jd.error:
        console.print(f"[red]Failed to parse job description:[/red] {jd.error}")
        sys.exit(1)

    console.print(f"[green]✓[/green] Job description: [bold]{jd.role_title}[/bold]")
    req_preview = ", ".join(jd.required_skills[:6])
    if len(jd.required_skills) > 6:
        req_preview += " …"
    console.print(f"  Required: [dim]{req_preview}[/dim]")
    console.print()

    # ── Step 2: Ingest + evaluate each resume ─────────────────────
    evaluations = []

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                  console=console, transient=True) as progress:
        for resume_file in resume_files:
            t = progress.add_task(f"Evaluating [cyan]{resume_file.name}[/cyan] …", total=None)
            resume = parse_resume(resume_file)
            if resume.error:
                progress.update(t, completed=True)
                console.print(f"[yellow]⚠[/yellow]  [dim]{resume_file.name}[/dim] — ingestion failed, skipped")
                continue
            result = evaluate_candidate(resume, jd, client=client)
            evaluations.append(result)
            progress.update(t, completed=True)

            if result.error:
                console.print(f"[red]✗[/red]  {resume_file.name:<45} evaluation failed")
            else:
                style = _REC_STYLE.get(result.recommendation, "white")
                console.print(
                    f"[green]✓[/green]  {resume_file.name:<45} "
                    f"[{style}]{result.overall_score:>3}/100  {result.recommendation.upper()}[/{style}]"
                )

    console.print()

    # ── Step 3: Rank ──────────────────────────────────────────────
    report = rank_candidates(evaluations)

    # ── Step 4: Summary panel ─────────────────────────────────────
    summary = Text()
    summary.append("Role:      ", style="bold")
    summary.append(f"{jd.role_title}\n")
    summary.append("Top pick:  ", style="bold")
    summary.append(f"{report.top_pick}\n", style="bold green")
    summary.append(report.summary, style="dim")

    console.print(Panel(summary, title="[bold]Screening Report[/bold]", border_style="blue"))
    console.print()

    # ── Step 5: Rankings table ────────────────────────────────────
    table = Table(
        title="Rankings", box=box.ROUNDED,
        show_header=True, header_style="bold cyan",
        border_style="dim", expand=True,
    )
    table.add_column("#",              justify="center", width=4,  style="dim")
    table.add_column("Candidate",      style="bold",     min_width=18)
    table.add_column("Score",          justify="center", width=9)
    table.add_column("Recommendation", justify="center", width=15)
    table.add_column("Seniority",      justify="center", width=10)
    table.add_column("Yrs exp",        justify="center", width=8)
    table.add_column("Matched",        justify="center", width=9)
    table.add_column("Partial",        justify="center", width=8)
    table.add_column("Missing",        justify="center", width=9)

    for i, c in enumerate(report.ranked_candidates, 1):
        if c.error:
            table.add_row(str(i), c.candidate_name or "—", "—", "[red]ERROR[/red]",
                          "—", "—", "—", "—", "—")
            continue
        style = _REC_STYLE.get(c.recommendation, "white")
        table.add_row(
            str(i),
            c.candidate_name,
            f"[bold]{c.overall_score}[/bold]/100",
            f"[{style}]{c.recommendation.upper()}[/{style}]",
            c.seniority_level,
            str(c.years_of_experience),
            str(len(c.matched_skills)),
            str(len(c.partial_matches)),
            str(len(c.missing_skills)),
        )

    console.print(table)
    console.print()

    # ── Step 6: Per-candidate detail panels ───────────────────────
    for i, c in enumerate(report.ranked_candidates, 1):
        if c.error:
            continue

        style  = _REC_STYLE.get(c.recommendation, "white")
        border = _REC_BORDER.get(c.recommendation, "white")

        exp_line = "[green]✓ meets requirement[/green]" \
                   if c.experience_match else "[red]✗ does not meet requirement[/red]"

        matched_line = "  ".join(f"[green]✓[/green] {s}" for s in c.matched_skills) \
                       or "[dim]none[/dim]"
        partial_line = "  ".join(f"[yellow]~[/yellow] {s}" for s in c.partial_matches) \
                       or "[dim]none[/dim]"
        missing_line = "  ".join(f"[red]✗[/red] {s}" for s in c.missing_skills) \
                       or "[dim]none[/dim]"

        sub_scores = (
            f"Skills [bold]{c.skills_score}[/bold]/40  "
            f"Experience [bold]{c.experience_score}[/bold]/30  "
            f"Seniority [bold]{c.seniority_score}[/bold]/20  "
            f"Domain [bold]{c.domain_score}[/bold]/10"
        )

        body_parts = [
            f"[bold]Sub-scores:[/bold]    {sub_scores}",
            f"[bold]Experience:[/bold]    {exp_line}  ({c.years_of_experience} yrs · {c.seniority_level})",
            "",
            f"[bold]Matched skills:[/bold]\n{matched_line}",
            f"[bold]Partial matches:[/bold]\n{partial_line}",
            f"[bold]Missing skills:[/bold]\n{missing_line}",
        ]

        if c.notable_strengths:
            strengths_line = "  ".join(f"[cyan]★[/cyan] {s}" for s in c.notable_strengths)
            body_parts += ["", f"[bold]Notable strengths:[/bold]\n{strengths_line}"]

        if c.flags:
            flags_line = "  ".join(
                f"[yellow bold][{f.type.upper()}][/yellow bold] {f.detail}"
                for f in c.flags
            )
            body_parts += ["", f"[bold]Flags:[/bold]\n{flags_line}"]

        body_parts += ["", f"[italic dim]{c.explanation}[/italic dim]"]

        console.print(Panel(
            "\n".join(body_parts),
            title=f"[bold]#{i} {c.candidate_name}[/bold]  "
                  f"[{style}]{c.overall_score}/100 · {c.recommendation.upper()}[/{style}]",
            border_style=border,
        ))
        console.print()

    console.rule()


if __name__ == "__main__":
    main()
