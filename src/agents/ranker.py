from pydantic import BaseModel

from src.agents.evaluator import EvaluationResult


class RankedReport(BaseModel):
    ranked_candidates: list[EvaluationResult]
    top_pick: str
    summary: str


def rank_candidates(evaluations: list[EvaluationResult]) -> RankedReport:
    """
    Sort a list of EvaluationResults by overall_score descending and return
    a RankedReport.

    Candidates whose evaluation failed (error is set) are placed at the
    bottom of the list after all valid candidates.
    """
    if not evaluations:
        return RankedReport(
            ranked_candidates=[],
            top_pick="None",
            summary="No candidates were evaluated.",
        )

    valid = [e for e in evaluations if e.error is None]
    failed = [e for e in evaluations if e.error is not None]

    ranked = sorted(valid, key=lambda e: e.overall_score, reverse=True)
    all_ranked = ranked + failed

    top_pick = ranked[0].candidate_name if ranked else "None"

    # Build a human-readable summary from the counts
    n_strong = sum(1 for e in ranked if e.recommendation == "strong yes")
    n_yes = sum(1 for e in ranked if e.recommendation == "yes")
    n_no = sum(1 for e in ranked if e.recommendation == "no")
    n_failed = len(failed)

    rec_parts = []
    if n_strong:
        rec_parts.append(f"{n_strong} strong yes")
    if n_yes:
        rec_parts.append(f"{n_yes} yes")
    if n_no:
        rec_parts.append(f"{n_no} not recommended")

    summary_parts = [f"{len(evaluations)} candidate(s) evaluated."]
    if rec_parts:
        summary_parts.append(", ".join(rec_parts) + ".")
    if n_failed:
        summary_parts.append(f"{n_failed} could not be processed.")

    return RankedReport(
        ranked_candidates=all_ranked,
        top_pick=top_pick,
        summary=" ".join(summary_parts),
    )
