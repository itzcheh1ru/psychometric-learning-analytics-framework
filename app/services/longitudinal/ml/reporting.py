"""Persist evaluation reports only when explicitly requested after evaluation."""

import json
from pathlib import Path

from app.services.longitudinal.ml.config import REPORT_DIR


def write_evaluation_report(
    report: dict,
    report_dir: Path = REPORT_DIR,
) -> tuple[Path, Path]:
    if not report.get("participant_grouped"):
        raise ValueError(
            "Component 3 reports require participant-grouped evaluation evidence."
        )
    if not report.get("fold_scores"):
        raise ValueError("Evaluation report requires cross-validation fold scores.")

    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "evaluation.json"
    markdown_path = report_dir / "evaluation.md"
    json_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        "\n".join(
            [
                "# Component 3 Candidate Evaluation",
                "",
                f"- Scoring metric: `{report['scoring']}`",
                f"- Participant-grouped folds: {report['fold_count']}",
                f"- Participants: {report['participant_count']}",
                f"- Mean cross-validation score: {report['mean_score']:.6g}",
                (
                    "- Cross-validation score standard deviation: "
                    f"{report['standard_deviation']:.6g}"
                ),
                "- Fold scores: "
                + ", ".join(f"{score:.6g}" for score in report["fold_scores"]),
                "",
                "This report evaluates a candidate model; it does not by itself "
                "establish that the candidate is suitable for deployment.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return json_path, markdown_path
