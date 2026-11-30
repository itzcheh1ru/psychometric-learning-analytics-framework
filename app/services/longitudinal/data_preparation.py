from pathlib import Path
from typing import Iterable

import pandas as pd

from app.services.longitudinal.prepare_dataset import (
    RAW_DIR,
    build_dataset,
    clean_week_file,
)


def load_week_file(
    file_path: Path,
    week_number: int | None = None,
    consented_participant_references: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load one survey export through the consent-aware canonical cleaner."""
    return clean_week_file(
        file_path,
        week_number,
        consented_participant_references,
    )


def load_all_real_weeks() -> pd.DataFrame:
    """Build the canonical dataset from whichever real weekly files exist."""
    return build_dataset()


if __name__ == "__main__":
    df = load_all_real_weeks()

    print("Rows:", len(df))
    print("Weeks:", df["study_week"].unique() if not df.empty else [])