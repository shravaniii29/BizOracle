"""Standard data locations for each business.

Only paths that any component may use are defined here. The location of
the evaluation answer key is deliberately NOT defined in this module: only
the generator writes it and only evaluation/ reads it, so the backend and
agents have no shared helper that points to it.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def raw_dir(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    """Untouched generated or source files. Never modified after writing."""
    return data_dir / "raw" / business_id


def processed_dir(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    """Cleaned outputs of the data quality pipeline."""
    return data_dir / "processed" / business_id


def samples_dir(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    """Small, Git-tracked excerpts of the raw files for documentation."""
    return data_dir / "samples" / business_id


def quality_reports_dir(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    """Profiling and quality reports, cleaning log and run manifest (regenerated, not committed)."""
    return data_dir / "quality_reports" / business_id
