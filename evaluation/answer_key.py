"""The single place where the evaluation answer key (ground truth) is read.

Access rule, enforced by tests/pipeline/test_ground_truth_separation.py:
backend/, agents/, core/, pipeline/quality/ and pipeline/ingestion/ may not
import this module or the generator's ground-truth module, directly or
indirectly, and may not build a path to the ground-truth files.
"""

import json
from pathlib import Path

from core.paths import DATA_DIR
from pipeline.generate.ground_truth import ground_truth_path


def load_answer_key(business_id: str, data_dir: Path = DATA_DIR) -> dict:
    path = ground_truth_path(business_id, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"No answer key for '{business_id}' at {path}. Run the generator first.")
    return json.loads(path.read_text(encoding="utf-8"))
