"""Path helper for paper scripts; imports the co-located safebci package (../safebci)."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from safebci import config  # noqa: E402

PAPER = PROJECT / "latex_v1"
PAPER_RESULTS = config.RESULTS / "paper"

__all__ = ["PAPER", "PAPER_RESULTS", "PROJECT", "REPO", "config"]
