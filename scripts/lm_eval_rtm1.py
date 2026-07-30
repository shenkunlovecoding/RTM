"""Entry point for lm-evaluation-harness with the RTM-1-lite model loaded."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.rtm1_lite import lm_eval_model  # noqa: F401  (registers the model)
from lm_eval.__main__ import cli_evaluate


if __name__ == "__main__":
    cli_evaluate()
