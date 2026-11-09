"""Train and evaluate the ACSS multilingual ticket classification baseline."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_engine.classification.train import main  # noqa: E402

if __name__ == "__main__":
    main()
