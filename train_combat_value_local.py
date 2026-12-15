"""Train the combat value net (the PIMC leaf) on the local CUDA device."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "spire-zero" / "learn"))

from combat import train  # noqa: E402

if __name__ == "__main__":
    train.script()
