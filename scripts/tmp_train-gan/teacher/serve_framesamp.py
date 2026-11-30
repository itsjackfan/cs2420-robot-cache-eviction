from pathlib import Path

from src.mme_framesamp import FrameSampPolicy
from serve_window import main


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    main(policy_type=FrameSampPolicy, extra_sources=(root / "src/mme_framesamp.py", Path(__file__)))
