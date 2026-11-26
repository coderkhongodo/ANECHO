"""Re-implemented multimodal fake-news baselines on shared frozen encoders. Uses the data layer of COOLANT++."""
import os
import sys

_CPP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "COOLANT++"))
if _CPP not in sys.path:
    sys.path.insert(0, _CPP)
