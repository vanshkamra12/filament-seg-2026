"""Rewrite requirements.txt with the exact installed versions of the packages we use.
Run it in the environment that trained the final models (e.g. at the end of the Kaggle run)."""
import importlib.metadata as md
from pathlib import Path

PKGS = ["torch", "segmentation-models-pytorch", "timm", "numpy", "scipy", "opencv-python-headless",
        "scikit-learn", "pycocotools", "matplotlib", "nbformat", "pytest"]
lines = []
for p in PKGS:
    try:
        lines.append(f"{p}=={md.version(p)}")
    except md.PackageNotFoundError:
        if p == "opencv-python-headless":
            lines.append(f"opencv-python-headless=={md.version('opencv-python')}")
out = Path(__file__).resolve().parents[1] / "requirements.txt"
out.write_text("\n".join(lines) + "\n")
print(out.read_text())
