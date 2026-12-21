"""Recompute the public statistical results and generate the archival figure atlas."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", default="outputs/review",
                        help="New directory under outputs/ for generated review files")
    args = parser.parse_args()
    output = (ROOT / args.review_dir).resolve()
    if not output.is_relative_to(ROOT / "outputs") or output == ROOT / "outputs":
        parser.error("Choose a new subdirectory of outputs/")
    if output.exists():
        parser.error(f"Review directory already exists: {output}")
    run("scripts/check_release.py")
    run("analysis.py")
    run("plots.py")
    run("publication/review.py", str(output))
    run("reproducibility/verify.py", "--outputs")


if __name__ == "__main__":
    main()
