"""Validate the public aggregate and plotting release without raw inputs."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    for script in ("reproducibility/verify.py", "reproducibility/plot_tables.py", "publication/verify.py"):
        subprocess.run([sys.executable, "-B", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
