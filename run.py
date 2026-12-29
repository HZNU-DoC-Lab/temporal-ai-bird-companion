"""Run the companion from a checkout or source ZIP. Requires Python 3.11+."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def safe(base, key):
    p = (base / key).resolve()
    if not p.is_relative_to(base) or p == base or Path(key).is_absolute():
        raise ValueError(f"Invalid path {key}")
    return p


def load_table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(p, expected):
    if not p.is_file() or digest(p) != expected:
        raise ValueError(f"Missing or altered file: {p}")


def prepare(target, action):
    rows = load_table(ROOT / "MANIFEST.csv")
    hashes = {r["path"]: r["sha256"] for r in rows}
    if len(hashes) != len(rows):
        raise ValueError("Duplicate archive entry")
    for name in ("configs/commands.json", "configs/paths.csv"):
        checked(ROOT / name, hashes[name])
    settings = json.loads((ROOT / "configs/commands.json").read_text(encoding="utf-8"))
    if action in ("verify", "reproduce", "prepare"):
        for row in rows:
            p = safe(ROOT, row["path"])
            checked(p, row["sha256"])
            if p.stat().st_size != int(row["bytes"]):
                raise ValueError(row["path"])
        print(f"Verified {len(rows)} distributed files", flush=True)
    mapped = set()
    for row in load_table(ROOT / "configs/paths.csv"):
        name = row["path"]
        source = safe(ROOT, name)
        output = safe(target, row["native"])
        if output in mapped:
            raise ValueError(f"Duplicate target {output}")
        mapped.add(output)
        if action in ("figures", "statistics") and action not in row["required"].split():
            if not source.is_file():
                continue
        else:
            checked(source, hashes[name])
        output.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".md":
            # Resolve documentation links for the legacy link checker in the isolated copy.
            def resolve_link(match):
                link = match[1]
                if link.startswith(("#", "https:", "http:", "mailto:")):
                    return match[0]
                return "](" + (source.parent / link).resolve().as_posix() + ")"
            text = re.sub(r"\]\(([^\s)]+)\)", resolve_link, source.read_text(encoding="utf8"))
            output.write_text(text, encoding="utf8")
        else:
            output.write_bytes(source.read_bytes())
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "statistics", "figures", "reproduce", "prepare"])
    parser.add_argument("--out", type=Path, help="New empty directory for this run")
    parser.add_argument("--figure-python", help="Python interpreter for the plotting environment")
    args = parser.parse_args()
    if args.out:
        target = args.out.resolve()
        target.mkdir(parents=True, exist_ok=False)
    else:
        parent = ROOT / "outputs"
        parent.mkdir(exist_ok=True)
        target = Path(tempfile.mkdtemp(prefix=args.action + "-", dir=parent)).resolve()
    print(f"Run directory: {target}", flush=True)
    settings = prepare(target, args.action)
    steps = ["verify", "statistics", "figures"] if args.action == "reproduce" else [args.action]
    completed = []
    for step in steps:
        if step == "prepare":
            break
        for command in settings[step]:
            if command in completed:
                continue
            completed.append(command)
            cwd = safe(target, command["cwd"]) if command.get("cwd") else target
            cmd = command["argv"].copy()
            if cmd[0] == "python":
                cmd[0] = sys.executable
                if step == "figures" and args.figure_python:
                    cmd[0] = str(Path(args.figure_python).resolve())
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=cwd, check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        for pattern in settings["outputs"].get(step, []):
            if not any(p.is_file() and p.stat().st_size for p in target.glob(pattern)):
                raise RuntimeError(f"Expected output missing: {pattern}")
    print(f"Completed {args.action}: {target}")


if __name__ == "__main__":
    main()
