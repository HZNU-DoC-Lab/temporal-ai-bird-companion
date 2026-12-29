"""Reproduce the v3 figures and tables from a study checkout or the offline inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from verify import check_files

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--repo", type=Path, help="Root of the matching study export")
    inputs.add_argument("--source", type=Path, help="Directory of aggregate CSVs")
    parser.add_argument("--panel-a", type=Path, help="Local author export of Figure 1a in PNG format")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so that all scientific checks remain active.")
    source = (args.source or HERE / "source").resolve()
    panel = (args.panel_a or HERE / "panels" / "Fig1a.png").resolve()
    if args.panel_a and not panel.is_file():
        parser.error(f"Missing panel: {panel}")
    output = HERE / ("build" if panel.is_file() else "build-statistics")
    repo = args.repo
    if repo is None and args.source is None and not (source / "index.csv").is_file():
        repo = HERE.parent
    if repo is not None:
        repo = repo.resolve()
        check_files(repo, HERE / "inputs.csv", "repo_path")
        source = output / "source"
    env = dict(os.environ, TEMPORAL_OUTPUT=str(output), TEMPORAL_SOURCE=str(source),
               TEMPORAL_PANEL=str(panel), PYTHONUTF8="1", MPLBACKEND="Agg")

    def run(script, *arguments):
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, str(HERE / script), *map(str, arguments)], env=env, check=True)

    if repo is not None:
        run("make_sources.py", repo)
    check_files(source, HERE / "aggregates.csv", "file")
    run("redraw.py")
    if panel.is_file():
        run("assemble.py")
    else:
        print("No illustration supplied. Figure 1b–h is in panels/. Use --panel-a to add 1a.")
    run("export_tables.py")
    (output / "Supplementary_Figure_4c.txt").write_text(
        "Supplementary Fig. 4c. Correlations between held-out neural activity and the training template under the original, time-reversed and circularly shifted alignments for three HVC series and one robust nucleus of the arcopallium (RA) series.\n", encoding="utf-8"
    )
    run("verify.py")
    print(f"Finished. Outputs: {output}")


if __name__ == "__main__":
    main()
