"""Exercise the released aggregates without access to individual recordings."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sensitivity", ROOT / "src/temporal_ai_birds/analysis/sensitivity.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class SensitivityTest(unittest.TestCase):
    def test_panel_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for key in ("models.tsv", "rate-tau.tsv", "F4_cells.csv"):
                source = (
                    ROOT
                    / ("data/panels" if key.endswith(".csv") else "data/aggregates")
                    / key
                )
                dest = (
                    root
                    / ("visualization/source" if key.endswith(".csv") else "data")
                    / key
                )
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(source.read_bytes())
            original = module.network(root)["rate_summary"]
            path = root / "data/models.tsv"
            frame = module.read(path)
            frame.iloc[::-1].to_csv(path, index=False, sep="\t")
            module.pd.testing.assert_frame_equal(
                original, module.network(root)["rate_summary"]
            )
            frame.loc[(frame.arch == "rate_rnn") & (frame.tau == 1.2), "eval_seed"] += 1
            frame.to_csv(path, index=False, sep="\t")
            with self.assertRaises(ValueError):
                module.network(root)

    def test_joint_null(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / "outputs/shuffles"
            dest.mkdir(parents=True)
            panel = module.read(ROOT / "data/panels/F1_shuffle.csv")
            panel.to_csv(dest / "F1_shuffle.csv", index=False)
            frames = [
                module.pd.DataFrame(
                    dict(architecture=a, scope="all", shuffle=range(1, 1001), mae=2.0)
                )
                for a in ("gru", "lstm")
            ]
            frames[0].loc[0, "mae"] = panel.loc[
                (panel.architecture == "gru") & (panel.scope == "all"), "intact"
            ].iloc[0]
            module.pd.concat(frames).to_csv(dest / "shuffle_errors.csv", index=False)
            with self.assertRaises(ValueError):
                module.permutations(root)

    def test_ica_branch_identity(self):
        import sys
        import shutil
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp, patch.object(
            sys, "path", [str(ROOT / "src/temporal_ai_birds"), *sys.path]
        ):
            root = Path(temp)
            data = root / "data/sensitivity"
            data.mkdir(parents=True)
            for path in (ROOT / "data/sensitivity").glob("ica_*.csv"):
                shutil.copyfile(path, data / path.name)
            original = module.ica(root)
            (root / "README.md").write_text("Independent documentation edit")
            module.pd.testing.assert_frame_equal(module.ica(root), original)
            file = data / "ica_draws.csv"
            draws = module.read(file)
            draws.loc[0, "shuffle"] = draws.loc[1, "shuffle"]
            draws.to_csv(file, index=False)
            with self.assertRaises(AssertionError):
                module.ica(root)
