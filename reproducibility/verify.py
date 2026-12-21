"""Offline integrity checks for the curated Birds snapshot."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify():
    items = json.loads((ROOT/"manifest.json").read_text(encoding="utf-8"))["files"]
    for name, expected in items.items():
        p = (ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError("File checksum mismatch: "+name)
    print("Verified", len(items), "files")


if __name__ == "__main__":
    verify()
    if "--outputs" in sys.argv:
        for f in (ROOT/"results").iterdir():
            if f.suffix not in (".csv",".json"):
                continue
            new = ROOT/"outputs"/f.name
            if f.suffix == ".json":
                if json.loads(f.read_text()) != json.loads(new.read_text()):
                    raise ValueError("Output differs: "+f.name)
            else:
                import pandas as pd
                pd.testing.assert_frame_equal(pd.read_csv(f), pd.read_csv(new), rtol=1e-8, atol=1e-10)
        for f in (ROOT/"figures").glob("*.png"):
            for suffix in (".png", ".svg"):
                p=ROOT/"outputs"/"figures"/f.with_suffix(suffix).name
                if p.stat().st_size < 1000:
                    raise ValueError("Incomplete figure: "+f.name)
        print("Stored numerical results reproduced")
