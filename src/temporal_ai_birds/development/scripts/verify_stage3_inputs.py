"""Record ordinary-study input provenance; no approval or blinding claims."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from timing_geometry.config import sha256_file


def record_inputs(paths, output):
    artifacts = []
    for name in paths:
        path = Path(name)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing or empty analysis input: {path}')
        artifacts.append(dict(path=str(path), sha256=sha256_file(path), bytes=path.stat().st_size))
    if not artifacts:
        raise ValueError('At least one analysis input is required')
    payload = dict(study_mode='ordinary', preregistered=False, independent_unblinding=False,
                   created_utc=datetime.now(timezone.utc).isoformat(), artifacts=artifacts)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + '\n')
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    record_inputs(args.inputs, args.output)
