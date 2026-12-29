"""Configuration loading and confirmatory invariant checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("PyYAML is required to read study configuration") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return data


def sha256_file(path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_study_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    demand = config.get("demand_space", {})
    expected = (
        len(demand.get("recurrence_depth", []))
        * len(demand.get("anchoring_probability", []))
        * len(demand.get("base_interval_seconds", []))
        * len(demand.get("sequence_templates", {}))
    )
    if expected != demand.get("expected_cells"):
        errors.append(
            f"Demand grid contains {expected} cells, expected {demand.get('expected_cells')}"
        )
    full_networks = (
        expected
        * len(demand.get("architectures", []))
        * int(demand.get("seeds_per_cell", 0))
    )
    if full_networks != demand.get("expected_full_networks"):
        errors.append(
            "Full network count is "
            f"{full_networks}, expected {demand.get('expected_full_networks')}"
        )
    templates = demand.get("sequence_templates", {})
    for name, ratios in templates.items():
        if not ratios or abs(sum(ratios) / len(ratios) - 1.0) > 1e-12:
            errors.append(f"Sequence template {name!r} does not have mean one")
    geometry_order = config.get("confirmatory", {}).get("geometry_order", [])
    if len(geometry_order) != 6 or len(set(geometry_order)) != 6:
        errors.append("Confirmatory geometry order must contain six unique indices")
    if config.get("confirmatory", {}).get("shuffled_null_count") != 1000:
        errors.append("Confirmatory shuffled-null count must remain 1000")
    causal = config.get("causal_perturbation", {})
    if causal.get("time_constant_multipliers") != [0.8, 0.9, 1.1, 1.2]:
        errors.append("H4 time-constant multipliers must remain [0.8, 0.9, 1.1, 1.2]")
    if causal.get("warmed_primary_tau_multiplier") != 0.8:
        errors.append("H4 warmed primary multiplier must remain 0.8")
    if causal.get("cooled_primary_tau_multiplier") != 1.2:
        errors.append("H4 cooled primary multiplier must remain 1.2")
    expected_controls = {
        "untrained", "explicit_tempo", "fixed_tempo", "explicit_target_position"
    }
    if set(config.get("controls", {}).get("network_families", [])) != expected_controls:
        errors.append("The four registered network-control families must remain fixed")
    return errors
