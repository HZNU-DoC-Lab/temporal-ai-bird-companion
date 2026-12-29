"""Independent TCN using unchanged native eager training operations.

The original train_network.py and training.py remain byte-frozen for the
strict numerical receipt. The reviewed delta is recorded separately.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from tcn_context import paired_seed as child_seed
from tcn_model import build_model
from timing_geometry.simulation.numerical_policy import configure_numerical_policy, record_runtime_device
from timing_geometry.simulation.task import DemandCell, pad_trials
from timing_geometry.simulation.training import TrainingSettings, _controlled_trial, _loss_numerators, _validation_loss

def train_network(
    cell: DemandCell,
    architecture: str,
    seed_index: int,
    settings: TrainingSettings,
    output_directory: str | Path,
    *,
    device: str | None = None,
    restart_option: tuple | None = None,
) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("Install the 'networks' dependencies before training") from exc

    if settings.microbatch_size < 1 or settings.microbatch_size > settings.batch_size:
        raise ValueError("microbatch_size must be between 1 and batch_size")
    allowed_controls = {
        "primary", "untrained", "explicit_tempo", "fixed_tempo", "explicit_target_position"
    }
    if settings.control_family not in allowed_controls:
        raise ValueError(f"Unknown control family: {settings.control_family}")

    numerical_policy = configure_numerical_policy(
        settings.numerical_policy, receipt_path=settings.numerical_policy_receipt,
        torch_module=torch,
    )
    output = Path(output_directory)
    if restart_option is not None and (output / "training_metrics.json").exists():
        raise ValueError("Completed training exists; reuse its registered result")
    output.mkdir(parents=True, exist_ok=True)
    seed = child_seed(settings.master_seed, "network", cell.cell_id, architecture, seed_index)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    record_runtime_device(numerical_policy, selected_device, torch_module=torch)
    hardware = {
        "torch_version": str(torch.__version__),
        "cuda_runtime_version": torch.version.cuda,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
    }
    if selected_device.type == "cuda":
        properties = torch.cuda.get_device_properties(selected_device)
        hardware.update(gpu_name=properties.name,
                        gpu_total_memory_bytes=int(properties.total_memory),
                        gpu_multiprocessor_count=int(properties.multi_processor_count))

    model = build_model(
        architecture,
        input_size=2
        if settings.control_family in {"explicit_tempo", "explicit_target_position"}
        else 1,
        hidden_size=settings.hidden_units,
        dt_seconds=settings.dt_seconds,
        tau_seconds=settings.tau_seconds,
        spectral_radius=settings.spectral_radius,
    ).to(selected_device)
    if settings.control_family == "untrained":
        if restart_option is not None:
            raise ValueError("Untrained networks do not need full-state recovery")
        checkpoint = {
            "model_state": model.state_dict(),
            "cell": asdict(cell),
            "architecture": architecture,
            "seed_index": seed_index,
            "derived_seed": seed,
            "settings": asdict(settings),
            "numerical_policy": numerical_policy,
            "best_validation_loss": None,
            "best_update": 0,
        }
        torch.save(checkpoint, output / "best_checkpoint.pt")
        metrics = {
            "demand_cell_id": cell.cell_id,
            "architecture": architecture,
            "seed_index": seed_index,
            "derived_seed": seed,
            "device": str(selected_device),
            "hardware": hardware,
            "numerical_policy": numerical_policy,
            "control_family": settings.control_family,
            "completed_updates": 0,
            "best_update": 0,
            "best_validation_loss": None,
            "elapsed_seconds": 0.0,
            "seconds_per_update": None,
            "peak_device_memory_bytes": 0,
            "settings": asdict(settings),
            "history": [],
        }
        (output / "training_metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return metrics

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    use_amp = settings.mixed_precision and selected_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_rng = np.random.default_rng(child_seed(seed, "train"))
    validation_seed = child_seed(seed, "validation")

    best_loss = float("inf")
    best_update = 0
    history: list[dict[str, float | int]] = []
    start = time.perf_counter()
    peak_memory = 0
    update = 0
    elapsed_before = 0.0
    restart = None
    if restart_option is not None:
        from tcn_state import Restart
        restart = Restart.for_training(restart_option, output, model, optimizer, scaler, train_rng,
                                       settings, cell, architecture, seed_index, seed, numerical_policy,
                                       selected_device, torch)
        restored = restart.restore()
        if restored:
            update = restored["completed_updates"]
            best_loss, best_update = restored["best_loss"], restored["best_update"]
            history, peak_memory = restored["history"], restored["peak_memory_bytes"]
            elapsed_before = restored["elapsed_seconds"]
        start = time.perf_counter()
    stopped_before = update > 0 and update - best_update >= settings.early_stopping_patience
    first_update = settings.max_updates + 1 if stopped_before else update + 1
    for update in range(first_update, settings.max_updates + 1):
        trials = [
            _controlled_trial(cell, train_rng, settings)
            for _ in range(settings.batch_size)
        ]
        global_valid = sum(trial.target_signal.size for trial in trials)
        optimizer.zero_grad(set_to_none=True)
        total_value = 0.0
        event_value = 0.0
        activity_value = 0.0
        for start_index in range(0, settings.batch_size, settings.microbatch_size):
            micro_trials = trials[start_index : start_index + settings.microbatch_size]
            input_np, target_np, mask_np = pad_trials(micro_trials)
            inputs = torch.from_numpy(input_np).to(selected_device)
            targets = torch.from_numpy(target_np).to(selected_device)
            mask = torch.from_numpy(mask_np).to(selected_device)
            with torch.autocast(device_type=selected_device.type, enabled=use_amp):
                probabilities, states = model(inputs)
                event_numerator, activity_numerator, _ = _loss_numerators(
                    probabilities, states, targets, mask
                )
                event_component = event_numerator / max(global_valid, 1)
                activity_component = activity_numerator / (
                    max(global_valid, 1) * states.shape[-1]
                )
                micro_total = event_component + settings.activity_penalty * activity_component
            scaler.scale(micro_total).backward()
            event_value += float(event_component.item())
            activity_value += float(activity_component.item())
            total_value += float(micro_total.item())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        if selected_device.type == "cuda":
            peak_memory = max(peak_memory, int(torch.cuda.max_memory_allocated(selected_device)))
        if update == 1 or update % settings.validation_every == 0:
            model.eval()
            with torch.no_grad():
                val_total_value, val_event_value, val_activity_value = _validation_loss(
                    model, cell, settings, validation_seed, selected_device
                )
            model.train()
            value = val_total_value
            history.append(
                {
                    "update": update,
                    "training_total_loss": total_value,
                    "training_event_loss": event_value,
                    "training_activity_loss": activity_value,
                    "validation_total_loss": value,
                    "validation_event_loss": val_event_value,
                    "validation_activity_loss": val_activity_value,
                }
            )
            if value < best_loss:
                best_loss = value
                best_update = update
                checkpoint = {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "cell": asdict(cell),
                    "architecture": architecture,
                    "seed_index": seed_index,
                    "derived_seed": seed,
                    "settings": asdict(settings),
                    "numerical_policy": numerical_policy,
                    "best_validation_loss": best_loss,
                    "best_update": best_update,
                }
                if restart is None:
                    torch.save(checkpoint, output / "best_checkpoint.pt")
                else:
                    restart.select_best(checkpoint)
        stopped = update - best_update >= settings.early_stopping_patience
        if restart is not None:
            if stopped or update == settings.max_updates:
                if best_update == 0:
                    raise ValueError("Training has no finite best checkpoint")
            restart.boundary(update, best_loss, best_update, history, elapsed_before + time.perf_counter() - start,
                             peak_memory, stopped or update == settings.max_updates)
        if stopped:
            break

    elapsed = elapsed_before + time.perf_counter() - start
    if selected_device.type == "cuda":
        # Include the final validation pass, which can exceed the training peak.
        peak_memory = max(peak_memory, int(torch.cuda.max_memory_allocated(selected_device)))
    metrics: dict[str, Any] = {
        "demand_cell_id": cell.cell_id,
        "architecture": architecture,
        "seed_index": seed_index,
        "derived_seed": seed,
        "control_family": settings.control_family,
        "device": str(selected_device),
        "hardware": hardware,
        "numerical_policy": numerical_policy,
        "completed_updates": update,
        "best_update": best_update,
        "best_validation_loss": best_loss,
        "elapsed_seconds": elapsed,
        "seconds_per_update": elapsed / update,
        "peak_device_memory_bytes": peak_memory,
        "settings": asdict(settings),
        "history": history,
    }
    if restart is None:
        (output / "training_metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        restart.finish(metrics)
    return metrics
