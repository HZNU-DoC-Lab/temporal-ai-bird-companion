"""Modality-specific preprocessing with shared state contracts."""

from .neural import gaussian_rate, phase_resample, spike_times_to_rate

__all__ = ["gaussian_rate", "phase_resample", "spike_times_to_rate"]
