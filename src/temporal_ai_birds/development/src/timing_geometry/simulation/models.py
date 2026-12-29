"""Prespecified 128-unit recurrent architectures."""

from __future__ import annotations

from typing import Any

try:  # Optional locally; required in the network environment.
    import torch
    from torch import Tensor, nn
except ImportError:  # pragma: no cover - environment guard
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment]


if nn is not None:

    class ContinuousRateRNN(nn.Module):
        def __init__(
            self,
            input_size: int = 1,
            hidden_size: int = 128,
            *,
            dt_seconds: float = 0.010,
            tau_seconds: float = 0.100,
            spectral_radius: float = 0.9,
        ) -> None:
            super().__init__()
            if not 0 < dt_seconds <= tau_seconds:
                raise ValueError("Require 0 < dt_seconds <= tau_seconds")
            self.hidden_size = hidden_size
            self.alpha = dt_seconds / tau_seconds
            self.input_layer = nn.Linear(input_size, hidden_size, bias=True)
            self.recurrent = nn.Linear(hidden_size, hidden_size, bias=False)
            self.readout = nn.Linear(hidden_size, 1)
            nn.init.orthogonal_(self.recurrent.weight)
            with torch.no_grad():
                radius = torch.linalg.eigvals(self.recurrent.weight).abs().max().real
                self.recurrent.weight.mul_(spectral_radius / radius.clamp_min(1e-12))

        def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
            if inputs.ndim != 3:
                raise ValueError("inputs must have shape (batch, time, channels)")
            hidden = torch.zeros(
                inputs.shape[0], self.hidden_size, device=inputs.device, dtype=inputs.dtype
            )
            states: list[Tensor] = []
            for step in range(inputs.shape[1]):
                drive = self.input_layer(inputs[:, step]) + self.recurrent(hidden)
                hidden = hidden + self.alpha * (-hidden + torch.tanh(drive))
                states.append(hidden)
            state_tensor = torch.stack(states, dim=1)
            probabilities = torch.sigmoid(self.readout(state_tensor)).squeeze(-1)
            return probabilities, state_tensor


    class GatedTimingRNN(nn.Module):
        def __init__(self, architecture: str, input_size: int = 1, hidden_size: int = 128) -> None:
            super().__init__()
            if architecture == "gru":
                self.recurrent = nn.GRU(input_size, hidden_size, batch_first=True)
            elif architecture == "lstm":
                self.recurrent = nn.LSTM(input_size, hidden_size, batch_first=True)
            else:
                raise ValueError(f"Unknown gated architecture: {architecture}")
            self.readout = nn.Linear(hidden_size, 1)

        def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
            states, _ = self.recurrent(inputs)
            probabilities = torch.sigmoid(self.readout(states)).squeeze(-1)
            return probabilities, states


else:

    class ContinuousRateRNN:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any) -> None:
            raise RuntimeError("PyTorch is required for recurrent-network training")


    class GatedTimingRNN:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any) -> None:
            raise RuntimeError("PyTorch is required for recurrent-network training")


def build_model(
    architecture: str,
    *,
    input_size: int = 1,
    hidden_size: int = 128,
    dt_seconds: float = 0.010,
    tau_seconds: float = 0.100,
    spectral_radius: float = 0.9,
) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for recurrent-network training")
    if architecture == "rate_rnn":
        return ContinuousRateRNN(
            input_size=input_size,
            hidden_size=hidden_size,
            dt_seconds=dt_seconds,
            tau_seconds=tau_seconds,
            spectral_radius=spectral_radius,
        )
    if architecture in {"gru", "lstm"}:
        return GatedTimingRNN(architecture, input_size=input_size, hidden_size=hidden_size)
    raise ValueError(f"Unknown architecture: {architecture}")
