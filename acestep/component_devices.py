"""Optional per-component devices shared by UI, CLI, and API initialization."""

import os
from contextlib import nullcontext
from typing import ContextManager

import torch


def cuda_device_index(device: str) -> int | None:
    """Return an explicit CUDA index, or None for an unindexed/backend device."""
    value = str(device)
    if value.startswith("cuda:"):
        return torch.device(value).index
    return None


def component_device(component: str, requested_device: str) -> str:
    """Apply an optional environment override and validate explicit CUDA indices.

    Empty overrides preserve the caller's device. Invalid/unavailable explicit
    GPU selections raise ValueError instead of silently using another GPU.
    """
    variable = {
        "generation": "ACESTEP_GENERATION_DEVICE",
        "lm": "ACESTEP_LM_DEVICE",
    }[component]
    device = os.environ.get(variable, "").strip() or requested_device
    index = cuda_device_index(device)
    if str(device).startswith("cuda:"):
        if index is None or not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"{variable}: requested CUDA device {device!r} is unavailable")
    return device


def cuda_device_context(device: str) -> ContextManager:
    """Scope implicit CUDA operations to an explicitly selected GPU, restoring on exit."""
    index = cuda_device_index(device)
    return nullcontext() if index is None else torch.cuda.device(index)


def is_same_device(actual: torch.device, target: str | torch.device) -> bool:
    """Compare CUDA indices, preserving backend aliases and non-CUDA comparisons."""
    expected = torch.device(target)
    if actual.type != expected.type:
        return False
    if expected.type != "cuda" or expected.index is None:
        return True
    return getattr(actual, "index", expected.index) == expected.index
