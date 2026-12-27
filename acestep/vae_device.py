"""Selection of the audio codec device independently of the generation model."""

import torch


def vae_device_choices() -> list[tuple[str, str]]:
    """List visible CUDA devices by local index and name, plus CPU and automatic placement."""
    choices = [("Auto", "auto"), ("CPU", "cpu")]
    for index in range(torch.cuda.device_count()):
        device = f"cuda:{index}"
        choices.append((f"{device} · {torch.cuda.get_device_name(index)}", device))
    return choices


def resolve_vae_device(requested: str, main_device: str) -> str:
    """Resolve automatic placement or reject unavailable explicit device selections."""
    if not requested or requested == "auto":
        return main_device
    if requested == "cpu" or requested in {
        f"cuda:{index}" for index in range(torch.cuda.device_count())
    }:
        return requested
    raise ValueError(f"VAE device {requested!r} is unavailable")
