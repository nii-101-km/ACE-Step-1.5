"""Waveform-level splice for repaint tasks.

After VAE decode, non-repaint regions still carry VAE reconstruction error.
This module replaces those regions with the original user waveform and applies
a short crossfade at boundaries to eliminate clicks.
"""

from typing import List

import torch
from loguru import logger


def _build_waveform_crossfade_mask(
    total_samples: int,
    start_sample: int,
    end_sample: int,
    crossfade_samples: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a per-sample float mask: 1.0 inside repaint, 0.0 outside, ramp at edges.

    Args:
        total_samples: Total waveform length in samples.
        start_sample: First sample of the repaint region.
        end_sample: One-past-last sample of the repaint region.
        crossfade_samples: Number of samples over which to ramp.
        device: Target tensor device.

    Returns:
        Float tensor of shape ``[total_samples]`` with values in ``[0, 1]``.
    """
    mask = torch.zeros(total_samples, device=device)
    mask[start_sample:end_sample] = 1.0

    if crossfade_samples <= 0:
        return mask

    fade_start = max(start_sample - crossfade_samples, 0)
    ramp_len = start_sample - fade_start
    if ramp_len > 0:
        ramp = torch.linspace(0.0, 1.0, ramp_len + 2, device=device)[1:-1]
        mask[fade_start:start_sample] = ramp

    fade_end = min(end_sample + crossfade_samples, total_samples)
    ramp_len = fade_end - end_sample
    if ramp_len > 0:
        ramp = torch.linspace(1.0, 0.0, ramp_len + 2, device=device)[1:-1]
        mask[end_sample:fade_end] = ramp

    return mask


def apply_repaint_waveform_splice(
    pred_wavs: torch.Tensor,
    src_wavs: torch.Tensor,
    repainting_starts: List[float],
    repainting_ends: List[float],
    sample_rate: int = 48000,
    crossfade_duration: float = 0.01,
) -> torch.Tensor:
    """Splice original user waveform into non-repaint regions after VAE decode.

    Args:
        pred_wavs: VAE-decoded waveform ``[B, C, samples]``.
        src_wavs: Original user waveform (pre-VAE) ``[B, C, samples]``.
        repainting_starts: Per-batch start time in seconds.
        repainting_ends: Per-batch end time in seconds.
        sample_rate: Audio sample rate (default 48000).
        crossfade_duration: Crossfade length in seconds at splice boundaries
            (default 0.01 = 10 ms).

    Returns:
        Spliced waveform with the longer input's length. If decoding ends early,
        remaining samples come from the source, even inside a final mask.
    """
    B = pred_wavs.shape[0]
    min_samples = min(pred_wavs.shape[-1], src_wavs.shape[-1])

    if pred_wavs.shape[-1] != src_wavs.shape[-1]:
        logger.debug(
            "[repaint_waveform_splice] Length mismatch: pred_wavs={}, src_wavs={}; "
            "splicing {} shared samples and retaining the longer tail",
            pred_wavs.shape[-1], src_wavs.shape[-1], min_samples,
        )

    pred_trimmed = pred_wavs[..., :min_samples]
    src_trimmed = src_wavs[..., :min_samples].to(
        device=pred_trimmed.device, dtype=pred_trimmed.dtype,
    )

    crossfade_samples = int(crossfade_duration * sample_rate)
    result = pred_trimmed.clone()

    for b in range(B):
        starts = repainting_starts[b]
        ends = repainting_ends[b]
        starts = starts if isinstance(starts, list) else [starts]
        ends = ends if isinstance(ends, list) else [ends]
        mask = torch.zeros(min_samples, device=pred_trimmed.device)
        fade = 0
        for start, end in zip(starts, ends):
            start_sample = max(0, min(int(start * sample_rate), min_samples))
            end_sample = max(start_sample, min(int(end * sample_rate), min_samples))
            if src_wavs.shape[-1] > min_samples and end_sample == min_samples:
                if start_sample == min_samples:
                    continue
                fade = max(fade, min(crossfade_samples, min_samples - start_sample))
            region_mask = _build_waveform_crossfade_mask(
                min_samples, start_sample, end_sample, crossfade_samples,
                device=pred_trimmed.device,
            )
            mask = torch.maximum(mask, region_mask)
        if fade > 0:
            # A final mask has no decoded samples left for its usual right ramp.
            ramp = torch.linspace(1.0, 0.0, fade + 1, device=mask.device)[1:]
            mask[-fade:] = torch.minimum(mask[-fade:], ramp)
        m = mask.unsqueeze(0).expand_as(result[b])
        result[b] = m * pred_trimmed[b] + (1.0 - m) * src_trimmed[b]

    if pred_wavs.shape[-1] > min_samples:
        result = torch.cat(
            [result, pred_wavs[..., min_samples:]], dim=-1,
        )

    elif src_wavs.shape[-1] > min_samples:
        result = torch.cat([result, src_wavs[..., min_samples:].to(result)], dim=-1)

    return result
