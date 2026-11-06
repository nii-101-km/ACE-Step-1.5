"""Chunk-mask and source-latent helpers for batch conditioning."""

from typing import Dict, List, Optional, Tuple

import torch

class ConditioningMaskMixin:
    """Mixin containing repaint mask/span and source-latent builders.

    Depends on host members:
    - Attributes: ``device``, ``sample_rate``.
    """

    def _build_chunk_masks_and_src_latents(
        self,
        batch_size: int,
        max_latent_length: int,
        instructions: List[str],
        audio_code_hints: List[Optional[str]],
        target_wavs: torch.Tensor,
        target_latents: torch.Tensor,
        repainting_start: Optional[List[float]],
        repainting_end: Optional[List[float]],
        silence_latent_tiled: torch.Tensor,
        chunk_mask_modes: Optional[List[str]] = None,
        task_type: str = "",
    ) -> Tuple[
        torch.Tensor,
        List[Tuple[str, int, int]],
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
    ]:
        """Create chunk masks/spans, source latents, and repaint injection mask.

        Returns:
            Tuple of (chunk_masks, spans, is_covers, src_latents, repaint_mask).
            ``repaint_mask`` is a boolean ``[B, T]`` tensor (True = generate,
            False = preserve source) when any item uses repainting, else ``None``.
        """
        chunk_masks = []
        spans = []
        is_covers = []
        repainting_ranges: Dict[int, List[Tuple[int, int]]] = {}

        for i in range(batch_size):
            has_code_hint = audio_code_hints[i] is not None
            if repainting_start is not None and repainting_end is not None:
                starts = repainting_start[i]
                ends = repainting_end[i]
                starts = starts if isinstance(starts, list) else [starts]
                ends = ends if isinstance(ends, list) else [ends]
                ranges = []
                for start_sec, end_sec in zip(starts, ends):
                    start_sec = start_sec if start_sec is not None else 0.0
                    if end_sec is None or end_sec <= start_sec:
                        continue
                    left_padding_sec = max(0, -start_sec)
                    start_latent = int((start_sec + left_padding_sec) * self.sample_rate // 1920)
                    end_latent = int((end_sec + left_padding_sec) * self.sample_rate // 1920)
                    start_latent = max(0, min(start_latent, max_latent_length - 1))
                    end_latent = max(start_latent + 1, min(end_latent, max_latent_length))
                    ranges.append((start_latent, end_latent))
                if ranges:
                    mask = torch.zeros(max_latent_length, dtype=torch.bool, device=self.device)
                    for start_latent, end_latent in ranges:
                        mask[start_latent:end_latent] = True
                    chunk_masks.append(mask)
                    spans.append(("repainting", min(r[0] for r in ranges), max(r[1] for r in ranges)))
                    repainting_ranges[i] = ranges
                    is_covers.append(False)
                    continue

            chunk_masks.append(torch.ones(max_latent_length, dtype=torch.bool, device=self.device))
            spans.append(("full", 0, max_latent_length))
            is_cover = (task_type == "cover") or has_code_hint
            is_covers.append(is_cover)

        chunk_masks_tensor = torch.stack(chunk_masks)
        if chunk_mask_modes:
            for i, mode in enumerate(chunk_mask_modes):
                if mode == "auto":
                    chunk_masks_tensor[i] = 2.0
        is_covers_tensor = torch.BoolTensor(is_covers).to(self.device)

        src_latents_list = []
        for i in range(batch_size):
            has_code_hint = audio_code_hints[i] is not None
            has_target_audio = has_code_hint or (target_wavs is not None and target_wavs[i].abs().sum() > 1e-6)
            if has_target_audio:
                if i in repainting_ranges:
                    src_latent = target_latents[i].clone()
                    is_lego = (task_type == "lego")
                    if not is_lego:
                        for start_latent, end_latent in repainting_ranges[i]:
                            src_latent[start_latent:end_latent] = silence_latent_tiled[start_latent:end_latent]
                    src_latents_list.append(src_latent)
                else:
                    src_latents_list.append(target_latents[i].clone())
            else:
                src_latents_list.append(silence_latent_tiled.clone())
        src_latents = torch.stack(src_latents_list)

        repaint_mask: Optional[torch.Tensor] = None
        if repainting_ranges:
            repaint_mask = torch.ones(
                batch_size, max_latent_length, dtype=torch.bool, device=self.device,
            )
            for i, ranges in repainting_ranges.items():
                repaint_mask[i] = False
                for start_latent, end_latent in ranges:
                    repaint_mask[i, start_latent:end_latent] = True

        return chunk_masks_tensor, spans, is_covers_tensor, src_latents, repaint_mask
