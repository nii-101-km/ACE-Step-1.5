# ACE-Step fork: lifecycle, multi-GPU, and multi-region repaint

This fork retains the upstream ACE-Step license and authorship. It adds the
features below on top of the upstream version used by this checkout.

## Language-model lifecycle

The nano-vLLM language model releases its worker and GPU resources when it is
unloaded or replaced. PMI scoring temporarily unloads the interactive runtime
and restores it afterward. Shutdown is protected against concurrent generation;
failed shutdown and reload operations are logged or reported to the caller.
This applies to the nano-vLLM lifecycle; available memory may still be held by
the CUDA driver or other processes. Reinitialization requires a valid model
checkpoint.

## Separate GPUs for generation and language model

Set `ACESTEP_GENERATION_DEVICE` and `ACESTEP_LM_DEVICE` before launching the
application, for example `cuda:1` and `cuda:0`. When unset, normal device
selection remains in effect, including single-GPU and CPU configurations. CUDA
indices follow the order visible to PyTorch, which may differ from `nvidia-smi`.
This places separate components on different GPUs; it does not split a single
generation model across GPUs. See [MULTI_GPU.md](MULTI_GPU.md) for supported
backends, memory considerations, checkpoint settings and limitations.

## Multiple repaint regions

For a repaint task in the Gradio interface, supply comma-separated start and end
times in seconds, in matching order. For example:

- Starts: `10, 16, 40`
- Ends: `12, 20, 41`

The ranges are combined into a single mask for one diffusion generation call;
they are not separate sequential repaint jobs. A single range still uses the
ordinary repaint path. Starts and ends must have the same number of entries,
with every end greater than its start. Empty fields use the existing default
range, not an empty selection.

For the Python interface, set `GenerationParams(task_type="repaint", ...,
repainting_regions=[(10, 12), (16, 20), (40, 41)])` and provide a source audio
file. A single generation batch can still contain multiple audio outputs.

In balanced and conservative modes, waveform splicing preserves source audio
outside the combined mask, with optional crossfades at the boundaries. Aggressive
mode does not use that splice. Output normalization and other post-processing
can change the final waveform even outside selected regions. Generation quality,
memory needs and supported durations depend on the selected model and hardware.
