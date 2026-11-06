# Independent generation and LM devices

The generation service keeps DiT, VAE, Qwen3-Embedding and conditioning tensors
on the generation device. The independent 5Hz language model (including its
KV cache and scoring model) uses the LM device. They exchange text/audio codes;
there is no tensor-parallel split of the generation model.

Set these optional variables in `.env` or the environment before starting the
existing UI, CLI or API:

```dotenv
ACESTEP_GENERATION_DEVICE=cuda:1
ACESTEP_LM_DEVICE=cuda:0
```

Both variables override the device passed to their respective service, including
UI reinitialization and API lazy loading. Empty/unset values preserve existing
behavior, including `auto`, CPU fallback, and single-GPU operation. The existing
shared device option and `ACESTEP_DEVICE` keep their existing entrypoint behavior.
An explicit unavailable CUDA index fails initialization instead of silently
selecting another GPU. Indices refer to GPUs **visible to PyTorch**: for example,
`CUDA_VISIBLE_DEVICES=1,0` reverses the logical numbering.

Both PyTorch (`pt`) and bundled nano-vLLM (`vllm`) support independent CUDA
selection. nano-vLLM uses one worker on the selected GPU; its rank remains zero.
CUDA operations in each worker call use that GPU even when invoked from another
thread, and restore the caller's current device afterwards.
Adaptive KV-cache budgeting also runs on the LM GPU, so generation weights on
the other GPU cannot inflate its cache allocation. Reinitialization and PMI
scoring close the previous worker and unregister its shutdown hook before loading
a replacement; resetting scheduler requests alone does not free model weights.
If nano-vLLM was installed before updating this code, refresh the local package
with `uv sync --reinstall-package nano-vllm`. A stale package triggers a PyTorch
fallback with an explanatory status instead of silently using the wrong GPU.

CPU offload options still apply. Disable the relevant offload options to keep
models resident on their selected GPUs. Placement does not enable a disabled LM:
use the existing LM initialization control (`ACESTEP_INIT_LLM=true` for launchers
that support it, or enable LM initialization in the UI/CLI).

When sharing weights across installations, `ACESTEP_CHECKPOINTS_DIR` applies to
both generation and LM initialization, including UI startup and reinitialization.
Without that override, the caller's existing LM checkpoint path is preserved.
Analyze needs an initialized LM to fill caption, lyrics and metadata; otherwise
it only produces audio codes and reports that the LM is unavailable.
Sharded LM checkpoints must include every file declared in
`model.safetensors.index.json`. Initialization rejects missing shards before
loading either backend, preventing nano-vLLM from using uninitialized weights.
This validation does not download or modify checkpoints.

GPU-tier recommendations and UI duration/batch limits remain the existing global
heuristics. Splitting devices does not automatically raise those limits. For
GPUs with different capacities, choose the LM size and offload settings explicitly.
Initialization status reports each selected device. To verify residency, inspect
all parameter devices of `dit_handler.model`, `dit_handler.vae`,
`dit_handler.text_encoder`, and `llm_handler.llm` (PyTorch), or
`llm_handler.llm.model_runner.model` and `kv_cache` (nano-vLLM). With offload enabled,
inspect during the model's load context; idle parameters may be on CPU.

## Change scope

Existing large initialization/LM/runner modules receive only device-selection,
shared checkpoint resolution/validation and related memory-lifecycle changes;
decomposing them would broaden
this fix. A future independent cleanup can extract LM initialization/backend
loading, scoring runtime transitions, and nano-vLLM worker setup into
focused modules while preserving facade imports. New device helpers and tests
remain below 200 lines. Checkpoints and weight files are unchanged.
