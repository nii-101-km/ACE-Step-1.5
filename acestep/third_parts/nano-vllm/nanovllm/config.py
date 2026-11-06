"""Model and worker configuration for the bundled nano-vLLM backend."""

import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    """Configure model loading, cache limits, and optional single-worker GPU placement."""

    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    device_index: int | None = None

    def __post_init__(self):
        """Validate model/cache settings and reject explicit GPU selection with TP."""
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        if self.device_index is not None:
            if self.device_index < 0 or self.tensor_parallel_size != 1:
                raise ValueError("device_index requires a nonnegative index and tensor_parallel_size=1")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len
