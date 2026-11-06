"""Validate sharded LM checkpoint completeness before allocating model memory."""

import json
from pathlib import Path


def validate_lm_checkpoint_files(model_path: str) -> None:
    """Check that every safetensors shard declared by the LM index exists.

    Unsharded checkpoints retain their existing backend validation. Raises
    FileNotFoundError for missing shards and ValueError for an invalid index.
    No checkpoint files are modified or downloaded.
    """
    directory = Path(model_path)
    index_path = directory / "model.safetensors.index.json"
    if not index_path.is_file():
        return

    with index_path.open(encoding="utf-8") as index_file:
        index = json.load(index_file)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid LM checkpoint index: {index_path}")
    shards = list(weight_map.values())
    if any(not isinstance(shard, str) or not shard for shard in shards):
        raise ValueError(f"Invalid shard names in LM checkpoint index: {index_path}")

    missing = sorted({shard for shard in shards if not (directory / shard).is_file()})
    if missing:
        raise FileNotFoundError(
            f"Incomplete LM checkpoint at {directory}: missing {', '.join(missing)}. "
            "Restore the missing weight files before initializing the LM."
        )
