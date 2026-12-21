"""Initial DCLM decoder; candidates may replace or rearrange its computation."""

from __future__ import annotations

from typing import Any

from llmfoundry.models.layers.blocks import BLOCK_CLASS_REGISTRY, LlamaDecoderLayer

from .gdn import AutoresearchGatedDeltaNet


class TransferDecoder_query_only(LlamaDecoderLayer):
    """Configured GDN positions; an empty list yields a pure Transformer.

    The omitted-argument default preserves old campaign configurations. New
    campaigns keep their initial placement in config/candidate.yaml.
    """

    def __init__(
        self,
        config: Any,
        layer_idx: int = 0,
        gdn_layer_indices: list[int] | None = None,
    ) -> None:
        indices = (
            [i for i in range(config.num_hidden_layers) if i % 4 != 3]
            if gdn_layer_indices is None
            else list(gdn_layer_indices)
        )
        if any(
            type(i) is not int or not 0 <= i < config.num_hidden_layers for i in indices
        ) or len(set(indices)) != len(indices):
            raise ValueError("gdn_layer_indices must be distinct decoder indices")
        super().__init__(config=config, layer_idx=layer_idx)
        if layer_idx in indices:
            self.self_attn = AutoresearchGatedDeltaNet(
                config=config, layer_idx=layer_idx
            )


BLOCK_CLASS_REGISTRY["TransferDecoder_query_only"] = TransferDecoder_query_only
