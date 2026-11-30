"""Partition official model layers; use PyTorch's native pipeline schedules."""

import torch
import torch.distributed as dist
from torch import nn
from transformers import LlamaForCausalLM

from dabble.errors import ContractError

from .gradients import Reduction, reduce_gradients
from .layout import LayerPartition


class LlamaStage(nn.Module):
    """An owned stage assembled from loaded official Llama modules.

    Load weights on CPU, partition, release the full model, then move this stage
    to its device. Input/output shapes must remain fixed for PipelineStage.
    """

    def __init__(self, model: LlamaForCausalLM, partition: LayerPartition, stage: int):
        super().__init__()
        if not isinstance(model, LlamaForCausalLM) or sum(partition.counts) != len(
            model.model.layers
        ):
            raise ContractError("partition must cover every official Llama layer exactly once")
        owned = partition.layers(stage)
        self.first, self.last = stage == 0, stage == len(partition.counts) - 1
        self.embeddings = model.model.embed_tokens if self.first else None
        self.layers = nn.ModuleDict({str(index): model.model.layers[index] for index in owned})
        self.rotary = model.model.rotary_emb
        self.norm = model.model.norm if self.last else None
        self.head = model.lm_head if self.last else None
        self.tied = model.config.tie_word_embeddings and len(partition.counts) > 1
        self.eval()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = self.embeddings(value) if self.first else value
        length = hidden.shape[1]
        positions = torch.arange(length, device=hidden.device).unsqueeze(0)
        rotary = self.rotary(hidden, positions)
        mask = torch.zeros((length, length), device=hidden.device, dtype=hidden.dtype)
        mask.masked_fill_(
            torch.ones((length, length), device=hidden.device, dtype=torch.bool).triu(1),
            float("-inf"),
        )
        for layer in self.layers.values():
            hidden = layer(
                hidden,
                attention_mask=mask[None, None],
                position_ids=positions,
                position_embeddings=rotary,
                use_cache=False,
            )
        return self.head(self.norm(hidden)) if self.last else hidden

    def synchronize_tied_gradients(
        self, group: dist.ProcessGroup | None, *, bucket_bytes: int, staging_bytes: int
    ) -> None:
        """Sum endpoint contributions before either optimizer updates tied weights."""
        if not self.tied or not (self.first or self.last):
            return
        if group is None:
            raise ContractError("tied weights require an endpoint process group")
        parameter = self.embeddings.weight if self.first else self.head.weight
        reduce_gradients(
            (("token_embeddings", parameter),),
            group,
            reduction=Reduction.SUM,
            bucket_bytes=bucket_bytes,
            staging_bytes=staging_bytes,
        )
