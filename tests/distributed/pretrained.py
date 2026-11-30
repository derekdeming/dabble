"""Real pretrained weights, independent artifacts, and two actual worker processes."""

import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel

from dabble.data import TokenBatch
from dabble.distributed.layout import LayerPartition, Parallelism
from dabble.distributed.pipeline_parallel import LlamaStage
from dabble.distributed.runtime import Limits, Runtime
from dabble.distributed.tensor_parallel import shard_expert_mlps, shard_llama_blocks
from dabble.models import load_model
from dabble.train import ClipRange, clipped_surrogate


def main(mode):
    layouts = {
        "data": Parallelism(replicas=2),
        "tensor": Parallelism(tensor=3),
        "pipeline": Parallelism(pipeline=2),
        "expert_tensor": Parallelism(replicas=2, expert_tensor=2),
    }
    reference_dir = Path(os.environ["DABBLE_REFERENCE_DIR"])
    report = json.loads((reference_dir / "reference.json").read_text())
    with Runtime(
        layouts[mode], device="cpu", limits=Limits(30, 100), run_id=f"pretrained-{mode}"
    ) as runtime:
        model = load_model(Path(os.environ["DABBLE_MODEL_DIR"]), device=runtime.device)
        if mode == "expert_tensor":
            import copy

            expert = model.model.layers[0].mlp
            reference = copy.deepcopy(expert)
            width = model.config.hidden_size
            hidden = torch.linspace(-0.2, 0.2, 3 * width).reshape(1, 3, width)
            expected_output = reference(hidden)
            expected_output.square().mean().backward()
            shard_expert_mlps((expert,), runtime.expert["expert_tensor"])
            actual_output = expert(hidden)
            torch.testing.assert_close(actual_output, expected_output, atol=2e-5, rtol=2e-5)
            actual_output.square().mean().backward()
            for actual, expected in zip(expert.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(
                    actual.grad.full_tensor(), expected.grad, atol=1e-5, rtol=1e-3
                )
            for module in (expert, reference):
                torch.optim.SGD(module.parameters(), lr=1e-4).step()
            for actual, expected in zip(expert.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(actual.full_tensor(), expected, atol=1e-6, rtol=1e-5)
            if runtime.rank == 0:
                print(
                    "expert_tensor: published MLP output, gradients, and update matched", flush=True
                )
            return
        tokens = TokenBatch.from_sequences(
            report["sequences"],
            report["response_starts"],
            vocabulary_size=model.config.vocab_size,
            device=runtime.device,
        )
        outputs = load_file(reference_dir / "outputs.safetensors")
        behavior = outputs["behavior"]
        advantages = torch.tensor(report["advantages"])

        def loss(logits, indices):
            batch = TokenBatch(tokens.input_ids[indices], tokens.response_mask[indices])
            current = batch.log_probabilities(logits, 1.0)
            terms = clipped_surrogate(
                current,
                behavior[indices],
                advantages[indices, None].expand_as(current),
                ClipRange(0.2),
            )
            return batch.mean_response_loss(terms)

        if mode == "tensor":
            shard_llama_blocks(
                tuple(model.model.layers),
                runtime.dense["tensor"],
                attention_heads=model.config.num_attention_heads,
                key_value_heads=model.config.num_key_value_heads,
            )
            logits = model(tokens.input_ids, use_cache=False).logits
            torch.testing.assert_close(logits, outputs["logits"], atol=5e-4, rtol=1e-4)
            loss(logits, torch.arange(4)).backward()
            names = dict(model.named_parameters())
        elif mode == "data":
            model = DistributedDataParallel(
                model, process_group=runtime.dense["replica"].get_group()
            ).eval()
            indices = torch.arange(runtime.rank * 2, (runtime.rank + 1) * 2)
            logits = model(tokens.input_ids[indices], use_cache=False).logits
            torch.testing.assert_close(logits, outputs["logits"][indices], atol=2e-5, rtol=2e-5)
            loss(logits, indices).backward()
            names = dict(model.module.named_parameters())
        else:
            width, vocabulary = model.config.hidden_size, model.config.vocab_size
            stage_model = LlamaStage(
                model, LayerPartition.balanced(model.config.num_hidden_layers, 2), runtime.rank
            )
            del model
            input_example = (
                tokens.input_ids[:2] if stage_model.first else torch.empty((2, 8, width))
            )
            output_example = torch.empty((2, 8, vocabulary if stage_model.last else width))
            stage = PipelineStage(
                stage_model,
                runtime.rank,
                2,
                runtime.device,
                input_args=input_example,
                output_args=output_example,
                group=runtime.dense["pipeline"].get_group(),
            )

            def pipeline_loss(logits, indices):
                return loss(logits, indices) * (len(indices) / 4)

            schedule = Schedule1F1B(
                stage, n_microbatches=2, loss_fn=pipeline_loss, scale_grads=False
            )
            result = (
                schedule.step(tokens.input_ids)
                if stage_model.first
                else schedule.step(target=torch.arange(4))
            )
            if stage_model.last:
                torch.testing.assert_close(result, outputs["logits"], atol=2e-5, rtol=2e-5)
            stage_model.synchronize_tied_gradients(
                runtime.pipeline_endpoints, bucket_bytes=16 * 1024**2, staging_bytes=128 * 1024**2
            )
            names = {}
            for name, parameter in stage_model.named_parameters():
                if name.startswith("layers."):
                    official = "model." + name
                elif name in ("embeddings.weight", "head.weight"):
                    official = "model.embed_tokens.weight"
                else:
                    official = "model." + name
                names[official] = parameter
            model = stage_model
        with safe_open(reference_dir / "gradients.safetensors", framework="pt") as expected:
            for name, parameter in names.items():
                gradient = (
                    parameter.grad.full_tensor()
                    if isinstance(parameter.grad, DTensor)
                    else parameter.grad
                )
                torch.testing.assert_close(
                    gradient, expected.get_tensor(name), atol=1e-5, rtol=1e-3, msg=f"{mode}: {name}"
                )
        optimizer = torch.optim.SGD(model.parameters(), lr=report["learning_rate"])
        optimizer.step()
        with safe_open(
            reference_dir / "updated-parameters.safetensors", framework="pt"
        ) as expected:
            for name, parameter in names.items():
                actual = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
                torch.testing.assert_close(
                    actual, expected.get_tensor(name), atol=1e-6, rtol=1e-5, msg=f"{mode}: {name}"
                )
        if runtime.rank == 0:
            print(f"{mode}: official logits, owned gradients, and update matched", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
