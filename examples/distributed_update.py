"""One supervised update on official weights with explicit parallelism selection."""

import argparse
import os
from pathlib import Path

import torch
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer

from dabble.data import TokenBatch
from dabble.distributed.fsdp import Precision, shard_model
from dabble.distributed.layout import LayerPartition, Parallelism
from dabble.distributed.pipeline_parallel import LlamaStage
from dabble.distributed.runtime import Limits, Runtime
from dabble.distributed.tensor_parallel import shard_llama_blocks
from dabble.models import load_model
from dabble.train.update import validate_gradients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--mode", required=True, choices=("data", "tensor", "pipeline", "fsdp"))
    parser.add_argument("--job-seconds", type=float, default=300)
    parser.add_argument("--collective-seconds", type=float, default=60)
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    layouts = {
        "data": Parallelism(replicas=world),
        "tensor": Parallelism(tensor=world),
        "pipeline": Parallelism(pipeline=world),
        "fsdp": Parallelism(shards=world),
    }
    with Runtime(
        layouts[args.mode],
        device=args.device,
        limits=Limits(args.collective_seconds, args.job_seconds),
        run_id=f"example-{args.mode}",
    ) as runtime:
        # Partition/shard before transferring the complete model onto an accelerator.
        model = load_model(args.model_dir, device=torch.device("cpu"))
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_dir, local_files_only=True, trust_remote_code=False
        )
        sequences = [
            tokenizer.encode(text)
            for text in ("The capital of France is Paris.", "The capital of Germany is Berlin.")
        ]
        tokens = TokenBatch.from_sequences(
            sequences, [1, 1], vocabulary_size=model.config.vocab_size, device=runtime.device
        )

        def objective(logits, rows):
            selected = TokenBatch(tokens.input_ids[rows], tokens.response_mask[rows])
            return selected.mean_response_loss(-selected.log_probabilities(logits, 1.0))

        if args.mode == "pipeline":
            width, vocabulary = model.config.hidden_size, model.config.vocab_size
            stage_number = runtime.dense["pipeline"].get_local_rank()
            stage_model = LlamaStage(
                model, LayerPartition.balanced(model.config.num_hidden_layers, world), stage_number
            )
            del model
            model = stage_model.to(runtime.device)
            length = tokens.input_ids.shape[1]
            inputs = (
                tokens.input_ids[:1]
                if model.first
                else torch.empty((1, length, width), device=runtime.device)
            )
            outputs = torch.empty(
                (1, length, vocabulary if model.last else width), device=runtime.device
            )
            stage = PipelineStage(
                model,
                stage_number,
                world,
                runtime.device,
                input_args=inputs,
                output_args=outputs,
                group=runtime.dense["pipeline"].get_group(),
            )

            # Each microbatch supplies its fraction of the complete response mean.
            def pipeline_objective(logits, rows):
                return objective(logits, rows) * (len(rows) / len(sequences))

            schedule = Schedule1F1B(
                stage, n_microbatches=2, loss_fn=pipeline_objective, scale_grads=False
            )
            arguments = (tokens.input_ids,) if model.first else ()
            target = torch.arange(2, device=runtime.device) if model.last else None
            schedule.step(*arguments, target=target)
            model.synchronize_tied_gradients(
                runtime.pipeline_endpoints, bucket_bytes=16 * 1024**2, staging_bytes=128 * 1024**2
            )
        else:
            if args.mode == "tensor":
                shard_llama_blocks(
                    tuple(model.model.layers),
                    runtime.dense["tensor"],
                    attention_heads=model.config.num_attention_heads,
                    key_value_heads=model.config.num_key_value_heads,
                )
                model = model.to(runtime.device)
            elif args.mode == "fsdp":
                model = shard_model(
                    model,
                    tuple(model.model.layers),
                    runtime.state["replica", "state_shard"],
                    precision=Precision(torch.float32, torch.float32, torch.float32),
                    reshard_after_forward=True,
                    offload_to_cpu=False,
                )
            else:
                model = DistributedDataParallel(
                    model.to(runtime.device), process_group=runtime.dense["replica"].get_group()
                ).eval()
            logits = model(tokens.input_ids, use_cache=False).logits
            objective(logits, torch.arange(2, device=runtime.device)).backward()
        validate_gradients(
            tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        optimizer.step()
        print(f"rank {runtime.rank}: {args.mode} update finished", flush=True)


if __name__ == "__main__":
    main()
