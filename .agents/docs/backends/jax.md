# JAX: compiled and sharded array programs

JAX is a future Dabble backend target for distributed GPU compute. It offers automatic differentiation and compiled numerical programs, with explicit ways to distribute arrays across devices. It is not restricted to TPUs, and it is not limited to data parallelism. Dabble has no JAX model or worker implementation today.

## First principles

A model is a calculation over arrays. **Automatic differentiation** traces how changing weights changes an output or loss. **Compilation** combines operations into an executable suited to the target hardware. **Sharding** describes which device owns which part of an array.

A device **mesh** names groups of devices, such as a data axis and a model axis. A `PartitionSpec` maps array dimensions to those axes. For an eight-device mesh arranged as two data groups of four model shards, one array might split examples over the data axis and another split a matrix over the model axis. Unused mesh axes can mean replication; inspect the actual layout rather than assume every array is divided eight ways. See [JAX distributed arrays](https://docs.jax.dev/en/latest/parallel.html).

This makes data and tensor-style partitioning expressible without putting scheduling decisions into Dabble's domain types. Pipeline schedules and expert routing still require model-specific implementation; naming mesh axes does not implement those algorithms automatically.

## Fit to Dabble

The Python recipe owns task provenance, accepted batches, and update ordering. A future persistent controller service may track durable identities and publication status when there is an actual deployment requirement. A JAX adapter should own arrays, device meshes, executable caches, gradients, and optimizer state. A model library such as Flax can supply model definitions without becoming part of the domain API.

Start with one representative model and an explicit precision/sharding contract. Reuse the same input tokens, masks, advantages, and reduction rules used to check other backends. The benefit is changing model execution without changing the learning algorithm. The cost is another compute environment and a boundary whose buffer ownership, errors, cancellation, and versioning must be tested.

Keep random-number state explicit and distinguish streams for different workers or samples. Independent workers should not accidentally repeat the same stochastic choices. When checkpointing is introduced, random state belongs with model/optimizer state and data position.

## Compilation and measurement

Compiling many sequence shapes can increase startup time and executable-cache memory. Grouping lengths into a bounded set of shape buckets can reduce recompilation but adds padding; masks must prevent that padding from entering the loss. Choose buckets from actual workload lengths, and report padding overhead alongside useful tokens per second.

JAX dispatch is asynchronous. Measuring the time it takes to submit a calculation can greatly understate execution time. Warm up compilation, wait for results with the appropriate completion operation such as `block_until_ready`, and measure compile time separately from steady-state compute. See [JAX asynchronous dispatch](https://docs.jax.dev/en/latest/async_dispatch.html).

Distributed participants must run compatible collectives in a compatible order. A host process returning from a dispatch is not evidence that all devices completed an update. Supervised workers and explicit deadlines remain necessary; cancellation at the controller cannot be assumed to interrupt an already running device executable safely.

## Tradeoffs and acceptance

Compilation can reduce overhead and optimize a stable numerical workload. Highly variable shapes, repeated host/device conversion, or unsupported operators can erase those gains. Inspect execution traces and memory rather than assuming that a compiled program is automatically fastest. Buffer donation or reuse is safe only when the previous owner will not read the buffer again, including during concurrent weight publication.

Validate fixed-token forward results, a backward pass, and one complete update before scaling the mesh. Then compare distributed loss reduction and exported weights with the same single-device calculation. A CPU JAX check can validate array semantics, but cannot establish NVIDIA kernel support, network behavior, or distributed throughput. The [MLX guide](mlx.md) covers a separate Apple Silicon option for local smaller-model execution.

Use [new model support](../new_model_support.md) and [weight synchronization](../weight_sync.md) as shared acceptance contracts. Record pinned JAX/compiler/model-library versions when an adapter is implemented; these conceptual examples do not introduce Dabble configuration fields.
