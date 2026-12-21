# Scaling LLM Inference: A Backend Developer's Guide to Concurrency

## 1. The Anatomy of a Prompt and the Prefill Phase

For a backend developer accustomed to handling thousands of concurrent HTTP requests, Large Language Model (LLM) inference can initially appear monolithic. The model looks like a single black box that swallows text and spits out answers. To understand how servers scale this black box to serve 1,600 concurrent users, we must first dismantle the input. LLMs do not process raw strings; they process **tokens**.

A token is a sub-word unit derived from the model’s specific tokenizer. For the running example `"What is 2+2?"`, a modern tokenizer typically produces four distinct tokens: `What`, ` is`, ` 2+`, and `2?`. Each of these text fragments maps to a unique integer ID within the model’s vocabulary.

### The Prefill Mechanism

When the server receives this request, the first phase is **prefill** (also known as the prefilling stage). The model loads its full **Transformer** architecture weights into high-bandwidth memory (HBM). The core operation here involves passing the sequence of integer IDs through the model's transformer layers.

In each layer, the attention mechanism performs dense matrix multiplications. With a typical **hidden dimension size of 4096** for modern mid-sized models, the system performs a series of matrix multiplications with dimensions roughly $N \times 4096$ (where $N$ is the sequence length). Because the input sequence is known in its entirety, the server can process these tokens in a highly parallelized fashion. 

From a backend perspective, prefill is the LLM equivalent of a heavy, stateful database query. The model must ingest the entire prompt in a single pass. During this phase, the model calculates the initial attention states and internal representations for the entire input sequence at once.

### The Critical Metric: Time to First Token

The primary Key Performance Indicator (KPI) for the prefill phase is **Time to First Token** (TTFT). TTFT measures the exact duration from the moment the API server receives the JSON request to the moment the very first character of the response is ready to be streamed to the client.

Because the entire prompt is processed at once, prefill is heavily **compute-bound**. The GPU's Tensor cores are fully saturated, executing mathematically parallel operations across the sequence length. This makes the prefill phase highly optimizable: since the computation is independent of the previous token, you can theoretically process a 10-token prompt and a 1,000-token prompt in the exact same number of sequential execution steps, albeit with more total mathematical operations. This parallelizability is the first key to scaling concurrency, though the subsequent phase introduces a fundamentally different computational bottleneck.

## 2. Sequential Decoding and the Stochastic Nature of Generation

With the initial states computed and the first token `=` produced during the parallelized prefill, the model transitions into the **decode phase**. This is where the fundamental nature of Large Language Models (LLMs) imposes a significant architectural constraint on your backend infrastructure. Unlike traditional API calls that might compute a complete JSON response in one shot, an LLM generates text autoregressively. It produces the response token by token, in a strictly sequential manner.

Let’s return to our running example: the prompt `"What is 2+2?"`. After the prefill phase successfully predicted the `=` token, the model now needs to determine the next character. To do this, it takes the `=` token as input and processes it alongside the entire sequence history (`What`, ` is`, `2+`, `2?`). It is crucial to understand that this step cannot happen in parallel with the prediction of the next token. The prediction of the character `4` depends entirely on the output of the previous step. You cannot know if the next token is `4` or `2` until the model has fully resolved that the previous token was indeed `=`.

### The Probability Distribution

Inside the model, this sequence of tokens is transformed into a high-dimensional vector representing the current state of the sequence. At the final layer of the Transformer architecture, this vector is projected into the model’s vocabulary space, producing a set of raw scores known as **logits**. Each logit corresponds to a specific token in the vocabulary and represents the model's unnormalized confidence that this token is the correct next choice.

These logits are raw numbers and must be converted into a probability distribution. The standard approach uses the Softmax function, which converts the logits into probabilities that sum to 1. For the `=` token, the model might assign a very high probability to `4`, a low probability to `5`, and a near-zero probability to tokens like `the`.

### Sampling Strategies

The final step in the decode cycle is **sampling**, which determines the actual next token to select. This is where user-facing behavior often diverges from pure mathematical certainty.

1.  **Temperature**: This parameter controls the "sharpness" of the probability distribution. If you set `temperature=0.0`, the server performs **greedy decoding**. It simply picks the token with the highest probability. In our `2+2` example, this would deterministically yield `4`. However, for creative tasks, you might set `temperature=0.7`. This flattens the probability curve, allowing less likely tokens (like `5` or `six`) to be selected.
2.  **Top-p (Nucleus Sampling)**: This technique restricts the candidate pool to the smallest set of top tokens whose cumulative probability exceeds a threshold, p. If `top_p` is 0.9, the model ignores the bottom 10% of likely tokens entirely, preventing nonsensical outputs while still allowing randomness.

### The Latency Bottleneck

From a system design perspective, the decode phase is fundamentally **latency-bound**. Because the prediction of token $N$ relies entirely on the output of token $N-1$, the computation is impossible to parallelize within a single user's sequence. If you allow a `Generation Length` of 2048 tokens, the server must execute 2048 separate, sequential forward passes through the neural network for that single user.

This sequential dependency is the primary reason why LLMs cannot scale concurrency using standard multi-threading techniques. A CPU can context-switch between threads, but a GPU cannot arbitrarily reorder the dependency chain of a transformer model without altering the mathematical output. Each user requires a dedicated, sequential execution path for every token they request. This creates a direct correlation between the desired response length and the total latency budget. The longer the text the model is allowed to generate, the longer the user is locked into a sequential dependency chain that blocks the GPU's compute units from efficiently handling other independent operations for that specific thread.

## 3. The KV Cache and the Memory Wall

You might wonder why the sequential decode phase we just discussed is so computationally expensive for a single user, yet so efficient in practice. The answer lies in a critical optimization known as the Key-Value (KV) cache. To understand why we need it, imagine if the model did not have a memory of its previous steps. If you were generating the 100th token of a response, the model would need to re-attend to all 99 preceding tokens to calculate attention scores. Doing this from scratch for every single new token results in quadratic time complexity, $O(N^2)$, for a sequence of length $N$. This would make generating long responses prohibitively slow.

The KV cache eliminates this redundant computation. During the prefill phase, as the model processes the prompt `"What is 2+2?"`, it calculates the Key ($K$) and Value ($V$) tensors for every token in the prompt. Instead of discarding them, the model stores these tensors in a fixed-size buffer for each transformer layer. When the decode phase begins, the model only computes the $K$ and $V$ for the *current* token (e.g., `=`). It then retrieves the cached $K$ and $V$ from all previous tokens (the prompt tokens) to compute the attention output. This reduces the attention operation for a single decode step from $O(N)$ to effectively $O(1)$ relative to the history, as the history lookup is a memory read rather than a re-computation.

### The Memory Bottleneck

While this optimization saves massive amounts of compute, it comes at a steep price: memory. The KV cache grows linearly with the sequence length. For a 13B parameter model, the memory footprint per user is determined by the formula:

$$ \text{Memory} = 2 \times \text{Batch} \times \text{Heads} \times \text{Layers} \times \text{Dim} \times \text{Precision (bytes)} $$

Let’s apply this to a concrete scenario. Assume a standard transformer configuration where the hidden dimension ($\text{Dim}$) is 4096, and we have 32 layers. Using 16-bit floating point precision (2 bytes), the memory usage per token per user is significant. For a typical context window of 2048 tokens, a single user consumes approximately **2.5GB** of GPU memory just for their KV cache.

This is where the "Memory Wall" becomes the hard limit for concurrency. If you have 1,600 concurrent users, each with a 2048-token context, the total memory requirement for the KV caches alone is:

$$ 1,600 \text{ users} \times 2.5 \text{ GB/user} = 4 \text{ TB} $$

A single high-end GPU (like an H100) has 80GB of HBM. To serve 1,600 users at full context capacity, you would need 50 such GPUs, purely for storing the KV caches, plus additional GPUs for the model weights themselves.

This reality dictates backend architecture. The bottleneck for concurrency is not always raw FLOPS (floating-point operations per second); it is often memory bandwidth and capacity. The KV cache is a stateful resource that must be allocated per user. As seen in our running example, the cache grew from the prompt tokens (`What`, ` is`, ` 2+`, `2?`) to the generated token (`=`), and continues to grow with every subsequent token (like `4`) until the **Generation Length** limit is reached or the user stops. Every new token appends two 4096-dimensional vectors (K and V) to the per-layer cache.

Therefore, scaling LLM inference is less about writing faster code and more about managing a shared, finite memory resource. The 4TB constraint means that naive scaling is impossible. We cannot simply add more users until the GPU is 100% busy in compute time; we hit the memory ceiling long before we hit the compute ceiling. This forces us to look at system-level optimizations that allow users to share these memory-bound resources efficiently, a topic we will address in the next section by looking

## 4. Batching Strategies and Speculative Decoding

Now that we understand the computational cost of processing a prompt (prefill) and the sequential bottleneck of generating answers (decode), we face a scaling challenge. If you serve 1600 users by processing them one by one, the GPU sits idle for the majority of the time, waiting for the next user’s request to arrive. To saturate the compute units, we must group these requests together. This is **batching**.

In a naive **static batching** approach, you might wait until you have 1600 requests, pad all their inputs to the same length, and process them together. This is inefficient because shorter prompts like `"What is 2+2?"` waste cycles padding to match a long code-generation prompt. Modern inference servers use **Continuous Batching** (often called Orca-style batching). Here, the scheduler acts like a dynamic queue. As soon as a user’s generation finishes (e.g., the `4` token is generated and the sequence stops), that user is removed from the active batch, and a new user is inserted. The GPU kernel launches a single massive matrix multiplication covering all active sequences. Whether a sequence is in its 5th token or its 500th, it shares the same compute kernel launch. This maximizes GPU utilization, allowing the server to handle the 1600-concurrent-user load without idle cycles.

### Breaking the Sequential Bottleneck with Speculative Decoding

Even with perfect batching, the decode phase remains a latency bottleneck. A 13B parameter model must perform a full forward pass for every single token. **Speculative decoding** addresses this by breaking the sequential dependency using a smaller, faster "draft" model.

The process works as follows:
1.  **Drafting:** The small model (e.g., a 1B parameter variant) runs autoregressively to propose the next 4 tokens. For our example, it might guess: `" 4"`, `"!"`, `" The"`, `" answer"`.
2.  **Verification:** The large target model (13B) takes these 4 proposed tokens and the current context, and performs a *single* parallel forward pass (similar to a mini-prefill). This verifies all 4 tokens simultaneously.
3.  **Acceptance/Rejection:** If the large model agrees with the first 3 tokens, those 3 are accepted. If it disagrees on the 4th, only the first 3 are kept (or 1 if it disagrees on the first).

For a simple, high-confidence prompt like `"What is 2+2?"`, the draft model is likely to be correct. The 13B model accepts `" 4"`, `"!"`, `" The"`, and `" answer"` in one go. Instead of 4 sequential decode steps (4 kernel launches), we paid the cost of 1 verification pass (1 kernel launch).

This technique effectively amortizes the heavy compute cost of the large model. For simple prompts where the draft model has high accuracy, this can double or triple throughput. However, for complex, unpredictable outputs, the draft model may guess incorrectly, wasting the verification step and forcing the system to fall back to standard sequential decoding. This introduces variance in latency, a trade-off backend engineers must monitor closely alongside the 4TB memory constraint established earlier.