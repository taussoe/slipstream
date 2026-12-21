# Scaling LLM Inference: A Backend Developer's Guide to Concurrency

## 1. The Anatomy of a Prompt and the Prefill Phase

To a backend developer accustomed to synchronous REST calls or asynchronous event processing, a Large Language Model (LLM) initially appears to be a monolithic function: you send a string, and a string returns. However, treating the model as a black box obscures the computational reality that dictates server capacity. To understand how a server scales to 1,600 concurrent users, we must first decompose the input into its atomic unit of processing: the **token**.

In traditional programming, the minimum unit of data is a byte or a character. In the world of Transformers, the minimum unit is a sub-word fragment. The text does not enter the model as a raw string. Instead, a tokenizer converts the human-readable prompt into a sequence of integers, known as token IDs. For a concrete example, consider the prompt `"What is 2+2?"`. Depending on the specific tokenizer, this might be broken down into discrete tokens such as `["What", " is", " 2", "+", "2", "?"]`. Each of these fragments is mapped to a unique ID in a vocabulary, often containing 32,000 to over 100,000 entries.

Once the text is converted into this sequence of IDs, the first phase of execution begins: **Prefill**.

### The Parallel Processing of the Prompt

The Prefill phase is the first time the model "sees" the user's context. In a Transformer architecture, this is a compute-bound operation. It is highly parallelizable, much like a matrix multiplication kernel in standard linear algebra. The model takes the entire sequence of token IDs and embeds them into high-dimensional vectors. Assuming a model with a **hidden dimension size of 4096**, each token is converted into a 4096-dimensional vector of floats.

The core of the Transformer is the attention mechanism, which allows tokens to "look at" other tokens in the sequence. During prefill, the model processes all tokens in the prompt simultaneously. It is not checking the third word and *then* the fourth; it is calculating the relationships between all words in the sequence in parallel. This is akin to a database performing a full table scan with indexed joins; every row is touched, and every relationship is computed in one large, efficient batch operation.

For our running example, `"What is 2+2?"`, the model ingests all 6 tokens at once. It computes internal representations for "What" based on "is", "2", "+", "2", and "?". It does the same for every other token, using a sliding window of attention heads. This phase is computationally expensive because the computational cost scales quadratically with the length of the prompt. If you double the prompt length, the computation time doesn't just double; it roughly quadruples.

### Time to First Token (TTFT)

For a developer monitoring system performance, the most critical metric during this phase is **Time to First Token (TTFT)**. TTFT measures the latency between the moment the user hits "Send" and the moment the model outputs the very first character of its response.

Because prefill is compute-bound, TTFT is heavily dependent on the raw floating-point operations per second (FLOPS) available on the GPU. The server must complete the massive matrix multiplications required to embed and attend to the entire prompt before it can generate any output. In a high-concurrency environment, if 1,600 users submit long prompts simultaneously, the GPUs are saturated with these compute-heavy prefill operations.

It is crucial to distinguish this phase from what comes next. Prefill is a bulk operation. It creates the necessary state for the model to begin understanding the context, but it does not produce the answer itself. It simply prepares the machine to *start* thinking. The output of the prefill phase is not a generated token; it is the initial internal state of the model for every token in the prompt. This state is the prerequisite for the next step, where the model begins the arduous, sequential task of generating the response one piece at a time.

## 2. Sequential Decoding and the Stochastic Nature of Generation

Now that the server has processed your initial request and computed the initial state for the input prompt `'What is 2+2?'`, we enter the most critical and computationally distinct phase of inference: the **Decode** phase. While the prefill phase is about reading, the decode phase is about writing. And unlike a traditional database write, where a row is committed atomically, an LLM must write its response one character at a time, in a strictly sequential manner.

To understand why this is so difficult to parallelize, you must understand the autoregressive nature of the Transformer architecture. The model does not know the future. It can only predict the next token based on the history of everything that came before it. This means that step 2 depends entirely on the output of step 1. You cannot generate the third word of a sentence before you have finalized the second word, because the third word’s context *is* the second word.

Let us return to our running example: `'What is 2+2?'`. During prefill, the model processed this string and computed the internal representations. Now, the model looks at this history and asks: "Given this context, what is the most likely next token?" The model outputs a vector of raw scores called **logits**. These logits are not probabilities yet; they are unnormalized scores for every token in the vocabulary. If the vocabulary size is 100,000 tokens, the model produces 100,000 floating-point numbers at this step.

These raw scores are then passed through a Softmax function, which converts them into a probability distribution. The sum of these probabilities is 1.0. For the prompt `'What is 2+2?'`, the model might assign a high probability to the token `'='`, a moderate probability to `' ='` (with a space), and a very low probability to `'2'`. The system now needs a strategy to choose which token to actually emit. This is where **Sampling Strategies** come into play.

The most common parameter here is **Temperature**. Temperature is a mathematical divisor applied to the logits before the Softmax function.
*   **Temperature = 0.0**: This is **Greedy Decoding**. The model simply picks the token with the highest probability. For `'What is 2+2?'`, the model is mathematically guaranteed to pick `'='` (or whatever the highest score is). This is deterministic. If you run the same request 1,000 times, you will get the exact same output every time.
*   **Temperature = 0.7**: This is common for creative tasks. The raw scores are divided by 0.7, which effectively "sharpens" the distribution, but since we are dealing with probabilities, the impact is more about how flat the distribution is. Actually, a lower temperature (<1.0) makes the distribution *sharper* (more confident), while a higher temperature (>1.0) makes it *flatter* (more random).
    *   *Correction for Developer Intuition*: In standard implementations, Temperature is often applied as a scaling factor to the logits *before* Softmax. $P_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$.
    *   If **T=0.0** (approaching 0), the exponent with the highest logit dominates, and the probability approaches 1.0 for that single token. This is deterministic greedy search.
    *   If **T=0.7** (typically $0 < T < 1$), the model is "confident." It is more likely to pick the most probable token, but there is still a small chance it might pick the second or third most probable.
    *   If **T=1.2**, the distribution becomes flatter. The model is "creative." It is more likely to pick unexpected tokens, which can lead to more diverse, but potentially less coherent, answers.

For our specific example `'What is 2+2?'`, a developer might prefer **Temperature = 0.0** (Greedy) to ensure factual accuracy. However, for a chatbot asking for a poem, **Temperature = 0.7** introduces randomness. This randomness is not a bug; it is a feature that prevents the model from looping in repetitive, boring patterns.

Another critical parameter is **Top-P** (Nucleus Sampling). Instead of picking from the entire 100,000-token vocabulary, Top-P restricts the pool to the smallest set of tokens whose cumulative probability exceeds a threshold $P$. If $P=0.9$, the model ignores the 10% of least likely tokens (like random emojis or rare archaic words) and samples from the remaining 90%. This prevents the model from outputting nonsensical "hallucinations" that have a tiny, non-zero probability but are technically possible.

### The Latency Bottleneck

The decode phase is fundamentally different from the prefill phase in terms of bottleneck type.
*   **Prefill**: **Compute-Bound**. The GPU is saturated by math operations (FLOPs).
*   **Decode**: **Latency-Bound / Memory-Bound**. The GPU is idle.

Why is the GPU idle during decode? Because you are processing only 1 token at a time (for a single user). To generate the next token, the GPU must read the model’s 26 billion parameters (for a 13B model) from memory, apply them to the 1 new token, and write the results. This is a massive amount of data movement (I/O) for a tiny amount of computation. The GPU cores are fast, but memory bandwidth is the limiting factor. The GPU spends 90% of its time waiting for data to move from VRAM to the compute registers.

This is why the decode phase is strictly **sequential** and **cannot be parallelized** within a single user's sequence. You cannot generate the 100th token of a 100-token response in parallel with the 99th token, because the 99th token doesn't exist yet. The system is trapped in a dependency chain.

This leads us to the next critical concept: the **KV Cache**. Without a specific memory management technique, this sequential generation would be computationally impossible for long responses. In Part 3, we will explore how the system avoids recomputing the entire history for every single new token by utilizing this cache.

## 3. The KV Cache and the Memory Wall

To understand why serving 1,600 concurrent users is a memory problem rather than just a compute problem, we must look under the hood of the Transformer architecture. In Part 2, we established that the decode phase is sequential: to generate the next token, the model must attend to every token that came before it. If the model were to re-calculate the internal "attention" representations for the entire history of the conversation (the prompt plus all previously generated tokens) at every single decoding step, the computational cost would scale quadratically with the sequence length. This is denoted as $O(N^2)$, where $N$ is the number of tokens. For a long conversation, recomputing attention for the first token at step 1,000 would be prohibitively expensive and redundant, as those states haven't changed.

The solution to this inefficiency is the **Key-Value (KV) Cache**. During the prefill phase described in Part 1, as the model processes the prompt `"What is 2+2?"`, it computes two critical vectors for every token in the sequence: the **Key** ($K$) and the **Value** ($V$). The Key represents how much attention to pay to this token from other tokens, and the Value represents the information contained within that token. Instead of discarding these vectors after computing the first hidden state, the inference server stores them in a dedicated memory region on the GPU. This collection of stored $K$ and $V$ vectors for all layers of the model constitutes the KV cache.

When the model moves to the decode phase to generate the first new token, say `" ="`, it only needs to compute the $Q$, $K$, and $V$ for this single new token. It then retrieves the $K$ and $V$ of the entire history from the cache. The attention mechanism performs a dot product between the new query vector and the cached key vectors to determine relevance. This reduces the per-step computation from $O(N^2)$ to $O(N)$, making real-time inference feasible.

However, this optimization comes at a steep price: memory. The KV cache is not a transient structure that disappears; it is a **fixed-size buffer per layer** that persists for the duration of the user’s session. Every time the model generates a new token, the cache grows. In our running example, once the model generates `" ="`, a new pair of Key and Value vectors is appended to the cache. When it subsequently generates `" 4"`, another pair is added. The cache is a monotonically increasing data structure that scales linearly with the total sequence length (prompt length + generated length).

For a backend developer, the critical insight is that **memory capacity, not just GPU compute speed, dictates the maximum number of concurrent users**. The amount of VRAM required to hold the KV cache for a single user can be estimated using the following formula:

$$ \text{Memory (Bytes)} = 2 \times \text{Batch Size} \times \text{Num Heads} \times \text{Num Layers} \times \text{Hidden Dim} \times \text{Precision (Bytes)} $$

The factor of 2 accounts for both the Key and Value tensors. The `Batch Size` here refers to the sequence length (number of tokens), not the number of users, as each user maintains their own isolated cache slice.

Let us apply this to a concrete hardware scenario. Consider a 13-billion parameter model, which is a common size for high-performance inference. Such a model typically features 40 layers, 40 attention heads, and a hidden dimension of 4096. Assuming we use 16-bit floating-point precision (FP16) to save space (2 bytes per parameter), let us calculate the memory footprint for a single user with a **2048-token context window** (a mix of prompt and generation).

$$ \text{Memory} = 2 \times 2048 \times 40 \times 40 \times 4096 \times 2 \text{ bytes} $$

$$ \text{Memory} \approx 2.7 \times 10^9 \text{ bytes} \approx 2.5 \text{ GB} $$

This means a single active user conversation consumes approximately **2.5 GB of VRAM** purely for the KV cache, independent of the model weights themselves. The model weights for a 13B model also require significant memory (roughly 26 GB in FP16), but the KV cache is the dynamic bottleneck.

Now, consider the requirement to support **1,600 concurrent users**.

$$ 1,600 \text{ users} \times 2.5 \text{ GB/user} = 4,000 \text{ GB} = 4 \text{ TB} $$

A single high-end GPU (like an NVIDIA A100 or H100) typically has 80 GB of VRAM. Even if we ignore the memory needed for model weights, activations, and CUDA overhead, 80 GB can only support roughly 32 concurrent users with a 2,048-token context ($80 / 2.5 = 32$). To serve 1,600 users, you would theoretically need 1,600 / 32 = 50 such GPUs just for the KV cache, plus additional capacity for the model weights and overhead.

This establishes the **Memory Wall**: the server runs out of memory long before it runs out of compute cycles. In a traditional web server, adding more CPU cores often allows you to handle more concurrent connections. In LLM inference, adding more compute helps process the *prefill* phase (Part 1), but it does nothing for the *decode* phase (Part 2) if you lack the memory to hold the KV caches for those users. If a user’s context window extends to 4,096 tokens, the memory per user doubles to 5 GB, halving your capacity to 16 concurrent users per GPU.

This constraint forces a hard architectural decision: the inference server cannot simply queue 1,600 requests and process them sequentially without exceeding physical VRAM limits. The system must implement sophisticated memory management techniques to fit this many users onto the available hardware. This is not achieved by buying more powerful CPUs, but by orchestrating how the GPU memory is allocated and shared. The KV cache is the largest dynamic consumer of memory, and its lifecycle is tied to the active batch. If the cache for 1,600 users cannot fit in VRAM, the server cannot accept the 1,601st user, leading to queueing or rejection. The next part, Batching Strategies, will explore how inference servers overcome this static allocation problem by dynamically managing these memory blocks, ensuring that idle cache space is immediately reclaimed for new incoming requests.

## 4. Batching Strategies and Speculative Decoding

Now that we understand the sequential bottleneck of decoding (Part 2) and the hard ceiling of VRAM imposed by the KV cache (Part 3), the next challenge is orchestration. How does a single inference server handle 1,600 concurrent users when the hardware is so constrained? The answer lies in maximizing GPU utilization through sophisticated batching and, in some cases, altering the decoding strategy itself.

### The Art of Batching

A standard GPU is a massively parallel device. It wants to perform the same operation on thousands of different data points simultaneously. If you send a single user’s request to the model, you are using perhaps 1% of the GPU’s core capacity. The vast majority of the compute cores sit idle. To saturate the hardware, we must group multiple users into a single **batch**.

In a naive **static batching** approach, the server waits until it has 1,600 requests lined up, or waits until a fixed timeout expires, and then processes them all together. This is inefficient. If 1,599 users are done generating and one is stuck in a long generation, the entire batch is held up by the slowest member. Worse, to fit into a fixed batch size, shorter prompts must be "padded" with meaningless tokens, wasting memory bandwidth on empty vectors.

Modern LLM inference servers (like vLLM or HuggingFace TGI) utilize **Continuous Batching** (also known as In-flight Batching, popularized by the Orca paper). This is fundamentally different from static batching. In continuous batching, the scheduler maintains a dynamic list of active requests. As soon as a user’s request finishes (reaches `Generation Length` or a stop token), that request is removed from the active batch. Simultaneously, a new request from the queue is inserted and immediately begins processing, often starting with its prefill phase while other users are in their decode phase.

This allows the server to maintain high GPU occupancy regardless of the variance in prompt or response lengths. For our 1,600-user scenario, the server isn't treating them as 1,600 identical streams. It is treating them as a fluid pool of prefill-bound tasks (compute-heavy) and decode-bound tasks (memory-bandwidth-heavy). The scheduler dynamically balances these, ensuring that the memory bandwidth from the decode phase overlaps with the compute power used by new prefill phases, smoothing out the resource demand.

### Speculative Decoding: Breaking the Sequential Chain

Even with perfect batching, each individual user is still limited by the sequential nature of token generation described in Part 2. If a user expects a 1,000-token response, the server must perform 1,000 sequential decode steps. Each step is bounded by memory bandwidth (fetching the KV cache) rather than raw compute power, a phenomenon known as being "memory-bound."

**Speculative Decoding** offers a way to break this sequence for throughput-critical applications. The concept is analogous to branch prediction in CPUs or optimistic locking in databases.

1.  **The Draft**: A much smaller, cheaper "draft" model (e.g., a 1B parameter model) generates a sequence of $K$ future tokens rapidly. It is fast because it is small and fits entirely in the GPU’s L2 cache.
2.  **The Verification**: The large, high-quality target model (the 13B or larger model serving your users) takes these $K$ guessed tokens and the previous context, and runs a single forward pass (essentially a mini-prefill) to verify them in parallel.
3.  **The Accept/Reject**:
    *   If the target model agrees with the draft model’s top choice for all $K$ tokens, all $K$ tokens are accepted. The server has advanced the user’s state by $K$ tokens in the time it normally takes to generate 1.
    *   If the target model disagrees at step $M$ (where $M < K$), the tokens up to $M$ are accepted, the divergent token is corrected by the target model, and the remaining speculative tokens are discarded.

### Impact on Throughput and Latency

Let’s apply this to our running example: `"What is 2+2?"`. The expected output is simple and deterministic: `["=", " ", "4"]`.

In standard decoding, the server performs 3 sequential decode steps. Each step involves fetching the KV cache from VRAM. This is expensive and slow.

With Speculative Decoding (assuming a draft model proposes 4 tokens: `["=", " ", "4", "."]`):
1.  The small model guesses `["=", " ", "4", "."]`.
2.  The large model verifies them in **1** parallel pass (similar to a prefill).
3.  The large model accepts `"="`, `" "`, `"4"` (and likely rejects or stops at `"."` depending on the stop condition).
4.  The cost was 1 verification pass + 1 draft generation pass (which is cheap).

For predictable, repetitive, or factual answers (like math results or code completions), the acceptance rate is often near 100%. This effectively reduces the sequential latency by a factor equal to the speculation length. If the draft model guesses 4 tokens, you are 4x faster.

However, this optimization is not free.
*   **Throughput**: Significantly increased. More tokens are generated per second per GPU, meaning you can serve more of those 1,600 concurrent users with the same hardware.
*   **Latency Variance**: For predictable prompts, latency drops. For complex, creative, or uncertain prompts, the draft model’s guesses will be frequently rejected. In these cases, you pay the cost of the draft generation *plus* the verification, potentially increasing latency slightly compared to standard decoding.

### Conclusion

Serving 1,600 concurrent users on an LLM backend is a systems engineering challenge where memory bandwidth and VRAM capacity are the primary constraints, not just raw FLOPS.

1.  **Prefill** establishes the context and is parallelizable, driving **TTFT**.
2.  **Decoding** is sequential and stochastic, driven by **logits** and **sampling**, and is latency-bound.
3.  The **KV Cache** removes the $O(N^2)$ compute bottleneck but introduces a linear memory bottleneck, where VRAM capacity limits the number of concurrent sessions.
4.  **Continuous Batching** and **Speculative Decoding** are the critical levers to orchestrate these resources, transforming a theoretically impossible 1,600-user load into a manageable, high-throughput service by maximizing hardware saturation and parallelizing verification steps.