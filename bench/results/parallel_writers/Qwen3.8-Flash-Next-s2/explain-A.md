# The Anatomy of an LLM Server: A Backend Engineer’s Guide to Concurrency

As a software developer, you are used to thinking about servers in terms of request-response cycles, thread pools, and connection limits. You might imagine a server handling 10,000 users by simply accepting 10,000 TCP connections, spinning up a lightweight thread or coroutine for each, and serving static data or fast database queries.

When you look at a Large Language Model (LLM) server, that mental model breaks down completely. LLM inference is not I/O-bound; it is aggressively compute-bound and, more critically, **memory-bound**.

To understand how a single GPU serves 100+ concurrent users without crashing or slowing to a crawl, we need to dismantle the inference process. We will follow one specific request, `User A`, from the moment they hit "Enter" to the moment they receive the last token, and see how the server juggles this alongside `User B` through `User Z`.

## 1. The Unit of Work: Tokens and Prefill

First, we must define what the server is actually processing. An LLM does not process text strings. It processes **tokens**.

A token is a semantic unit, usually a sub-word fragment. The string `"machine learning"` might be two tokens: `["machine", " learning"]`. The string `"unbelievable"` might be three: `["un", "believ", "able"]`.

When `User A` sends a prompt: *"Explain how to reverse a linked list in Python,"* the tokenizer (a separate, lightweight process) converts this text into a sequence of integer IDs.

### The Prefill Phase
The first step in inference is **Prefill** (or Pre-filling). The model must ingest the entire prompt sequence and calculate the internal states (Key and Value vectors) for every single token in that prompt.

In traditional backend terms, this is like a massive, synchronous database query that scans the entire history table. The GPU’s Tensor Cores engage in a heavy matrix multiplication. The model takes the input embeddings, passes them through 32, 40, or 80 transformer layers, and for each layer, it computes attention.

Attention is the mechanism where each token looks at all previous tokens to determine context. Because the model is not yet generating output, it can process all 20, 50, or 2,000 tokens of the prompt **in parallel**. This allows the GPU to fully utilize its parallel architecture. This phase is fast but computationally dense.

## 2. The Generation Loop: Decode and Sampling

Once the prompt is digested, the server enters the **Decode** phase. This is where the illusion of "typing" happens.

The model is now an autoregressive generator. It must predict the next token. However, unlike the prefill phase, it can only process **one** token at a time. Why? Because to predict the 101st token, the model needs the internal state of the 100th token. You cannot parallelize the 101st token until the 100th is finalized.

This is the bottleneck. If `User A` wants a 500-token answer, the GPU must run the full model 500 times sequentially.

### Sampling
During each decode step, the model does not output a single hard answer. It outputs a **probability distribution** over its entire vocabulary (e.g., 128,000 possible next tokens). The logit vector is normalized into probabilities.

If the model is "Temperature 0" (greedy), it picks the token with the highest probability. If it is "Temperature 1" (sampling), it uses a stochastic algorithm (like Top-K or Nucleus Sampling) to randomly select a token based on the probability curve.

For `User A`, the first decode step might produce the token `"To"`.
The second step uses `"To"` as the new context and produces `" reverse"`.
The third step uses `"To reverse"` and produces `" a"`.

Notice the pattern: The context grows. The computational load for step $N$ depends on the complexity of the prompt plus all $N-1$ generated tokens.

## 3. The Memory Bottleneck: The KV Cache

If the model had to re-process the entire context from scratch for every single token generation, it would be impossibly slow. If your prompt was 100 tokens long and you generated 500 more, the 500th step would require re-calculating attention for the first 100 prompt tokens, 500 times. This is $O(N^2)$ complexity, which is prohibitive.

To solve this, we use the **KV Cache**.

### What is it?
In the attention mechanism, each token in the past is projected into two vectors: a **Key** (K) and a **Value** (V). To attend to a past token, the model uses the current token’s Query (Q) vector against the past tokens’ Key vectors to get attention scores, and then aggregates the past tokens’ Value vectors.

Because the attention weights for previous tokens are fixed once those tokens have been processed, we can **cache** their K and V vectors.

For `User A`, after Prefill, the server has computed the K and V tensors for all prompt tokens. When it generates the first output token, it saves the K and V for that new token. When it generates the second output token, it saves the K and V for *that* token.

### The Concurrency Problem
Here is where the server engineer’s nightmare begins. The KV Cache lives in **GPU VRAM** (HBM - High Bandwidth Memory).

The size of the KV cache is calculated as:
$$ \text{Memory} = \text{Num Layers} \times \text{Num Heads} \times \text{Head Dim} \times \text{Sequence Length} \times 2 (\text{K and V}) \times \text{Batch Size} $$

Let's use a concrete, running example to see why this is a problem.

**Scenario:**
- We are running a 70 Billion parameter model.
- This model has 80 layers.
- It uses 80 attention heads (Grouped Query Attention reduces the actual KV heads to 8, but let's assume the worst case for simplicity, 1:1).
- The model uses BF16 (2 bytes) precision.

**The Request:**
- `User A` has a 2,000-token prompt and wants a 2,000-token completion. Total sequence length: 4,000.

**The Memory Cost for User A:**
The KV cache for a 4,000 token sequence is substantial. Depending on the exact dimensions (e.g., 4096 hidden size), a single 70B model request with 4k context might consume 20–40GB of VRAM.

An H100 GPU has 80GB of VRAM. After loading the model weights (which take ~40-70GB for a 70B model depending on quantization), you might have only 10-20GB left for the KV Cache.

This means this single GPU can **only** hold the KV cache for **one** concurrent user at 4,000 sequence length.

If you want to support 100 concurrent users, you don't need 100x the compute; you need 100x the memory to store the KV caches of 100 users at their current generation steps. This is why memory bandwidth and capacity are the hard limits on concurrency (batch size).

## 4. Throughput: Continuous Batching

If we have 100 requests, how do we run them?

### The Static Batching Trap
A naive implementation would take 10 users, wait until they all finish, and serve them together.
- `User 1` is answering a short question (50 tokens).
- `User 2` is answering a complex code generation task (2,000 tokens).

If we batch them statically, the GPU must run 2,000 decode steps. For the first 50 steps, all 10 users are busy. For the next 1,950 steps, 9 users are finished, but their slots in the batch are wasted, doing nothing. The GPU is sitting idle for those 9 slots.

### The Solution: Continuous Batching (Inflight Batching)
Modern serving engines (like vLLM, TensorRT-LLM, or HuggingFace TGI) use **Continuous Batching**.

The scheduler maintains a "waiting queue" and a "running batch" (limited by the number of KV cache blocks available).
1. At step $N$, the engine runs decode for the current active requests (e.g., 50 users).
2. At the very end of step $N$, the engine checks: **Which of the 50 active requests has just emitted an End-of-Sequence (EOS) token?**
3. If `User 1` finished, their KV cache is **freed**.
4. Immediately, the scheduler looks at the waiting queue, finds `User 101`, and **swaps** them into `User 1`'s empty batch slot.
5. It runs the **Prefill** step for `User 101` (which is compute-heavy but fast) to populate their KV cache.
6. Now, at step $N+1$, we have 50 active requests, 49 continuing decode, 1 freshly prefilled (which will now do decode).

This keeps the GPU's Tensor Cores saturated. The "batch" is a sliding window that dynamically changes composition every single token step.

## 5. Speculative Decoding: Breaking the Sequential Barrier

Continuous batching solves the scheduling problem, but it doesn't solve the fundamental bottleneck: **Decoding is sequential.** The GPU is massively parallel, but it is forced to do 1 token per step.

This is where **Speculative Decoding** (or EAGLE, Medusa) comes in. It is the closest thing to "branch prediction" in CPUs.

### The Concept
Instead of the main (large) model generating 1 token, a smaller, faster "draft" model (e.g., a 7B model) runs first.
The draft model runs 5 steps ahead, guessing the next 5 tokens: `["The", " function", " iterates", " over", " nodes"]`.

Then, the **main large model** verifies these 5 tokens in parallel.
- It takes the 5 draft tokens and runs them through the main model.
- Because of the way attention and KV cache appending works, the main model can verify 5 tokens in the time it usually takes to generate 1 or 2.

If the first 3 draft tokens were correct (the distribution of the main model matches the draft's high-probability choice), the 4th token was a "bad guess."
- The main model stops at the 4th token, replaces it with the correct one, and **rewinds** the KV cache for the 5th token (removes the wrong speculation).

### The Gain
In this ideal case, we advanced the sequence by 4 tokens (3 from draft, 1 from main) in the time it usually takes to generate 1.

### The Server Implication
This looks like a pure compute speedup, but it changes memory management.
- The speculative tokens must be written to the KV cache as they are verified.
- If you reject tokens (rollback), the server must **truncate** the KV cache block, a complex pointer manipulation.
- Speculative decoding dramatically increases throughput (Tokens Per Second) for latency-sensitive users, but increases the memory churn rate, requiring more sophisticated memory allocators (like PagedAttention) to prevent fragmentation.

## 6. PagedAttention: The Virtual Memory of LLMs

How do we even *manage* the KV Cache when batch sizes change 50 times a second?

If we allocated a contiguous block of 4,000 tokens for every user in the waiting queue, we would run out of VRAM instantly due to **fragmentation**. Most users do not use their full 4,000 context.

**PagedAttention** (pioneered by vLLM) treats the KV Cache like the Operating System treats RAM: **Virtual Memory**.
1. The VRAM is divided into fixed-size **blocks** (e.g., 2KB per block, holding 16 tokens).
2. A request's context is a **linked list** of blocks: `Block_5 -> Block_12 -> Block_9`.
3. When `User A` finishes, their blocks are simply appended to a free list.
4. When `User 101` is swapped in, the allocator just pops blocks off the free list.
5. Crucially, you can **Share** blocks. If 100 users are asking about the same Wikipedia page (1,000 tokens), you store that KV cache in 1,000/16 blocks, and 100 different sequence pointers all point to the same physical blocks (Copy-on-Write).

## Summary for the Engineer

When you deploy a Large Language Model server, you are not running a simple CRUD application. You are managing a massive, dynamic, in-memory state store where the state is the model's internal attention vectors.

1.  **Prompt** is the input.
2.  **Prefill** is the parallel ingestion phase (Compute bound).
3.  **Decode** is the sequential generation phase (Memory/IO bound).
4.  **KV Cache** is the state you must persist per user; it is the bottleneck for concurrency.
5.  **Continuous Batching** is the scheduler that keeps the GPU busy by swapping short requests for long ones.
6.  **Speculative Decoding** is the hardware trick (Branch Prediction) that uses the parallel cores to verify guessed sequences, reducing latency.
7.  **Paged Attention** is the memory allocator (like `malloc`/`mmap` for GPU) that prevents fragmentation when sequences start and stop arbitrarily.

If your throughput is too low, you usually don't need a faster GPU; you need a better scheduler to keep the batch size high, and a better memory manager to squeeze more concurrent requests onto the same VRAM.