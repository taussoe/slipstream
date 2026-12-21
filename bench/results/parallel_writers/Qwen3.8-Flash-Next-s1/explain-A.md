# The Anatomy of a Concurrent LLM Server: A Backend Engineer’s Guide

If you are a backend engineer used to traditional web services, the architecture of a Large Language Model (LLM) serving cluster likely looks deceptively simple: a stateless API endpoint that accepts text and returns text. However, this mental model breaks down immediately under load. Unlike a standard CRUD API where the cost of processing is roughly proportional to the size of the input and output, LLM inference is a hybrid of a stateless computation and a stateful, memory-bound session.

To understand how a single server handles 100 concurrent users, we must abandon the idea of "request processing" and embrace the concept of **continuous batching**. We will trace a single request from ingestion to completion, and then expand that view to see how hundreds of requests coexist in memory and on the GPU.

### Phase 1: The Prompt and Prefill

Let us imagine a user sends a prompt to your server: *"Explain how a KV cache works."*

In a traditional web server, this might be a simple string lookup or a database query. In an LLM server, the first step is **tokenization**. The raw text is converted into a sequence of integers (tokens) using a vocabulary file. Let’s say this prompt results in 20 tokens.

These 20 tokens are fed into the model for the **Prefill** stage. This is a compute-bound operation. The model processes all 20 tokens in parallel, passing them through the transformer layers. For each layer, the model calculates two critical vectors for every token: the Key (K) and the Value (V) vectors.

At this point, the model has not yet generated a single answer token. It has only analyzed the context. The 20 tokens of history are now represented as a massive block of floating-point numbers sitting in the GPU’s High Bandwidth Memory (HBM).

### Phase 2: The KV Cache and the Memory Bottleneck

This is where the architecture diverges sharply from traditional backends. In a standard REST API, once the request is processed, the memory associated with it is freed. In an LLM, the memory *must* persist.

Why? Because Transformer models are autoregressive and stateful. To generate the next word, the model needs to look back at the entire history of the conversation. It does this by attending to the K and V vectors of all previous tokens.

If the model had to recompute the K and V vectors for the original 20-token prompt at every single step of generation, it would be computationally catastrophic. The computational cost of attention scales quadratically with sequence length ($O(N^2)$). Recomputing the past 20 tokens for every new word would turn a fast generation into a freeze.

Therefore, the server maintains a **KV Cache**. This is a pre-allocated block of memory in the GPU HBM that stores the K and V vectors of the prompt. As the model generates the first token of the answer (e.g., "The"), it appends the K and V vectors of that new token to the KV Cache. For the second token, it appends again, and so on.

**This creates the primary constraint: Memory, not Compute.**

For a 70-billion parameter model, the KV Cache for a single user can easily consume 1–2 GB of memory, depending on the context window length. An 80GB A100 or H100 GPU has finite bandwidth and capacity.
*   **Bandwidth constraint:** During the next phase (Decode), the GPU is no longer compute-bound; it is **memory-bandwidth-bound**. It has to read the entire KV cache from the HBM to SRAM (fast memory) to perform the attention calculation. The speed of generation is dictated by how fast the GPU can stream these cached vectors.
*   **Capacity constraint:** If 50 users connect, and each requires 1.5 GB for a long context, you need 75 GB of HBM. If your GPU has 80 GB, you are nearly at 100% utilization. There is physically no room for the weights, activations, or the 51st user.

Consequently, the number of concurrent users your server can support is determined by the **context length** and the **KV Cache size**, not by the FLOPS (floating-point operations per second) of the GPU.

### Phase 3: The Decode Loop

Now the system enters the **Decode** stage. The goal is to produce the answer token by token.

At each step $t$, the system takes the *most recently generated* token (e.g., the first word of the answer). It does **not** pass the entire 20-token history into the transformer again. Instead, it performs a targeted update.

The model performs the attention calculation between the *current* token's Query (Q) vector and *all* K and V vectors currently stored in the KV Cache (the original 20 prompt tokens, plus the 1 generated token).

Once the hidden state is computed, it is multiplied by the final linear layer to produce a probability distribution over the entire vocabulary (e.g., 100,000 words).

**Sampling** is the final step of the loop. The server does not just pick the most probable word (which would be deterministic and often repetitive). Instead, it uses strategies like temperature or top-p to introduce controlled randomness.
1.  The model outputs logits: `[The: 0.9, A: 0.5, Apple: 0.1, ...]`
2.  The sampling algorithm selects the token "The" and converts it into a token ID.
3.  This token ID is appended to the user's context.
4.  Its K and V vectors are computed and written to the KV Cache.
5.  The KV Cache length increments by 1.

This entire loop—QKV attention on a single token, reading the full cache, MLP computation, sampling—repeats for every single word of the response. If the answer is 200 words long, this cycle executes 200 times.

### Phase 4: Batching and Continuous Serving

If your server handled requests like a traditional queue—waiting for User 1 to finish generating 200 tokens before starting User 2—the GPU would be idle for the 10 seconds User 2 takes to type. The GPU, a massively parallel processor, would sit 90% of the time doing nothing. This is inefficient and expensive.

In a production environment, you want to utilize the GPU fully. However, naive batching is tricky.
*   User 1 is on token 50 (needs to read 50 entries from the KV cache).
*   User 2 is on token 200 (needs to read 200 entries).
*   User 3 is just finishing (KV cache needs to be deleted).
*   User 4 is in the **Prefill** stage (needs massive compute, but 0 KV Cache to read).

**How do you run them simultaneously?**

This is where **Continuous Batching** (also known as in-flight batching) is critical. The server uses a dynamic scheduler that builds a batch of requests at every *iteration* of the generation loop, rather than at the time of request.

The core challenge is the KV Cache. Since every user has a different sequence length, the K and V vectors are not contiguous in memory.

1.  **PagedAttention:** Modern inference engines (like vLLM) use a concept from operating systems: paging. The KV Cache is divided into fixed-size blocks (e.g., 16 tokens per block). The scheduler maintains a mapping (page table) for each user, linking their logical token sequence to physical memory blocks.
2.  **Prefill/Decode Disaggregation (in advanced setups):** Some advanced systems separate Prefill (compute-bound) from Decode (memory-bound). The batcher tries to schedule 4–8 users in the Prefill stage while 60 users are in the Decode stage.
    *   The 4 Prefill users execute their transformer layers (high FLOPS).
    *   The 60 Decode users read 1 token from their 1000+ long KV caches (high HBM bandwidth).

By batching 60 decode requests, the scheduler creates a single batch tensor. The GPU reads 60 K/V vectors. Instead of 60 separate memory reads, it executes 60 in parallel, achieving high bandwidth utilization and amortizing the kernel launch overhead.

### Speculative Decoding: The Throughput Multiplier

You might notice that for long answers, users experience latency. They feel the "typing" speed. While the batch helps with concurrency, it doesn't speed up the individual user's token generation significantly. To fix this, we use **Speculative Decoding**.

The bottleneck of the Decode stage is not the calculation itself, but the **memory latency**—the time it takes to fetch the KV cache from HBM. The GPU is fast at math, but slow at waiting for memory.

**Speculative Decoding** introduces a "Draft Model."
1.  **The Draft Model:** A small, fast model (e.g., 1B parameters) runs on the same hardware or a smaller GPU. It is given the user's current KV Cache (or its own cached history).
2.  **Prediction:** The Draft Model predicts the next 3–5 tokens *in one pass* (since it is small, this is fast).
3.  **The Target Model:** Your 70B model (the "Target") takes these 3–5 draft tokens and processes them in parallel (similar to the Prefill stage). It uses a single forward pass to verify all 5 tokens against its own logic.
4.  **The Rejection/Correction:**
    *   If the Target model agrees with the first 2 draft tokens but diverges on the 3rd, the system accepts the 2 and generates the 3rd token from the Target model.
    *   The KV Cache is updated to reflect the 3 accepted tokens.
    *   The 2 rejected draft tokens are discarded.

In the best case, the user gets 5 tokens for the cost of one Target model pass. The latency drops by 3–4x, not by making the GPU faster, but by *reducing the number of times the large model must be invoked* and by turning the serial Decode step into a semi-parallel Prefill-like step.

### The Complete Lifecycle: Continuous and Concurrent

To synthesize, here is the lifecycle of the 100 concurrent users on your server:

1.  **Arrival:** A user's request arrives. The Tokenizer converts text to integer tokens.
2.  **Prefill (Compute-bound):**
    *   The scheduler inserts the user into the next Prefill batch.
    *   The 10–20 user prompts (and potentially 5–10 speculative drafts for other users) are packed.
    *   The 10–20 prompts run in parallel (the 1B draft model, then the 70B target model).
    *   **KV Cache is allocated:** New memory blocks are assigned for this user’s sequence.
3.  **Decode (Memory-bound):**
    *   The user's request (and 60–100 other active users) enter the Decode batch.
    *   At each step:
        *   All active users take 1 step.
        *   The Draft model for speculative users (1–2 of them) predicts 5 tokens.
        *   The 70B model processes the 1st token for the 100 users, or 5 tokens for the 2 speculative users (all in parallel).
    *   **KV Cache is updated:** New K/V vectors are appended to the user's page in HBM.
4.  **Completion (Cleanup):**
    *   A user hits the EOS (end-of-sequence) token or max length.
    *   The KV Cache memory blocks for that user are marked as **free**.
    *   The scheduler immediately reuses those memory blocks for a user waiting in the queue.

### Final Summary

*   **The bottleneck is memory bandwidth.** The time to generate 1 token for 100 users is not 100x the time for 1 user. It is only slightly more, because the parallel nature of the GPU and the batching means the 100 KV caches are read in a single large memory read operation.
*   **The KV Cache is the "state."** Unlike a web server, the LLM server is fundamentally a database of floating-point numbers. The entire architecture is designed to read from this database efficiently and update it without stalling.
*   **Throughput scales via Batching.** By treating 1 token for 100 different users as a single 100-token batch, the server moves from 5 tokens/second to 200 tokens/second.
*   **Latency scales via Speculation.** By having the small model guess, and the big model verify, we decouple the user experience from the memory latency of the 70B model.