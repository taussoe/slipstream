# Under the Hood: How LLM Servers Handle Concurrency

As a software developer, you are likely accustomed to stateless request-response cycles where a request comes in, gets processed, and returns. Large Language Model (LLM) serving is fundamentally different because it is **stateful, sequential, and memory-bound**. To understand how a server handles thousands of users, we must dissect the lifecycle of a single request and then see how we optimize for scale.

Let’s follow a single user, **Alice**, who asks: *"Write a Python function to check if a number is prime."*

## Phase 1: The Prefill (Input Processing)

When Alice’s prompt hits the server, it doesn’t go straight to the neural network. It first goes through **Tokenization**. The text is split into chunks called *tokens* (subwords or characters). Alice’s sentence becomes a sequence of integer IDs, e.g., `[25, 102, 344, 89, ...]`.

Next, these tokens undergo the **Prefill** phase. This is where the model reads the entire context (Alice’s prompt) at once. The transformer architecture uses "Attention" to allow every token to look at every other token. The server calculates two critical matrices for this entire sequence:

1.  **Key (K) and Value (V) vectors**: These represent the semantic meaning of the context.
2.  **Attention Scores**: How much each token should "pay attention" to others.

The output of Prefill is a single tensor representing the model’s "thought state" given all prior tokens. Crucially, this phase is **compute-bound** (CPU/GPU cycles) because it processes many tokens in parallel. However, it is only a small fraction of the total time for long generations.

## Phase 2: The Decode (Sequential Generation)

Now the model starts writing the answer. This is the **Decode** phase. LLMs are autoregressive: to predict the next token, you must know all previous tokens.

1.  The model takes the current context (Alice’s prompt + the first generated word) and predicts the probability distribution of the *next* token.
2.  It picks a token (e.g., `def`).
3.  It appends this token to the context.
4.  It predicts the next token (e.g., `is`).
5.  Repeat until a "stop" token (like a newline or `</code>`) is hit.

This phase is **memory-bandwidth bound**. The computation per step is relatively small (processing one token), but the model must load the entire weight matrix and the current context state from memory. This happens hundreds of times per second.

## The Memory Bottleneck: The KV Cache

Here is the critical constraint that limits how many users Alice can share the server with: **The KV Cache**.

In the Prefill phase, we calculated K and V vectors for every token in Alice’s prompt. During Decode, as new tokens are generated, we must calculate new K and V vectors for them. If we didn’t store the old ones, we’d have to recompute the entire attention matrix from scratch for every single new token. That would be $O(n^2)$ complexity and far too slow.

So, the server stores every K and V vector in a cache. This is the **KV Cache**.

*   For a model like Llama-2 70B, the KV cache for a single user with a 2,048-token context can consume **several gigabytes of VRAM (Video RAM)**.
*   VRAM on a high-end GPU (like an A100 or H100) is limited (e.g., 80GB).
*   Therefore, the server can only keep a limited number of active KV caches in memory at any given time.

If 10,000 users are online, they cannot all have their KV caches resident in memory simultaneously. The server must manage who gets priority, often using an LRU (Least Recently Used) eviction policy or simply queueing requests. **Memory, not compute, is the primary limiter of concurrency.**

## Phase 3: Scaling Throughput with Batching

If you process Alice’s request alone, the GPU is mostly idle waiting for memory transfers. To maximize efficiency, the server uses **Continuous Batching**.

Instead of waiting for Alice to finish, the server groups Alice with Bob, Carol, and Dave who have requests of similar sizes. The model processes the *entire batch* of 4 users in a single forward pass.

*   **Prefill**: Can be batched easily since it’s parallel.
*   **Decode**: This is trickier. Alice might generate 10 tokens, while Bob generates 100. The server uses "Dynamic Batching," adding users to the batch when their current step aligns, and removing them when they finish. This keeps the GPU’s matrix multiplication units fully utilized, dramatically increasing **throughput** (total tokens per second across all users).

However, this doesn’t reduce Alice’s *latency* (how long she waits for her first token). It just lets the server serve more people.

## Advanced Optimization: Speculative Decoding

To solve Alice’s latency problem, we use **Speculative Decoding**. This is a clever trick that exploits the fact that LLMs are "overly confident."

Here’s how it works with our example:

1.  **Draft Model**: The server runs a tiny, fast "draft" model (e.g., Llama-3 8B) that is much cheaper to run. It predicts the next 5 tokens quickly: `is`, `prime`, `(`, `n`, `)`.
2.  **Target Model Verification**: The server takes these 5 candidates and feeds them into the massive, slow "target" model (e.g., Llama-2 70B) in a single Prefill-like step.
3.  **Verification**: The target model checks if it agrees with all 5 tokens.
    *   If yes: All 5 tokens are accepted. The server saved 4 sequential Decode steps!
    *   If no (e.g., at token 3, the target model predicts `(` but the draft said `(`, so it’s fine, but at token 4, draft said `n` but target says `x`): The server accepts tokens 1-3, rejects token 4, and the target model’s own prediction for the 4th token (`x`) becomes the new state. The draft model restarts from there.

**Why is this useful?**
*   The draft model is small, so it’s fast and fits in less memory.
*   Verifying 5 tokens at once in the big model is roughly as expensive as generating 1 token (because it’s a single Prefill step for the small sequence).
*   Result: Alice gets 5 tokens in the time it would usually take to get 1–2. Latency drops significantly, especially for longer outputs.

## Putting It All Together: The Server’s Workflow

Imagine the server’s lifecycle with Alice:

1.  **Ingestion**: Alice’s prompt arrives. The server tokenizes it.
2.  **Scheduling**: The scheduler checks available VRAM. It sees Alice’s context size and adds her to a batch of 8 other users.
3.  **Prefill**: The GPU processes the prefill for all 8 users in parallel. Each user’s KV cache is allocated.
4.  **Decode Loop**:
    *   The server enters a loop.
    *   It uses **Speculative Decoding**: A small draft model generates candidate tokens for all 8 users.
    *   The big model verifies these candidates.
    *   The server updates the KV cache for each user, appending the verified tokens.
    *   If a user (e.g., Dave) finishes, his KV cache is freed. A new user (Eve) in the queue is instantly added to the batch, reusing the freed memory.
5.  **Output**: Tokens are streamed back to Alice as they are verified.

## Key Takeaways for a Developer

*   **Statefulness**: Every active user holds a large chunk of memory (KV Cache). You are not just serving requests; you are holding state.
*   **Memory is the Bottleneck**: Throughput is limited by how many users’ KV caches fit in VRAM, not by how fast the GPU can do math.
*   **Batching is King**: You must batch requests to keep the GPU utilized. Isolated requests are inefficient.
*   **Speculative Decoding is a Latency Hack**: It trades a small amount of extra compute (running the draft model) for a large reduction in user-perceived latency, without sacrificing accuracy.

Understanding these mechanics helps you design systems that scale: monitor KV cache usage like you monitor heap memory, design for continuous batching, and consider speculative decoding for latency-sensitive features. You’re not just calling an API; you’re managing a complex, memory-constrained, stateful processor.