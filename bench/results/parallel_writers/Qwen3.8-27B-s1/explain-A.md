# Inside the LLM Server: From Prompt to Parallel Responses

As a software developer, you are accustomed to the world of deterministic execution: a function takes inputs, performs calculations, and returns outputs. However, running a Large Language Model (LLM) is fundamentally different. It is not a simple API call; it is a complex, memory-bound process that balances mathematical precision with hardware constraints. To understand how a server handles thousands of users, we must look under the hood at the two distinct phases of inference: **Prefill** and **Decode**, and how we optimize these phases using the **KV Cache**, **Batching**, and **Speculative Decoding**.

Let’s follow a single running example throughout this explanation. Imagine a user named Alice asks the model: *"What is the capital of France?"*

### Phase 1: The Prefill (Reading the Prompt)

When Alice’s request hits your server, the first job is to process her entire prompt. In machine learning terms, text is not read as characters but as **tokens**—small chunks of text (roughly words or sub-words). Alice’s question is broken down into a sequence of token IDs.

This initial processing step is called **Prefill**. During Prefill, the model processes all of Alice’s input tokens simultaneously. This is a parallel operation. If Alice sent a 10-token prompt, the GPU can process all 10 tokens in one pass to compute the model’s internal state (or "context") for every position in the sequence.

However, this phase is not just about reading. As the model processes each token, it computes two things:
1.  The probability distribution for the *next* token.
2.  Internal memory states for attention mechanisms, specifically the **Key (K)** and **Value (V)** vectors.

This brings us to the critical concept: the **KV Cache**.

### The KV Cache: Memory as a Bottleneck

In a standard Transformer architecture, the "Attention" mechanism allows the model to look back at previous tokens to understand context. For example, to generate the word "Paris," the model needs to know what "France" referred to.

Normally, computing these attention relationships requires recalculating keys and values for every previous token every time a new token is generated. This would be computationally expensive ($O(n^2)$). To avoid this, servers use a **KV Cache**.

Think of the KV Cache as a write-once, read-many database. During Prefill, the model computes the Key and Value vectors for every token in Alice’s prompt and stores them in high-bandwidth memory (VRAM). When the model moves to the next phase, it doesn’t recalculate these values. It simply fetches them from the cache.

**Why does this limit users?**
The KV Cache is not shared between users. It is specific to each conversation. If Alice’s prompt is long, her KV Cache will be large. If Bob starts a conversation with a 10,000-token context, Bob’s KV Cache will consume a significant chunk of your GPU’s memory.

Here is the hard truth for infrastructure planning: **GPU memory (VRAM) is the bottleneck, not the CPU or the math unit.** Once your VRAM is filled with KV Caches for active users, you cannot accept new requests until someone finishes or their context is truncated. A modern GPU might have 80GB of VRAM. The model weights themselves might take 20GB. That leaves 60GB for KV Caches. If each user session averages 4GB, you can only serve roughly 15 concurrent users. This is why memory management is the primary challenge in serving LLMs.

### Phase 2: The Decode (Writing the Response)

Once Prefill is complete, the model has "read" Alice’s question. Now it must write the answer. This phase is called **Decode**.

Unlike Prefill, which is parallelizable, Decode is inherently sequential. The model generates one token at a time.

1.  The model looks at the KV Cache (containing Alice’s prompt) and predicts the probability distribution for the next token.
2.  It samples a token from this distribution. Let’s say it picks *"The"*.
3.  This new token *"The"* is appended to the sequence.
4.  The model calculates the new Key and Value vectors *only for this new token* and appends them to the KV Cache.
5.  It repeats the process to predict the next token: *"capital"*.
6.  Then: *"is"*.
7.  Then: *"Paris"*.
8.  Then: *"."*.

This loop continues until a stop token (like `<eos>`) is generated or a max length is reached.

**Sampling:** How does it choose "Paris"? It doesn’t just pick the most likely token. It uses sampling strategies like *Temperature* or *Top-K* to introduce variability. A high temperature might produce "Paris, but also Brussels is nearby" (creative/risky), while a low temperature ensures "Paris" (precise). This step is where the "intelligence" is expressed, but it is computationally light compared to the attention calculations.

The critical constraint in Decode is **bandwidth**, not compute. For every single token generated, the model must load the entire KV Cache into the GPU’s memory to perform the attention calculation. If Alice’s context is large, the server has to move a lot of memory data just to generate one small token. This makes Decode a "memory-bound" process. The speed of token generation (Tokens Per Second, or TPS) is limited by how fast the GPU can read that memory.

### Scaling: Batching

Serving one user at a time is inefficient. GPUs are designed to handle parallelism. If we only have Alice using the GPU, 99% of its compute units are idle while it waits for memory transfers.

**Batching** is the solution. Instead of processing Alice’s request alone, the server groups her request with Bob’s, Carol’s, and Dave’s requests into a single batch.

In the Decode phase, the GPU can process the "next token" calculation for Alice, Bob, Carol, and Dave in the same clock cycle. The math is performed in parallel. While the memory bandwidth is still shared, the overhead of the inference engine is amortized across many users.

However, batching has a catch: **Stragglers.** If Alice’s response is only 5 tokens long but Bob’s is 500 tokens, you have a choice.
1.  Wait for everyone (synchronous batching): This is inefficient. Alice finishes, but you hold her memory slot open while Bob keeps generating, blocking new users.
2.  Continuous Batching (modern standard): The server dynamically adds new users (like Eve) to the batch the moment Alice finishes. This maximizes GPU utilization. The server is constantly swapping users in and out of the active batch, limited only by the total available VRAM for their combined KV Caches.

### Optimizing Speed: Speculative Decoding

Even with batching, the sequential nature of Decode is a drag. What if we could generate multiple tokens at once? We can’t, because each token depends on the previous one. But we can cheat using **Speculative Decoding**.

The idea is to use a smaller, faster model (a "draft" model) to guess the next few tokens, and then verify them with the large, accurate model.

Let’s apply this to Alice’s question: *"What is the capital of France?"*

1.  **Draft Phase:** A tiny model (1/10th the size) looks at the prompt and quickly guesses the next 5 tokens: *"The capital is Paris ."* Because it’s small, this happens very fast.
2.  **Verification Phase:** The large model (the "target" model) takes these 5 candidate tokens and checks them all in **one single pass** (similar to Prefill). It checks if *"The"* is likely, if *"capital"* is likely given *"The"*, etc.
3.  **Accept/Reject:**
    *   If the large model agrees with all 5 tokens, we accept them all. We saved 4 steps of sequential decoding!
    *   If the large model disagrees at the 4th token (say, it thinks *"Paris"* should be *"London"* for some reason), it rejects the draft from that point on. It outputs *"London"* and stops. The draft model restarts from *"London"*.

In our example, the large model agrees: *"The capital is Paris."* We generated 5 tokens in the time it usually takes to generate 2. This increases the effective throughput without sacrificing quality.

### Conclusion: The Big Picture

So, how does a server handle 1000 concurrent users?

1.  **Prefill** processes each user’s prompt in parallel bursts, populating their individual **KV Caches**.
2.  The server’s **VRAM** acts as a finite resource pool. It can only host as many KV Caches as memory allows. This is the hard limit on concurrency.
3.  **Continuous Batching** dynamically packs users into GPU batches. As soon as a user finishes their Decode loop (hitting the stop token), their KV Cache is freed, and a waiting user’s prompt is prefilled and added to the next batch.
4.  **Speculative Decoding** reduces the number of sequential Decode steps per user, allowing the server to serve more users per second within the same memory constraints.

For a developer, the key takeaway is that LLM serving is not about raw compute speed; it’s about **memory efficiency**. The "speed" of the server is determined by how tightly you can pack KV Caches into VRAM and how efficiently you can overlap the memory-bound Decode steps across many users. It is a problem of orchestration, not just arithmetic.