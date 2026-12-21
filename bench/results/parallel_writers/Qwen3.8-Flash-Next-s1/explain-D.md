# Concurrent Inference: How LLMs Handle 1000+ Users

## 1. The Prefill Phase and Tokenization

To understand how a server serving a 70-billion parameter Large Language Model (LLM) manages hundreds of concurrent users, we must first deconstruct the lifecycle of a single request. For a developer familiar with traditional stateless REST APIs, an LLM server behaves fundamentally differently: it is a stateful, memory-intensive system where every interaction begins by consuming significant computational and memory resources to establish context.

The journey of a user request starts at the edge of the server, but the internal transformation begins with **tokenization**. LLMs do not process raw strings of text; they process discrete numerical tokens. Consider a common scenario: a developer asks a complex question about optimizing a Python generator function. The user’s prompt might look like this:

> "How can I efficiently implement a generator in Python that processes a large file line-by-line without loading the whole file into memory? Provide a code example and explain the memory implications."

When this text hits the server, the tokenizer—a component that splits text into sub-word units based on a predefined vocabulary—converts this string into a sequence of integer IDs. For the sake of this explanation, assume our tokenizer splits this specific prompt into exactly **128 tokens**. This conversion is fast and deterministic, but it marks the critical transition from human-readable strings to the model’s native language: integers.

Once tokenized, the sequence enters the **prefill phase**. This is the first of two major stages in LLM inference. In traditional computing, you might process data in small batches or one item at a time. In prefill, however, the model processes the entire 128-token input sequence in parallel. It is a **compute-bound** operation. The 70B model, consisting of 80 transformer layers, must perform a full forward pass over all 128 tokens simultaneously to build the internal representation of the prompt. This is analogous to a database building a complex index on a dataset for the first time; the initial cost is high because the system must establish the state from which all subsequent queries will be served.

As the prefill phase progresses through the 80 layers of the 70B transformer, it generates two critical vectors for every single token in the sequence: the **Key (K)** and the **Value (V)**. These vectors are the result of linear projections of the input embeddings and previous hidden states. They are not discarded after computation. Instead, they are stored in a specialized memory structure known as the **KV Cache**.

At this stage, it is crucial to understand the architecture of the KV Cache. For a 70B parameter model with 80 layers, the KV cache is not a single monolithic block of memory, but rather a collection of fixed-size matrices—one for Keys and one for Values—per layer, per user request. The size of these matrices is dictated by the **context window**, which is the maximum number of tokens the model can process in a single request.

The immediate consequence of the prefill phase is a significant spike in memory usage. Even before the model generates its first character of the answer, the 128-token prompt has already consumed a substantial amount of GPU Video Random Access Memory (VRAM). The KV cache essentially acts as a persistent state container. It remembers the "internal thought" of the model regarding the user's prompt. Without this cached state, the model would have to re-compute the entire 128-token prompt from scratch for every single token of the output, which would be computationally prohibitive and infinitely slow.

Therefore, the prefill phase establishes the foundational state required for generation. It transforms a user's natural language query into a structured, memory-resident tensor representation. The 128 tokens are now no longer just text; they are 128 sets of K and V vectors stored in high-speed memory, waiting to be referenced by the next stage of the process. This static allocation of memory for the input context is the first major constraint on the server's capacity, as it occupies space that could otherwise be used by other concurrent users. The system is now ready to begin the iterative process of answering the developer’s question, but to understand how that answer is formed and how memory scales during that process, we must look at the mechanics of decoding.

## 2. Autoregressive Decoding and Sampling

Once the prompt has been processed and its internal representation secured in the Key (K) and Value (V) vectors within the KV cache, the system transitions from the parallel prefill phase to the sequential decode phase. For our 70-billion parameter transformer, this phase represents the core of text generation, where the model predicts the next word, character, or symbol one at a time. Unlike the prefill stage, which processed all 128 input tokens simultaneously, generation is strictly autoregressive; the model must complete step $t$ before it can begin step $t+1$. This sequential nature fundamentally changes the performance profile of the inference server, shifting the bottleneck from raw computational power to memory bandwidth.

The mechanics of a single decode step begin with the model taking the last generated token—or, in the very first step, the final token from the user's prompt—and converting it into a query vector. In our 70B model, this hidden dimension is 8192. The model then performs an attention operation where this query vector is multiplied against the entire existing K matrix stored in the KV cache. The result of this multiplication determines which previous tokens in the sequence are most relevant to the current state. Following this, the query vector is multiplied against the V matrix to retrieve the contextual information associated with those relevant tokens. This process is repeated for every attention head across all 80 layers of the transformer.

Crucially, this operation is memory-bound. While the arithmetic intensity of a single step is relatively low compared to the heavy matrix multiplications of the prefill phase, the data throughput requirement is immense. For every single token generated, the server must read the entire KV cache for that specific user from high-bandwidth memory (HBM) into the GPU’s compute cores. If a user’s context has grown to 200 tokens, the model must read 200 slots of Key and Value vectors for every 1 token of output. As the conversation continues and the sequence length increases, the time per token generated increases, because more data must be fetched from memory for each iterative step. This is why long conversations often feel progressively slower to the user than the initial response.

At the end of the final transformer layer, the model produces a vector of raw scores known as logits. For a 70B model with a typical vocabulary size of around 32,000 to 128,000 tokens, this output is a vector of 32,000+ floating-point numbers. Each number represents the model's confidence that a specific vocabulary token should be the next in the sequence. For our running example, where the user asked a complex coding question and the model has just written a function signature, the logits for the backtick character (`) might be significantly higher than for other characters.

However, the raw logits are not the final output. The server must apply a sampling strategy to convert these scores into an actual token. The most common method involves a softmax function, which normalizes the logits into a probability distribution between 0 and 1, summing to 1.0 across the entire vocabulary. A temperature parameter is often applied here to control the randomness of the output. At a temperature of 0 (greedy decoding), the server would strictly select the token with the highest probability. In the case of our coding example, if the model is 90% confident the next character is a backtick and 5% confident it is a newline, a temperature of 0 will always output the backtick.

At non-zero temperatures, the distribution is flattened. A higher temperature increases the probability of lower-probability tokens, allowing for more creative or varied outputs. While this is useful for creative writing, code generation usually benefits from lower temperatures to maintain syntax correctness. Once a token is sampled—let’s say the backtick character is selected—it is appended to the user’s original 128-token prompt, extending the total sequence to 129 tokens.

This completion of the generation cycle for one token is not the end of the loop, but the beginning of the next. The new token’s embedding is retrieved, and the process repeats. The backtick character is fed back into the model as the new query vector. The server calculates a new query, multiplies it against the expanded K and V matrices (now 129 slots deep), and generates a new set of logits. This loop continues until the model generates a special End-of-Sequence (EOS) token or a user-defined stop sequence.

Each iteration of this loop incurs the cost of reading the growing KV cache. As the generated answer grows longer, the memory bandwidth pressure increases. For the 1600-word document explanation, the model might generate hundreds of tokens. The server is not just performing math; it is performing a relentless series of memory lookups, pulling 2.6 MB of data for every token generated (as we will calculate in the next section). This single-user lifecycle, while straightforward in concept, becomes a severe constraint when the server must replicate this precise, memory-hungry loop for hundreds of users simultaneously, all competing for the same finite memory bandwidth and storage space.

## 3. The Memory Bottleneck and KV Cache

Now that we understand how a single user’s request consumes compute during prefill and memory during decoding, we can diagnose why scaling this to 1,000 concurrent users is not simply a matter of having a faster GPU. The bottleneck shifts from raw calculation speed to physical memory capacity. This is the systemic constraint that dictates the maximum number of users a server can handle simultaneously.

To see this clearly, we must look at the cost of storing the context for just one token across the entire model. Recall that our 70-billion parameter model has 80 layers, and each layer maintains its own Key (K) and Value (V) vectors for every token in the sequence. We are using 16-bit floating-point numbers (FP16), which means each number takes 2 bytes of memory.

Let’s calculate the storage requirement for a *single token* across the *entire* 80-layer model:

1.  We have two types of vectors per layer: the Key and the Value.
2.  Each vector in a standard transformer with a hidden dimension of 8,192 contains 8,192 numbers.
3.  So, for one layer, one token, we need: $2 \text{ (K and V)} \times 8,192 \text{ (dim)} \times 2 \text{ bytes (FP16)} = 32,768 \text{ bytes}$.
4.  Multiply this by the 80 layers: $32,768 \text{ bytes/layer} \times 80 \text{ layers} = 2,621,440 \text{ bytes}$.

Converting this to megabytes, one single token requires approximately **2.6 MB** of VRAM to be stored in the KV cache. This is a static cost; it does not shrink regardless of how simple or complex the token is.

Now, let’s apply this to our running example. The user’s complex coding question, which we tokenized into 128 tokens in Part 1, is already consuming memory. During the decode phase (Part 2), the user asks a follow-up question and the model generates a 2,000-token explanation. The total context length is roughly 2,000 tokens (assuming the prompt is included in the active window).

For this single user, the total memory required for the KV cache is:
$$2,000 \text{ tokens} \times 2.6 \text{ MB/token} = 5.2 \text{ GB}$$

At first glance, 5.2 GB seems manageable. However, inference servers are not designed to handle one user at a time. They aim for concurrency. If we want to support **1,000 concurrent users**, each with a similar 2,000-token context window, the total memory requirement explodes:
$$1,000 \text{ users} \times 5.2 \text{ GB/user} = 5.2 \text{ TB}$$

This brings us to the hard limit of current hardware. Consider a standard high-end inference cluster, such as one equipped with **4x NVIDIA A100 80GB GPUs**. The total available Video Random Access Memory (VRAM) is:
$$4 \times 80 \text{ GB} = 320 \text{ GB}$$

There is a massive disparity here. The system needs 5,200 GB (5.2 TB) of memory just for the KV caches, but we only have 320 GB of total VRAM. Furthermore, this 320 GB is shared with the model weights themselves. The 70B parameter model, even when quantized to 8-bit precision, occupies roughly 70–100 GB of memory, leaving even less room for the active user states.

This calculation reveals two critical truths about LLM serving:

First, **GPU memory is the primary bottleneck**, not raw compute power. While the prefill phase is compute-bound and the decode phase is memory-bandwidth bound, the *capacity* to hold concurrent requests is strictly limited by the physical amount of VRAM available. If the KV cache exceeds the available memory, the server must either reject new requests, crash, or evict the oldest users from memory (truncating their context window), which breaks the conversational flow.

Second, **static allocation wastes resources**. In a naive implementation, if you allocated a fixed buffer for 2,000 tokens for every potential user, you would pre-allocate 2,000 x 2.6 MB = 5.2 GB for every user the moment they connect. Since most users might only use 10% of that space (e.g., 200 tokens), 90% of that 5.2 GB per user is wasted, sitting empty and unusable by other requests. With 1,000 users, this "memory fragmentation" and waste would reduce the practical user capacity to a fraction of the theoretical limit.

We cannot simply buy more A100s to solve this at a reasonable cost; the scaling factor is too steep. The hardware provides 320 GB, and the naive demand for 1,000 users is 5.2 TB. We are missing a factor of 16 in available memory. This gap defines the engineering challenge: how do we serve 1,000 users without needing 16 times more hardware? The answer lies not in adding more memory, but in how we manage the memory we have. We need techniques that allow multiple requests to share the physical memory pool dynamically, and methods to reduce the frequency of memory accesses during the expensive decode step. This sets the stage for the optimization strategies of continuous batching and speculative decoding, which re-engineer how the 320 GB is utilized to simulate the capacity of a much larger system.

## 4. Batching and Speculative Decoding

Having established that raw memory capacity is the primary bottleneck, we must look at how modern inference servers squeeze as many concurrent users as possible into that fixed 320GB of VRAM. The solution lies in two primary optimizations: continuous batching to maximize hardware utilization, and speculative decoding to reduce the time each user occupies a memory slot. Neither technique changes the fundamental physics of the KV cache—each token still costs roughly 2.6 MB of memory per layer per user—but they change *when* that memory is needed and *how efficiently* the GPU uses its compute cycles.

### Continuous Batching and Paged Memory

In traditional machine learning training, batches are static. You might load 32 sequences into the GPU, process them until they are all finished, and then swap them out for the next 32. For a server handling live chat traffic, this is disastrous. In our coding example, one user’s question might resolve in 50 tokens, while another complex debugging request requires 2,000 tokens. If we used static batching, the GPU would sit idle, waiting for the slowest user to finish, while the fast user’s memory slots remained allocated and wasted.

To solve this, servers use **continuous batching**. Instead of fixed groups, the server maintains a dynamic pool of active requests. When a user’s generation finishes, their memory is immediately freed and reused for a new incoming prompt. Crucially, the GPU scheduler mixes requests that are in the prefill stage (which is compute-heavy) with requests that are in the decode stage (which is memory-heavy). This allows the server to saturate both the computational units and the memory bandwidth of the 4x A100 cluster. If one user is stuck in a long prefill, the GPU can simultaneously execute decode steps for hundreds of other users, ensuring the hardware is never idle.

However, managing this dynamic pool is complex because sequence lengths vary wildly. A user starting a session needs 128 tokens of space, while a long-running conversation might need 2,000. To handle this, servers use **paged attention**, a concept borrowed from operating systems. Rather than reserving one massive, contiguous block of memory for each user’s maximum possible context, the KV cache is broken into small, fixed-size blocks (e.g., 16 tokens per block).

Think of this like the page table in an OS. The model’s attention mechanism doesn’t care about physical memory location; it only cares that it can retrieve the correct Key and Value vectors for the tokens it needs to attend to. The inference server maintains a "page table" for each user, mapping logical token positions to physical VRAM blocks. When a new user arrives, the server assigns them only the blocks they currently need. As they generate new tokens (moving from 128 to 200 tokens), new blocks are allocated from a free pool. This eliminates fragmentation and allows the server to pack more users into that 320GB limit because it never wastes space on unused "worst-case" allocations.

### Speculative Decoding: Trading Compute for Latency

Even with perfect memory management, the sequential nature of the decode phase (as described in Part 2) creates a latency bottleneck. For each token, the 70B model must read the entire KV cache from the HBM (High Bandwidth Memory) and perform a full forward pass. Since the 70B model is memory-bound, the GPU spends 20-30ms waiting for data per token.

**Speculative decoding** is a technique to reduce this wait time by exploiting the fact that modern GPUs have massive parallel compute power that sits idle during decode steps. The strategy involves two models: a large, accurate target model (our 70B transformer) and a small, fast draft model (e.g., a 7B parameter transformer).

The process changes the flow of Part 2 as follows:
1. The 7B draft model, which is 10x smaller and fits comfortably in a fraction of the 2.6MB/token budget, generates a short "speculative" sequence of 5 tokens (e.g., it guesses the next 5 tokens of the code).
2. The 70B target model processes these 5 draft tokens in a **single parallel forward pass** (essentially a mini-prefill).
3. The 70B model verifies each token against its own logit distribution.

If the draft model’s tokens match the 70B model’s high-probability predictions, those 5 tokens are accepted in one step. If they diverge, the 70B model rejects the sequence from the first mismatch and samples a corrected token.

This optimization works because the 70B model is memory-bound. Verifying 5 tokens in one pass reads the KV cache only once for the base sequence (plus the 5 draft tokens). Compare this to the standard method, where reading the 128-token prompt’s KV cache and the 5 previously generated tokens requires 5 separate read operations. By verifying 5 tokens in parallel, the 70B model performs 5 times less total memory traffic.

### The Net Effect on Throughput

Returning to our 1,000-user example, these techniques transform the infrastructure’s limits. Speculative decoding accelerates the time each user spends in the active pool by 2-3x, which means each memory slot is recycled faster. This increases the effective throughput of the 320GB cluster. Meanwhile, continuous batching with paged memory ensures that the 2.6 MB per token cost is paid only for tokens that actually exist, not for unused padding.

The result is a 4x A100 cluster capable of serving 1,000 users with acceptable latency, despite the theoretical 5.2 TB VRAM requirement of a naive implementation. The key takeaway for the software engineer is that LLM serving is no longer just a math problem; it is a systems engineering problem. The model is a stateful process with a massive working memory footprint. Optimizing throughput requires treating the GPU not as a monolithic calculator, but as a shared resource pool where memory management (via paging) and execution scheduling (via batching and speculation) dictate whether the server scales to 1,600 words or 1,600,000.