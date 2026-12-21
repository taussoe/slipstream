# Concurrent Inference: How LLMs Handle 1000+ Users

## 1. The Prefill Phase and Tokenization

To understand how a server manages concurrent requests from a large language model (LLM), you must first grasp what happens when a single user submits a prompt. For a software developer accustomed to traditional web servers, where a request is a discrete packet of data triggering a specific function call, the LLM workflow requires a shift in mental models. The journey begins not with a string, but with a sequence of integers.

### Tokenization: The Entry Point

When a user types a complex coding question—say, "Write a Python function to parse a JSON stream efficiently"—the server does not pass this raw text to the model. The text is first converted into a sequence of tokens using a tokenizer. Tokens are not necessarily words; they are sub-word units that balance vocabulary size with compression. The standard tokenizer splits the prompt into exactly 128 tokens for this example. Each token is assigned a unique integer ID.

This conversion is critical because the LLM operates exclusively on numerical vectors. The raw text is irrelevant to the model’s matrix operations; only the sequence of 128 integer IDs matters. This step is deterministic and relatively fast, acting as the interface between human language and machine computation.

### The Prefill Phase: Parallel Processing

With the input converted to 128 tokens, the model enters the **prefill** phase. This is the first time the model processes the user’s input. Unlike the generation phase, which we will discuss later, prefill is **compute-bound** and processes all input tokens **in parallel**.

The 70-billion parameter transformer model takes the 128-token sequence and passes it through its 80 layers. In each layer, the model calculates attention scores, comparing each token against every other token in the sequence. Because the entire sequence is available at once, the GPU can utilize its parallel matrix multiplication capabilities (GEMM operations) efficiently. The compute units are saturated, performing heavy mathematical operations on the entire sequence simultaneously. This is the most expensive phase in terms of floating-point operations per second (FLOPs) for the input, as the model must compute the full attention matrix for the 128 tokens.

### The KV Cache: The Immediate Memory Cost

The critical output of the prefill phase is not just the initial prediction for the next token, but the storage of internal representations for future use. As the model processes each token, it generates two vectors: a **Key** vector (used for matching) and a **Value** vector (used for retrieving information). These vectors are stored in a data structure known as the **KV cache**.

Think of the KV cache as a fixed-size matrix per layer per user. For our 70B model, with 80 layers, each layer maintains a Key matrix and a Value matrix. After prefill, the KV cache contains the pre-computed Key and Value vectors for all 128 input tokens. This cache is essential because, in the subsequent generation steps, the model does not re-compute the keys and values for the past tokens; it only computes the Key and Value for the *new* token being generated.

This is where the immediate memory cost arises. The KV cache is not a transient variable that gets garbage collected after the request. It is a persistent, growing block of High-Bandwidth Memory (HBM) allocated for the duration of the user’s session. For a 128-token prompt, the model has just written 128 entries into the Key matrix and 128 entries into the Value matrix for each of the 80 layers.

This internal representation is what the model "remembers" about the user's prompt. The context window is not just a conceptual limit; it is a physical constraint defined by the available VRAM. The larger the prompt (more tokens), the larger the initial KV cache allocation. If the user’s 128-token prompt is extended to 128,000 tokens, the prefill phase must compute and store 128,000 Key and Value vectors per layer. This initial allocation is the foundation of the system’s concurrency limits. The server has now successfully processed the input, but it has also committed a significant chunk of GPU memory to hold the user’s context in memory, setting the stage for the next phase: the slow, iterative process of generating an answer.

## 2. Autoregressive Decoding and Sampling

Once the 128-token prompt from Part 1 has been processed during the prefill phase, the resulting Key and Value vectors are locked into the KV cache. This cache effectively freezes the context; it is a static representation of everything the model knows about the user’s coding question at this specific moment. The system now transitions from the compute-bound prefill phase to the memory-bound decode phase. Unlike the prefill stage, where all input tokens were processed in parallel, the decode phase is strictly sequential. The model cannot generate the second token of its answer until the first token has been fully computed and appended to the sequence.

To generate the next token, the model takes the embedding of the last generated token (for the first step, this is actually the last token of the 128-token prompt) and computes a Query vector. This Query vector represents what the model is "looking for" in the context to predict the next piece of text. The model then performs an attention operation, multiplying this Query vector against the Key matrices and the Value matrices stored in the KV cache. Because the KV cache contains the internal representations of all 128 prefill tokens plus any previously generated tokens, this operation requires the GPU to read the entire KV cache from High-Bandwidth Memory (HBM) and move it onto the compute units.

This memory movement is the critical bottleneck. The 70-billion parameter transformer has a hidden dimension of 8192. For every new token generated, the system must retrieve and process data proportional to the current sequence length. If the sequence is 128 tokens long, the memory read is relatively small. As the model generates a longer code block, the sequence length grows, and the amount of data read from memory for *each single new token* increases linearly. The compute units often find themselves waiting for data to arrive from memory rather than performing complex calculations, a state known as being memory-bound.

The raw output of this attention mechanism and subsequent feed-forward network is a logit vector. This vector contains raw, unnormalized scores for every token in the model's vocabulary (typically 32,000 to 128,000 entries). These logits represent the model's internal confidence that a specific token should follow the current sequence. However, these raw scores are not directly usable. To convert them into a decision, the system applies a function—usually Softmax—to normalize them into a probability distribution.

At this stage, the server must choose which token to output. A naive approach would be to always pick the token with the highest probability (greedy decoding). However, this often results in repetitive, low-quality, or nonsensical code, especially in open-ended generation tasks. Instead, the system uses a technique called sampling. Sampling introduces controlled randomness to select a token from the probability distribution.

While the specific sampling strategies like temperature scaling or top-p filtering are tuned by the developer for the final application, the fundamental mechanic remains the same: the system does not just take the argmax; it draws from the distribution defined by the logits. In our running example, the user asked for a Python function. After processing the prompt, the model’s logit vector assigns high probabilities to tokens that commonly follow the prompt's context, such as a newline character, indentation spaces, or the start of a comment.

For the sake of this explanation, let us assume that for the first step of generation, the token with the highest probability corresponds to the backtick character (`\``), which is often used to start code blocks in Markdown-formatted responses. The sampling algorithm, after applying any configured filters, selects this backtick.

This selection triggers two critical updates. First, the selected token is converted into its integer ID and passed to the model for the next iteration. Second, the model’s internal state for this new token is computed. The model calculates the Key and Value vectors specifically for this backtick token. This new Key-Value pair is then appended to the existing KV cache.

Crucially, the KV cache is now larger. It no longer holds just the 128 entries from the prefill phase. It now holds 129 entries. This means that for the *next* token generation step, the memory read operation will be slightly larger, as the model must attend to 129 tokens instead of 128. This iterative process repeats: generate a token, update the KV cache, read the expanded cache for the next token. The cost per token generation increases as the sequence grows, and the total memory footprint of the user's session grows linearly with every character of the answer

## 3. The Memory Bottleneck and KV Cache

In the previous section, we established that the autoregressive decode phase is memory-bound because every new token requires the GPU to read the entire Key-Value (KV) cache from high-bandwidth memory (HBM) back into the processing units. For a single user, this latency is manageable. However, the architecture of an LLM serving a 70-billion parameter transformer introduces a systemic constraint that defies the standard web-server intuition of scaling by simply adding more CPU cycles. The primary bottleneck is not raw compute time or the static size of the model weights, but rather the dynamic, per-user memory allocation required for the KV cache.

To understand the severity of this constraint, we must perform a concrete memory calculation. While the 70B model parameters themselves are static and loaded once into the GPU VRAM, the KV cache grows dynamically with every token in the sequence. For a 70B model, the hidden dimension is 8192. The model typically consists of 80 layers. At each layer, the model maintains two distinct matrices for the cache: one for Keys and one for Values.

Let us calculate the memory footprint of a single token stored in the KV cache.
$$ \text{Memory per token} = 2 \times 80 \text{ layers} \times 8192 \text{ dimensions} \times 2 \text{ bytes (FP16)} $$
This calculation yields approximately 2.6 Megabytes (MB) per token. This number is deceptive in its simplicity because it scales linearly with both the sequence length (context window) and the number of concurrent users.

Consider the running example of a user asking a complex coding question. If the model is asked to handle a 2000-token context (combining a long prompt and a lengthy generated response), the KV cache for *that single user* occupies:
$$ 2000 \text{ tokens} \times 2.6 \text{ MB/token} \approx 5.2 \text{ Gigabytes (GB)} $$

This 5.2 GB is just the cost for *one* active user holding a 2000-token conversation. Now, apply this to a real-world scenario where the server attempts to handle 1000 concurrent users. To calculate the aggregate VRAM requirement for the KV caches of 1000 users, we multiply the per-user cost by the number of users:
$$ 1000 \text{ users} \times 5.2 \text{ GB/user} \approx 5.2 \text{ Terabytes (TB)} $$

This figure reveals the hard limit of current hardware. State-of-the-art servers are commonly configured with 4x NVIDIA A100 80GB GPUs, providing a total of 320 GB of VRAM. The 5.2 TB requirement for the KV cache alone exceeds the available hardware memory by a factor of 16. Even if the 140 GB of VRAM required to store the 70B model parameters (at FP16) were ignored, the KV cache requirements for 1000 users at this context length make the system impossible to operate on standard hardware.

The problem is not the compute capacity of the GPUs; the tensor cores could theoretically handle the matrix multiplications for 1000 concurrent requests if the data were available. The failure occurs before the compute stage, at the memory access layer. The HBM cannot store the internal states (the KV cache) for that many long-context requests simultaneously.

Furthermore, naive implementations fail due to memory fragmentation. In traditional operating systems, a program can free and allocate memory blocks as needed. In high-performance GPU inference, allocating and deallocating 2.6 MB blocks of contiguous VRAM at high frequency leads to severe fragmentation. The server might have enough total free VRAM, but if it is fragmented into unusable chunks, new requests cannot be accepted. A static allocation strategy—where the system reserves memory for the maximum possible sequence length (e.g., 4096 tokens) at the start of every request—wastes enormous amounts of space. If a user asks a short question (50 tokens) and the system reserved space for 2048 tokens, over 5 GB of VRAM is locked up and unusable for other users.

Thus, the fundamental limit on concurrency is defined by:
$$ \text{Max Users} = \frac{\text{Total VRAM} - \text{Model Weights}}{\text{Avg. Context Length} \times 2.6 \text{ MB/token}} $$

This equation dictates that as the context window expands (as required for complex coding tasks involving long files), the number of users the server can support drops exponentially. The system hits a hard ceiling where adding more users results in Out-Of-Memory (OOM) errors and server crashes. The 2.6 MB cost per token is a tax that every user pays for every piece of context they retain. The system cannot bypass this cost; it can only optimize how the limited 320 GB of VRAM is shared among the requests. The inability to fit 5.2 TB of KV data into 320 GB of hardware illustrates that without aggressive optimization strategies, the server simply cannot service the load. The memory capacity, specifically the KV cache, is the primary constraint on the number of concurrent users.

## 4. Batching and Speculative Decoding

If the memory calculations in the previous section suggest that serving 1000 users is impossible on a 4x NVIDIA A100 cluster (320GB total VRAM), we must ask how such servers actually function in production. The answer lies not in defying physics, but in radically optimizing how the limited hardware resources are shared. Two primary techniques—Continuous Batching and Speculative Decoding—allow the server to push throughput close to hardware limits by addressing the inefficiencies of both the decode and prefill phases.

### Continuous Batching: The Scheduler’s Trick

In a naive implementation, the server would wait for 1000 users to submit prompts, batch them together, process them, and then wait for all 1000 to finish before starting the next batch. This is inefficient because users finish at different times. Some prompts are short (a 50-token answer), while others are long (a 2000-token answer). If you batch them strictly, the GPU sits idle for the 2000-token sequence while waiting for the short sequences to finish, or worse, the short sequences hold the batch together, wasting cycles.

The solution is **Continuous Batching** (also known as in-flight batching). Instead of static batches, the scheduler manages a dynamic pool of active requests. At every decode step, the scheduler looks at the queue. If a user has finished generating (reached a stop token or max length), their request is removed from the active batch, and a new user’s request from the queue is added immediately. This ensures the GPU always has a full batch of 128 or 256 concurrent decode operations, saturating the compute units rather than letting them idle.

This technique also manages the KV cache dynamically. As new users join the batch, the scheduler allocates small, fixed-size blocks of memory (e.g., 16 tokens worth of KV vectors) for their context. This is often implemented using **Paged Attention**, where the KV cache is fragmented into non-contiguous blocks, similar to how virtual memory works in operating systems. This prevents memory fragmentation and allows the server to fit more variable-length sequences into the 320GB of VRAM. For our 1000-user scenario, continuous batching ensures that the 2.6 MB per token cost is paid only for *active* sequences, and the scheduler can aggressively evict or compress context for idle connections if necessary, keeping the aggregate memory usage within the 320GB limit by balancing the ratio of prefill-heavy and decode-heavy users.

### Speculative Decoding: Breaking the Sequential Barrier

While batching optimizes throughput by running many users in parallel, it does not solve the fundamental latency issue for a *single* user: the sequential nature of autoregressive decoding. Each token still requires a full round-trip of reading the KV cache and computing logits. This is where **Speculative Decoding** comes in.

The insight behind speculative decoding is that small models are much faster than large models. The 70B model is heavy; a 7B parameter model is light. Speculative decoding employs a "draft" model (e.g., a 7B parameter model) to guess the next $k$ tokens (e.g., 5 tokens) very quickly. The 70B "target" model, which is already loaded in the GPU, then verifies these 5 proposed tokens in a *single* parallel forward pass, much like the prefill phase.

If the 70B model accepts the first $n$ tokens from the draft, those $n$ tokens are added to the user’s context in one step. If the draft model proposed `[def, parse, json, _stream, (]` and the 70B model agrees with the first 3, the 70B model outputs 3 tokens while performing only one matrix multiplication step. The 70B model re-computes the KV cache for the accepted tokens and rolls back the rejected ones. This effectively allows the model to generate multiple tokens per inference step, dramatically reducing the time-to-first-token (TTFT) for long responses and increasing the overall tokens-per-second (TPS) throughput.

### Conclusion: Sharing the Fixed Budget

It is crucial to understand that neither continuous batching nor speculative decoding changes the fundamental physics of the 70B model. The cost of 2.6 MB per token in the KV cache remains unchanged. However, these techniques optimize *how* that fixed memory budget is utilized and *how* the compute cycles are spent.

Continuous batching ensures that the 320GB of VRAM is never wasted on idle requests or fragmented memory, allowing the system to support as many concurrent 2000-token contexts as the memory permits (roughly 50-60 concurrent users at full context, or hundreds with shorter contexts). Speculative decoding reduces the number of sequential memory reads required for long outputs, allowing the GPU to spend more time verifying and less time fetching single tokens. Together, these mechanisms allow the server to serve 1600 words of code explanation—and thousands of similar requests—to hundreds of users simultaneously, transforming a theoretically impossible memory workload into a practical, high-throughput production system.