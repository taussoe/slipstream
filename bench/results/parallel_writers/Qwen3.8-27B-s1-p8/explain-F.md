# The Concurrency of Inference: How LLM Servers Handle 1000s of Users

## 1. The Interface: From Text to Tokens

Imagine a user typing a simple question into a web interface: **"What is the capital of France?"** Before this text can influence the model, the server must translate it into a language the neural network understands. Humans communicate in characters and words, but the model operates on a discrete numerical level. The first step is **tokenization**, the process of breaking the input string into smaller units called **tokens**.

Using the Llama-2-7B model as a reference, this specific prompt is not treated as a single sentence. Instead, the tokenizer analyzes the string and splits it into meaningful chunks. It might break "What" into one token, "is" into another, "the" into a third, "capital" into a fourth, "of" into a fifth, and "France" into a sixth. In total, this short prompt becomes a sequence of **6 integer IDs**. These integers are not arbitrary; they are unique indexes into a massive vocabulary list defined during the model's training.

Once tokenized, the text is converted into a static input vector. The model does not see the letters W-H-A-T; it sees a specific integer, perhaps `1941`. This transformation is crucial because it standardizes the input. Whether the user types "France" or "france," the server ultimately maps these characters to the same integer ID (or handles casing via separate IDs), ensuring the model receives a consistent numerical signal. This static sequence of six integers is what the server receives and processes. It is the raw material from which all subsequent computation begins, bridging the gap between human language and the mathematical operations that follow.

## 2. Prefill: The Compute-Bound Phase

Now that the prompt exists as a static sequence of six integer IDs, the server initiates the "Prefill" phase. This is the model’s initial read-through of your input. Unlike the subsequent generation steps, Prefill processes all six tokens simultaneously in a single, massive matrix multiplication operation. Think of this as the GPU’s arithmetic units working in full parallelism to understand the entire context at once.

Because all tokens are handled in one go, this phase is strictly compute-bound. The bottleneck here is the number of floating-point operations (FLOPs) the GPU can execute per second, not how fast it can fetch data from memory. For a short prompt like ours, this step is remarkably fast. The model calculates the internal representations for every position in the sequence, essentially "priming" the attention mechanisms to understand the relationship between "What," "is," "the," "capital," "of," and "France."

It is crucial to note that no output tokens are generated during Prefill. The server is not writing "Paris" yet; it is merely loading the initial context into the model's working state. Once this parallel computation finishes, the model has fully digested the question and is ready to begin the sequential generation of the answer.

## 3. The KV Cache: Memory as State

To understand why memory is the primary constraint in serving large language models, we must look at what happens *during* the Prefill phase that was just described. When the model processes the six tokens of the prompt—"What," "is," "the," "capital," "of," "France?"—it does not merely read them in a single, stateless pass. Instead, the attention mechanism within each layer of the Llama-2-7B model performs a complex calculation. For every token, the model generates two distinct vectors: a **Key** vector and a **Value** vector. These vectors represent the token’s identity and its contribution to the meaning of the sequence, respectively.

If the model were to discard these values after processing, it would have to re-calculate the attention relationships between "capital" and "France" from scratch every single time it tried to predict the next word. This would be catastrophically inefficient. To solve this, the server allocates a specific region of GPU memory known as the **Key-Value (KV) Cache**. During Prefill, the model writes the Keys and Values for all six input tokens into this cache. 

Think of the KV Cache as a persistent journal or a lookup table. It stores the mathematical state of the prompt so that when the model moves on to generating the first output token, it can instantly reference how "capital" relates to "France" without doing any redundant arithmetic. This cache is not a temporary buffer; it is a static storage block that remains in high-bandwidth memory (HBM) for the entire duration of the user's request.

The size of this memory allocation is directly proportional to the length of the sequence and the number of active users. In our running example, the initial block for these six tokens is relatively small. However, this is just the beginning. As the model generates more tokens, this cache will grow. For now, it is important to recognize that the Prefill phase has two outputs: the computed probability for the next word, and a physical footprint in the GPU’s VRAM. This footprint is the state of the conversation. As long as the user’s connection is open, this memory is reserved exclusively for them. The server is now holding a "snapshot" of the user's context in its most volatile and expensive resource: the GPU memory.

## 4. Decoding: The Sequential Bottleneck

Now that the server has processed the initial six tokens and primed the attention context via the KV cache, it is ready to generate the response. This is the **Decode** phase. Unlike prefill, which handled all input tokens in one parallel burst, decoding is strictly sequential. The model predicts the single next token—let’s say, token ID #42, which maps to "Paris"—based on the prompt and the stored state. It appends this new token to the sequence and updates the KV cache.

Here lies the critical bottleneck: the model cannot generate the eighth token until it has successfully computed the seventh. This is an **auto-regressive dependency**. Each step requires the model to perform a full forward pass through the network layers to compute the new logits, even though the actual computation for a single token is significantly lighter than processing the entire prompt. Because these steps must occur one after another, the latency accumulates. We refer to the time it takes to produce the very first output token as **Time To First Token (TTFT)**, which is largely determined by the prefill phase. However, the time between subsequent tokens is known as **Inter-Token Latency (ITL)**.

For a user waiting for a long-form answer, ITL is the dominant experience. If the model takes 20 milliseconds to generate each token, a 100-token answer takes two seconds. This serial nature means that the GPU is often underutilized in compute terms because it is waiting for memory operations and sequential logic to complete each step. In this step, we assume the simplest strategy: **greedy decoding**, where the model always picks the highest-probability token. While this ensures consistency, it highlights the raw cost of the sequential process. The server is now locked into a loop: compute, sample, append, repeat. This loop is the fundamental unit of work for every single user currently connected to the server, and as we will see in the next section, the method used to select that next token can vary, but the sequential constraint remains absolute.

## 5. Sampling: Choosing the Next Word

Now that the model has processed the prompt and begun decoding, it must select the actual next token. The Llama-2-7B model does not simply output the most likely word; instead, it produces a probability distribution over its entire vocabulary (approximately 32,000 tokens). Internally, the model generates raw scores called *logits* for every possible token in the vocabulary. These logits are passed through a *softmax* function, which converts them into normalized probabilities that sum to 1.

For our running example, after the token "Paris" is generated, the model calculates probabilities for the next token. It might assign a high probability to "is," but also non-zero probabilities to alternatives like "was," "remains," or "became." This is where *sampling* comes into play.

If we use *greedy decoding*, we always pick the token with the highest probability ("is"). However, real-world applications often use *stochastic sampling* to introduce variability and creativity. Two key parameters control this: *Temperature* and *Top-K/Top-P*.

*   **Temperature**: Adjusts the "spread" of the distribution. A low temperature (e.g., 0.2) makes the model more deterministic, strongly favoring high-probability tokens. A high temperature (e.g., 1.2) flattens the distribution, making lower-probability tokens more likely to be chosen.
*   **Top-K**: Only considers the *K* most likely tokens. For instance, Top-K=50 means "is," "was," and 48 other candidates are the only options; all other 31,950 tokens are discarded.
*   **Top-P (Nucleus Sampling)**: Selects the smallest set of tokens whose cumulative probability exceeds *P*. If Top-P=0.9, the model picks from tokens that account for the top 90% of the probability mass.

In our example, with a moderate temperature and Top-P=0.9, the server might sample "is" again because its probability dominates. But in less predictable contexts, this mechanism ensures the output remains natural yet not

## 6. The Memory Wall: Why Users Compete

Now that we understand the individual lifecycle of a request, we must look at the server as a whole. In a high-traffic environment, the server is not processing one user at a time; it is managing thousands of concurrent sessions. The primary constraint here is not compute speed, but memory capacity. Specifically, the High Bandwidth Memory (HBM) on the GPU is the hard ceiling for how many users can be served simultaneously.

Recall that every active user holds a KV cache in memory. This cache grows with the length of the conversation. If a user has an average context of 500 tokens, the server must reserve specific VRAM blocks for their Keys and Values. These blocks persist for the entire duration of the request, even if the model is momentarily waiting for the next token to be generated.

Consider a scenario where an 80GB NVIDIA H100 GPU is serving our Llama-2-7B model. The model’s weights themselves occupy a significant portion of that memory. The remaining VRAM must be shared among all active users. If we have 1,600 concurrent users, and the average context length grows, the total memory required for all KV caches can quickly exceed the available HBM.

This creates a "memory wall." Unlike compute, which can be time-sliced and shared efficiently, VRAM is a finite physical resource. When the server runs out of memory space for new KV caches, it cannot accept new requests. Incoming users are placed in a queue, waiting for an existing user to finish and release their memory slots. This is why inference at scale is often described as memory-bound rather than compute-bound. Even if the GPU’s processing cores are partially idle because they are waiting on memory transfers or sequential dependencies, the system cannot serve more users until that physical memory is freed. This saturation dictates the maximum concurrency of the system, forcing a trade-off between the number of simultaneous users and the length of context each user can maintain.

## 7. Continuous Batching: Maximizing Throughput

Even if we solve the memory overflow problem, standard static batching is inefficient. In a traditional setup, the server waits until a full batch of requests finishes before accepting new ones. Since output lengths vary wildly, the shortest users finish early, leaving GPU compute cores idle while waiting for the longest user to finish. This wastes valuable capacity.

Continuous Batching (often implemented via PagedAttention) solves this by decoupling request completion from batch scheduling. Instead of waiting for the entire batch to terminate, the server monitors memory usage in real-time. As soon as a user finishes generating their answer—say, our example user completes "Paris is the capital of France"—their allocated KV cache slots are immediately released.

This allows the system to dynamically insert waiting requests into the batch on a per-token basis. In our scenario, the moment User A’s memory is freed, User B, who has been waiting in the queue, is added to the active batch for the next decoding step. This keeps the GPU memory efficiently packed and ensures that the compute units remain saturated.

### The Efficiency Gain

By treating the KV cache like virtual memory pages, the server can manage thousands of concurrent requests without fragmentation. This technique dramatically increases throughput (tokens per second per GPU) because there are fewer idle cycles. The server no longer pauses to rearrange the entire batch; it simply swaps in new work as soon as old work completes. This dynamic packing is what allows a single H100 GPU to serve hundreds, eventually thousands, of users without the dramatic latency spikes seen in static systems.

### Setting the Stage for Latency

While continuous batching maximizes the total number of tokens processed, it does not inherently speed up the experience for a single user. The sequential nature of decoding remains the primary latency driver. To further reduce the wait time for each individual token, we need to look at techniques that optimize the decoding process itself, such as speculative decoding.

## 8. Speculative Decoding: Latency Reduction

While continuous batching maximizes the total number of tokens produced per second across all users, it does not inherently speed up the response for any single individual. A user still suffers from Inter-Token Latency (ITL) because the large target model must process one token at a time. Speculative Decoding addresses this sequential bottleneck by leveraging a smaller "draft" model to predict future tokens, which the large "target" model then verifies in parallel.

Consider our running example: "What is the capital of France?" After prefilling and generating "Paris," the server faces the sequential cost of generating "is," "the," "capital," "of," and "France." Instead of letting the Llama-2-7B model generate these five tokens one by one, we employ a much smaller draft model (e.g., a 1B parameter model) that is significantly faster. The draft model rapidly generates a sequence of five candidate tokens: "is the capital of France." This step is computationally cheap because the draft model is lightweight.

The critical step follows: the Llama-2-7B model takes the entire sequence of five candidates and processes them in a single, parallel pass. Because the large model's computation is parallelizable (similar to the prefill phase), verifying five tokens takes roughly the same amount of time as verifying just one. It checks the probability distribution for each position. In this example, the large model confirms that "is" is the most likely next token, "the" is the next, and so on, matching all five guesses. Because the draft model was accurate, the server immediately accepts all five tokens as the final output.

This results in a massive latency reduction. What would have taken five sequential decode steps (each with high ITL) now completes in one verification step plus the time to run the small draft model. If the draft model had guessed "Paris is a city," the large model would accept "Paris" and "is" (if valid), reject "a," and then resume standard sequential decoding from that point. The "rollback" process ensures correctness is never compromised; the output is identical to what pure greedy or sampled decoding would produce, just arrived faster.

The trade-off here is that we utilize extra compute resources to run two models. However, since the draft model is small, the overhead is low compared to the time saved by skipping sequential steps. For memory, the draft model requires only a fraction of the VRAM used by the target model, so it fits within the existing constraints without displacing the KV caches of other users.

### Conclusion: Scaling to 1600 Users

By combining these techniques, the LLM server transforms a serial, memory-constrained process into a high-throughput, low-latency service. Tokenization standardizes the input. Prefill primes the context efficiently. The KV cache allows rapid sequential generation by avoiding recomputation, though it remains the primary memory constraint. Continuous Batching ensures that the GPU stays busy by dynamically swapping users in and out, maximizing throughput. Finally, Speculative Decoding reduces the perceived latency for individual users by collapsing multiple sequential steps into single parallel verifications.

Together, these mechanisms allow a single GPU cluster to serve approximately 1600 concurrent users. The server intelligently manages the memory wall by packing requests tightly and using compute to mask latency. For the software developer, the key takeaway is that LLM serving is not just about running a neural network; it is about orchestrating memory, batching, and verification strategies to balance the fundamental trade-off between how fast a single user gets an answer and how many users can be served simultaneously.