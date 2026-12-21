# How LLM Servers Handle Concurrent Users: A Developer's Guide

## 1. The Prompt Journey and the Prefill Phase

Before any computation begins, the server must translate human language into a format the hardware understands. When a user submits the prompt "What is the capital of France?", this text does not travel to the GPU as characters. Instead, a tokenizer breaks the string into discrete units called tokens. In modern Large Language Models (LLMs), these are typically sub-word fragments. Our example sentence might be split into five tokens: "What," "is," "the," "capital," and "of France?". Each token is mapped to a unique integer ID based on a predefined vocabulary table. The server now holds a sequence of integers, not words.

These integers are not processed individually in sequence; they are converted into high-dimensional vectors, often called embeddings. Each integer ID indexes into a massive lookup table to retrieve a vector of hundreds or thousands of floating-point numbers. For our example, if the model uses a hidden dimension of 4096, each of the five tokens becomes a row of 4096 floating-point values. This collection forms a matrix. This stage is the first step of the "prefill" phase.

Prefill is the computational process where the model processes the entire input prompt simultaneously. Unlike the later stage of generating an answer, where output happens one token at a time, prefill leverages the parallel nature of GPU hardware. The GPU performs matrix multiplications on the entire input sequence in a single operation. It takes the embedding matrix for all five tokens and multiplies it against the model’s weight matrices to compute attention scores and hidden states. This allows the model to "see" the context of the whole question at once. The result of this heavy lifting is a set of intermediate values that represent the model’s understanding of the prompt's context.

A critical side effect of this prefill computation is the creation of the Key-Value (KV) cache. During the attention mechanism, every token in the sequence generates two specific vectors: a Key and a Value. These vectors represent the token’s role in the context and are calculated during the matrix multiplications mentioned above. For our five-token prompt, the server stores a set of Key and Value vectors for each layer of the neural network. This data is not discarded; it is stored in memory as the KV cache.

The KV cache acts as a memory of the prompt’s context. While we will not yet discuss how this cache is utilized for generating subsequent output, it is essential to understand that it is born here. If a user had sent a 4096-token context, the prefill phase would process all 4096 tokens in parallel, generating a corresponding cache size of 4096 Key-Value pairs for every layer. This phase is computationally intensive, known as compute-bound, because the GPU is busy performing massive parallel matrix operations. It sets the stage for what follows: the model now has the full context loaded into the KV cache, ready for the next phase of processing. Until the prefill is complete, no response tokens can be generated. The latency experienced here is the "time to first token," a metric distinct from the later steps where the actual answer is constructed. The server has successfully transformed raw text into numerical context and stored the necessary attention states, bridging the gap between static input and dynamic generation. This transition from parallel processing of known text to sequential generation of unknown text marks the boundary between the prefill and the decoding phases that follow.

## 2. Autoregressive Decoding and Token Sampling

Now that the model has digested your question, it begins to write the answer. This second stage is known as **decoding**. Unlike prefill, where the GPU crunched all the input tokens simultaneously, decoding is strictly sequential. The model generates one single token at a time, appending it to the context before deciding what comes next. This is called **autoregressive generation** because the prediction for the next word depends entirely on the words that came before it.

Let’s return to our example: `"What is the capital of France?"`. The prefill phase just finished, and the model is ready to output the first word of the answer. It looks at the entire prompt and produces a probability distribution across its entire vocabulary (thousands of potential words). However, it doesn’t just pick the highest probability blindly. It uses a **sampling strategy** to select the final token. If you set the "temperature" parameter to 1.0, the model chooses tokens probabilistically based on their likelihood. If you set it to 0.0, it always picks the most likely word. For instance, if the model estimates `"Paris"` has a 90% chance and `"London"` has a 5% chance, standard sampling will likely select `"Paris"`.

Here is the critical performance detail: once `"Paris"` is selected, the model hasn’t finished. It needs to determine the next token (perhaps a period or a comma). It cannot process this new token in isolation; it must re-contextualize it against everything that has come before. This is where the **KV cache** from Part 1 becomes essential. Remember that prefill stored the Key and Value vectors for every token in the input prompt. During decoding, we do not recalculate those old keys and values. Instead, when the model processes the new `"Paris"` token, it calculates its specific Key and Value vectors and **appends** them to the existing cache. The attention mechanism then looks at this growing cache to ensure the new token makes sense in the context of the previous prompt and previously generated words.

This process repeats step-by-step. Generate a token, update the cache, sample the next token, update the cache again. Each step is a tiny computational loop, but they are chained sequentially. You cannot generate the fifth word until the fourth is confirmed and stored. This sequential dependency is why decoding is often slower per-token than prefill is per-token; it is a one-by-one assembly line.

For your developer intuition, think of this phase as the "tail latency" of the request. While prefill happens in one big burst, decoding can last for seconds or even minutes if the user asks for a long essay. The metric to watch here is **latency per token**. If the server is healthy, this latency should be consistent and low (ideally under 100ms). If the GPU is overloaded or the cache is too large to fit in fast memory, this step slows down drastically, causing the user’s text to appear with stutters or pauses.

### Summary of the Decode Loop

1.  **Input**: The last generated token (or the final prompt token if it’s the first step).
2.  **Computation**: The model calculates the attention weights using the *current* token’s keys/values and the *entire* history stored in the KV cache.
3.  **Update**: New Key/Value vectors for the current token are written into the cache.
4.  **Sampling**: A token is chosen from the resulting probability distribution.
5.  **Repeat**: The chosen token becomes the input for the next iteration.

This loop continues until the model predicts a "stop" token (like a newline or end-of-sequence marker) or hits a maximum length limit. Only then is the full response ready to be sent back to the user.

## 3. The Memory Wall and Why It Limits Concurrency

Now that we understand the mechanics of token generation, we face a hard physical constraint: GPU memory. While the model weights themselves are static—loaded once and read-only—they consume a massive chunk of the available Video RAM (VRAM). However, the dynamic memory usage is dominated by the Key-Value (KV) cache introduced in the prefill phase.

Recall that for every token in the context, the model must store attention keys and values for every layer of the transformer network. This storage grows linearly with the sequence length. As users join the server, each one requires their own unique KV cache to maintain the state of their specific conversation. If you have 100 concurrent users, the server is not just holding the model weights; it is holding 100 distinct copies of growing KV caches.

Let’s quantify this using our running example. Assume we are serving a large model (e.g., a 70-billion parameter version) on an NVIDIA H100 GPU with 80GB of VRAM. The model weights themselves might occupy 40GB (using 16-bit precision, or 20GB with 8-bit quantization). Let’s assume we use 4-bit quantization to save space, leaving us with 60GB of VRAM available for the KV cache and temporary activations.

Consider a user engaging in a conversation. If the current context length is 512 tokens, the memory footprint for the KV cache can be estimated. For a typical large transformer, the KV cache per token might consume roughly 0.5MB to 1MB, depending on the number of heads and hidden dimensions. Let’s estimate a conservative 0.5MB per token per layer-group, scaled by the number of layers. For a complex model, a single 512-token sequence might consume approximately 1GB to 2GB of VRAM.

If we have 100 users active, each with a 512-token context, the total KV cache memory requirement would be between 100GB and 200GB. This immediately exceeds our available 60GB of VRAM. In reality, the server hits a "memory wall" long before it reaches 100 users. It might max out at 20-30 concurrent users, depending on the exact context lengths and quantization strategies.

This limit is not a software bug; it is a hardware reality. The GPU cannot perform matrix multiplications for more users than it can fit in its fast, on-chip memory. Once the VRAM is full, the server cannot accept new requests. It cannot "swap" these caches to the slower system RAM (CPU memory) without introducing massive latency, as the data would have to be moved back and forth for every single token generated.

Furthermore, because the KV cache grows as the conversation continues, the memory pressure is dynamic. A user who starts with a short prompt uses less memory initially. As they continue the chat, their context grows from 512 tokens to 2048, and their memory footprint quadruples. This means the server’s capacity is not fixed; it shrinks as conversations get longer. Eventually, if the server tries to onboard a new user, it must check if there is enough free VRAM to accommodate not just their initial prompt, but a reasonable buffer for future tokens. If there isn't, the request is rejected or queued.

Thus, the number of concurrent users a server can handle is fundamentally determined by the equation: **(Total VRAM - Model Weights) / (KV Cache per User)**. As sequence length increases, the denominator grows, and the number of concurrent users that can be served drops. This linear relationship between memory usage and user count is the primary bottleneck that prevents a single GPU from serving thousands of users simultaneously, setting the stage for the optimization techniques needed to overcome this limit.

## 4. Scaling Through Batching and Speculative Decoding

While the memory wall sets a hard ceiling on how many conversations a server can hold at once, it does not dictate how efficiently we can process them. A naive server might process users one by one, waiting for each long response to finish before accepting the next request. This leaves the GPU idle for most of the time. To maximize throughput, modern LLM servers employ two key strategies: continuous batching and speculative decoding.

### Continuous Batching

In traditional static batching, a group of requests enters the server and must all finish before the next group can start. If one user’s prompt generates a short answer while another generates a long one, the GPU sits idle waiting for the longest response. Continuous batching solves this by allowing the server to add new requests to an active batch and remove finished ones dynamically.

Consider our running example. Instead of waiting for User A to finish their response to "What is the capital of France?" before processing User B’s query, the server places both into the same batch. Because the computational core of the model (matrix multiplications) benefits from operating on large matrices, processing 16 requests simultaneously is far more efficient than processing them one by one. This technique, often called "iteration-level scheduling," ensures the GPU remains saturated. In our example, batching 16 requests allows the server to achieve a high token-per-second rate for all users, drastically reducing perceived latency compared to sequential processing. The GPU performs the heavy lifting for everyone at once, amortizing the cost of loading model weights across all active requests.

### Speculative Decoding

Even with batching, the decode phase remains bottlenecked by memory bandwidth: the model must load its weights from VRAM to compute each single token. Speculative decoding attacks this bottleneck using a "draft model." This is a smaller, faster version of the same LLM (e.g., a 7B parameter model paired with a 70B target model).

Here is how it works in our example:
1. The small draft model quickly predicts a sequence of 5 tokens: "Paris is the capital of France."
2. These 5 tokens are fed into the large 70B model, but **in parallel**. The large model processes all 5 tokens at once (similar to the prefill phase) to verify them.
3. If the large model agrees with the draft, all 5 tokens are accepted. If it disagrees at the third token, the server reverts to the last correct state and generates the next token normally.

Because the large model processes multiple candidate tokens in a single pass, it often "gets lucky" and accepts several tokens at once. This reduces the number of times the large model’s weights need to be loaded from memory. In practice, speculative decoding can speed up the decode phase by 2x to 4x, effectively breaking through the sequential latency barrier.

### Conclusion

By combining these techniques, an LLM server transforms from a serial processor into a high-throughput system. Continuous batching maximizes compute utilization across concurrent users, while speculative decoding minimizes the latency per token for individual requests. Together, they allow a single GPU to serve thousands of users efficiently, turning the memory-limited constraints identified earlier into manageable throughput metrics. The result is a responsive, scalable service where "What is the capital of France?" returns instantly, regardless of how many other users are typing their own questions.