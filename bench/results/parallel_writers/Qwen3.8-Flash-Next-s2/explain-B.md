# Scaling LLM Inference: A Backend Developer's Guide to Concurrency

## Part 1: The Anatomy of a Prompt and the Prefill Phase

To understand how a large language model (LLM) server handles concurrency, we must first decompose the atomic unit of computation: the token. For a backend developer accustomed to processing strings or integers, a token is best understood as a sub-word unit. It is not necessarily a whole word, but a chunk of characters that the model’s tokenizer maps to a unique integer ID. For instance, the string "Hello" might be one ID, while "world" might be another, and a common phrase like "ing" might have its own dedicated ID. This mapping converts human language into the numerical sequences required for tensor operations.

Consider our running example: the user submits the prompt `"What is 2+2?"`. The first step is tokenization. The server’s tokenizer breaks this string into a sequence of integer IDs, for example, `[Token_What, Token_is, Token_2, Token_+, Token_2, Token_?]`. These IDs are then embedded into high-dimensional vectors. Assuming a model with a hidden dimension size of 4096, each token becomes a vector of 4096 floating-point numbers.

The first computational phase is the **Prefill Phase**. During this stage, the entire sequence of token embeddings is fed into the Transformer architecture in parallel. The Transformer is a neural network architecture heavily reliant on self-attention mechanisms. Because the entire prompt is known upfront, the model can compute the attention scores and hidden states for all input tokens simultaneously. This is a highly parallelizable operation, akin to a large matrix multiplication that saturates the GPU’s floating-point compute units (FLOPs).

For a developer familiar with web servers, you can think of the Prefill Phase as the request processing time for the initial input. It is compute-bound. The time taken to complete this phase determines the **Time to First Token (TTFT)**. In our example, the model processes `[What, is, 2, +, 2, ?]` all at once. It does not yet know what the answer is; it simply builds the internal contextual representation of the question. This phase is critical for latency. If the prompt is very long, the prefill phase takes longer, increasing TTFT. However, crucially, during prefill, the model has not yet entered the sequential generation loop. It has merely prepared the internal state required to predict the next token. This distinction is vital because the computational cost of prefill scales linearly with the length of the input, whereas the cost of generation (discussed next) scales with the output length and introduces sequential dependencies.

## Part 2: Sequential Decoding and the Stochastic Nature of Generation

Once the prefill phase completes, the model has a contextual understanding of `"What is 2+2?"`. Now begins the **Decode Phase**, also known as generation. Unlike the parallel prefill, this phase is strictly sequential and autoregressive. The model predicts one token at a time.

Continuing our example, after processing the input, the model attempts to predict the first output token. Based on the internal state derived during prefill, the model outputs a vector of raw scores called **logits**. These logits correspond to the model’s unnormalized confidence for every single token in its vocabulary (which might contain 50,000+ tokens). To convert these logits into probabilities, the server applies a softmax function. This produces a probability distribution over the entire vocabulary. For the prompt `"What is 2+2?"`, the model might assign a 99% probability to the token `"="` and a 1% probability to `"="` with a space, or other variations.

This is where **sampling** comes into play. If we used a temperature of 0.0 (greedy decoding), the model would deterministically pick the token with the highest probability. In our example, it would always pick `"="`. However, in most production LLMs, a temperature greater than 0.0 (e.g., 0.7) is used to introduce randomness and diversity. This stochastic sampling means that even for the same prompt, the output might vary slightly between runs. The server samples from the probability distribution to select the next token. Let’s assume it selects the token `"="`.

Crucially, this next token cannot be generated in parallel with others. The generation of the *second* token (e.g., `"4"`) is entirely dependent on the output of the *first* token. The model must append `"="` to its internal context, update its state, and only then can it predict the next token. This creates a bottleneck: **Generation Length** (the maximum number of tokens allowed) directly dictates the total time spent in the decode phase.

From a systems perspective, the Decode Phase is latency-bound and memory-bandwidth-bound, not compute-bound. For each new token generated, the model performs a matrix-vector multiplication (rather than the matrix-matrix multiplication of the prefill phase). Because the sequence is generated step-by-step, you cannot parallelize the generation of tokens 1, 2, and 3 for a single user. User A must wait for token 1 to be generated before token 2 can even be considered. This sequential dependency is the fundamental constraint of LLM inference and the primary reason why generating long answers is significantly slower than processing long prompts.

## Part 3: The KV Cache and the Memory Wall

If the model had to re-attend to all previous tokens from scratch for every single new token generated, the computational cost would be prohibitive. Imagine the second token `"="` being added. To predict the third token `"4"`, the attention mechanism needs to look back at `"What"`, `"is"`, `"2"`, `"+"`, `"2"`, `"?"`, and the newly generated `"="`. If we recomputed the attention keys and values for all these previous tokens at every step, the complexity would be $O(N^2)$ for a sequence of length $N$.

To solve this, inference servers employ a **KV Cache**. During the prefill phase and each subsequent decoding step, the model computes and stores the Key ($K$) and Value ($V$) tensors for every token in the sequence, for every attention head, and for every layer. These tensors represent the "memory" of the conversation so far.

Let's look at the memory cost. The formula for KV cache memory usage is approximately:
$$ \text{Memory} = 2 \times \text{Batch Size} \times \text{Number of Heads} \times \text{Number of Layers} \times \text{Hidden Dimension} \times \text{Bytes per Element} $$
The factor of 2 accounts for both Keys and Values. For a 13-billion parameter model with a 2048-token context, the KV cache consumes roughly 2.5GB of GPU memory per user.

This is the **Memory Wall**. GPU VRAM is finite. If you have a server with 80GB of VRAM, and each user requires 2.5GB just for the KV cache (excluding model weights, which might take another 20-30GB), you are severely limited in how many users you can serve.
*   80GB VRAM - 25GB for weights = 55GB remaining.
*   $55 \text{ GB} / 2.5 \text{ GB per user} \approx 22$ concurrent users.

To support 1600 concurrent users, you cannot run a single 13B model on a single GPU. You must either use a much more powerful cluster with terabytes of aggregate VRAM (e.g., 1600 users * 2.5GB = 4TB just for caches!) or optimize the model size. This is why **concurrency** in LLMs is primarily a memory allocation problem, not just a compute problem.

In our running example, when the user generates `"="`, the KV cache grows by one slot. When it generates `"4"`, the cache grows again. If the user asks a follow-up question, the cache persists, consuming memory for the entire conversation history. If the context window is filled, the server must either truncate old tokens (losing context) or reject the request. This tight memory constraint dictates the maximum batch size and forces complex memory management strategies, such as paging (PagedAttention), to avoid fragmentation and maximize the number of concurrent users.

## Part 4: Batching Strategies and Speculative Decoding

To handle 1600 concurrent users efficiently, we must move beyond naive sequential processing. The first optimization is **Batching**. Since GPU cores thrive on parallelism, we group multiple users' requests together. If 10 users are waiting for their next token, we perform the matrix-vector multiplications for all 10 users in a single batch operation. This saturates the GPU’s arithmetic units, significantly improving throughput.

However, static batching (waiting for all 10 users to finish generation before processing the next 10) is inefficient. Users finish at different times. The solution is **Continuous Batching** (also known as In-flight Batching, pioneered by frameworks like Orca). In this model, as soon as a user finishes generating (e.g., User A says "The answer is 4"), their slot in the active batch is freed, and a waiting user (User B) immediately joins the batch. This keeps the GPU fully utilized, eliminating the "dead time" associated with padding shorter sequences to the length of the longest sequence.

The second major optimization is **Speculative Decoding**. This technique addresses the sequential bottleneck of the decode phase. The idea is to use a small, fast "draft" model (e.g., 1B parameters) to propose the next 4 tokens, while the large "target" model (e.g., 13B parameters) verifies them.

1.  The draft model guesses `"="`, `"4"`, `"!"`, `"."`.
2.  The target model, which is normally limited to 1 token per step, processes these 4 tokens in parallel (similar to a prefill pass) to check if they are statistically likely.
3.  If the target model accepts `"="` and `"4"` but rejects `"!"`, the sequence stops at `"4"`, and the target model corrects the next token.
4.  If the target model accepts all 4, we have advanced 4 steps in the time it normally takes to do 1.

For our example `"What is 2+2?"`, the draft model might quickly propose `"="` and `"4"`. The large model verifies them in one pass. This effectively breaks the 1-token-per-step limitation. It significantly increases throughput for predictable outputs (like math answers) but increases latency variance (variance in time-to-first-token for the next step) because verification can sometimes fail. For 1600 users, combining continuous batching with speculative decoding allows the server to maximize GPU utilization, ensuring that the high memory costs of the KV cache are amortized across a higher volume of token generation, making the 1600-user target feasible.