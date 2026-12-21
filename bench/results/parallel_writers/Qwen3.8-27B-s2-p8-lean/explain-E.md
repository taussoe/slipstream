# Scaling LLM Servers: From Prompts to Parallelism

## 1. Tokenization and Prefill

To understand how a server handles a request, we must first look at how the model receives it. When a user submits a prompt, such as "Explain why the sky is blue," the raw text does not go directly into the neural network. The system first passes it through a tokenizer, which breaks the string down into smaller chunks called tokens. These tokens are not necessarily single words; they might be parts of words or even individual characters, depending on the encoding scheme. For our example, the prompt might be converted into a sequence of 15 unique integer IDs. These IDs are then looked up in a massive lookup table to become vectors of numbers, or embeddings.

This conversion allows the model to understand the statistical relationships between concepts. However, simply converting the text is only the first step. The server must process this entire sequence of tokens to establish the context for the response. This is the "prefill" phase. Unlike the subsequent generation phase, prefill is highly parallelizable. The model takes all 15 tokens and processes them simultaneously through its layers of attention and feed-forward networks.

In a Transformer architecture, each token attends to all previous tokens. During prefill, the model calculates the attention scores for every combination of tokens in the prompt. Because all tokens are known upfront, the server can use the GPU’s matrix multiplication capabilities to compute the hidden states for all 15 positions in one single, fast pass. This is computationally efficient because the operations are dense and can be executed across many cores at once.

By the end of the prefill phase, the server has a complete understanding of the user’s intent. The internal state of the model is now "warmed up" with the context of the question. The output of this phase is a probability distribution over the entire vocabulary, predicting what the first word of the response should be. For instance, the model might predict that "The" is the most likely next token.

This single-pass processing is distinct from what follows. Prefill sets the stage, creating a foundation of context that will be used to generate the response. It is a one-time cost for each prompt, after which the system shifts into a different mode of operation. The heavy lifting of understanding the question is done, and now the focus turns to the sequential process of constructing the answer, one piece at a time, building upon the foundation laid by the prefill.

## 2. Autoregressive Decoding Loop

Now that the server has processed your initial input, it must generate the response. This happens in the "decode" phase, which is fundamentally different from the prefill stage. During prefill, the model processed all your tokens simultaneously. In decoding, the model generates the response one single token at a time. This is called autoregressive generation because the next token depends on all the previous ones.

Let’s continue our running example. Suppose the user asked, "Explain why the sky is blue." After prefilling these words, the model predicts the first output token. It might choose the word "The". The server appends this token to the sequence. Now, the context is no longer just the user's prompt; it is the prompt plus the first generated token. For the second step, the model reads this entire expanded context to predict the next token, which might be "sky." It then appends "sky" to the sequence. This loop repeats: generate one token, append it to the history, use the new history to predict the next token.

This process is sequential. The model cannot skip ahead. It cannot generate the tenth word of the sentence until it has decided on the first nine. This is because the attention mechanism inside the Transformer model requires the model to "look back" at every previous token to understand the current context. If the server tried to generate multiple tokens in parallel without knowing the preceding ones, the output would be incoherent.

For our developer, this loop is where the real time consumption occurs. If the server generates a 100-word answer, it must execute this single-token generation step 100 times. Each step involves running the entire neural network forward pass, but only for the new token. The computation is much lighter than prefill, but the latency accumulates with every iteration.

At the end of each decode step, the server has a probability distribution for the next possible token in the vocabulary. It must now decide which token to actually output. It does not simply pick the most likely word every time, as that would lead to repetitive and robotic text. Instead, it uses a sampling strategy to select the next token based on the probabilities, introducing a controlled amount of randomness to keep the text natural and varied.

This selection process is critical. It determines whether the response is factual and precise or creative and diverse. The server administrator configures these sampling parameters, such as temperature and top-p, to match the user’s intent. For a coding assistant, the parameters might be strict, ensuring grammatical correctness. For a creative writer, the parameters might be looser, allowing for more unusual word choices.

Once the token is selected, it is sent to the user, usually streaming it over the connection so they see the text appearing in real-time. The server then loops back to the beginning of this section, appending the new token to the context and preparing to predict the next one. This cycle continues until the model generates a special "stop" token, indicating that the response is complete, or until a maximum length limit is reached.

This sequential nature of the decode loop is the primary bottleneck for latency. While the GPU is powerful, it is often waiting for the result of the previous token to calculate the next. Understanding this bottleneck is essential for gras why techniques like batching and speculative decoding are necessary to make these servers efficient at scale. The server is constantly managing this loop for many users, trying to keep the GPU busy without slowing down the individual responses.

## 3. Sampling Strategies

Once the model processes the context and the initial generated tokens, it outputs a vector of numbers for every word in its vocabulary. For a large model, this might be 100,000 numbers. Each number represents the raw "score" or logit for a specific word. These scores are not probabilities yet; they can be negative, positive, or zero. To turn these into a usable format, the system applies a mathematical function called Softmax. This converts the raw scores into a probability distribution where all values are between 0 and 1, and they sum to exactly 1. If the model has just generated "The" and "sky," the resulting distribution might assign a 40% probability to "is," a 15% probability to "appears," and 0.5% to "banana."

At this stage, a simple rule could pick the single highest probability word. This approach is called greedy decoding. It is deterministic: if you ask the same question, you always get the same answer. While efficient for fact-based retrieval, it often leads to repetitive or rigid text. In our running example, if "is" has the highest score, greedy decoding would always choose it, potentially leading to a monotonous response like "The sky is blue. The sky is blue."

To produce more natural and varied text, servers employ sampling strategies that introduce controlled randomness. The most common parameter is temperature. Temperature acts as a divisor for the logits before the Softmax function is applied. A temperature of 0.7, for instance, reduces the impact of the logit differences, "flattening" the probability distribution. This means that lower-probability words have a better chance of being selected. If the temperature is set very high, the distribution becomes nearly uniform, and the model might pick "banana" despite its low score, resulting in incoherent output.

Server administrators adjust these parameters based on the user’s intent. For a coding assistant, a low temperature (like 0.1) ensures syntactic correctness and logical consistency. For a creative writing tool, a higher temperature (like 0.8) encourages novel and diverse phrasing. By adjusting the probability distribution before the final selection, the server balances coherence with creativity. This step is crucial because it transforms the model’s statistical output into the actual text stream that the user sees. The choice of temperature directly affects the diversity of the responses generated in the subsequent decode steps, ensuring that the autoregressive loop does not get stuck in repetitive patterns while still maintaining grammatical structure and logical flow.

## 4. The KV Cache Mechanism

At this point, a critical inefficiency becomes apparent. During the autoregressive decode loop described in Section 2, the model calculates the probability distribution for the next token based on the entire context. A naive implementation would re-read the input prompt and all previously generated tokens, running them through the model’s attention layers from scratch for every single new token. If your response is 500 tokens long, the server would process the original 10-token prompt and 499 previously generated tokens 500 times. This is computationally wasteful because the attention calculations for the earlier tokens remain constant; the "past" does not change when the "present" evolves.

To eliminate this redundancy, LLM servers utilize a mechanism called the Key-Value cache (KV cache). In a Transformer architecture, the attention mechanism relies on two types of data derived from each token in the sequence: Key vectors and Value vectors. These vectors encapsulate the statistical features of the token relative to the rest of the sequence. The KV cache is a dedicated memory buffer that stores these computed Key and Value pairs for every token that has already been processed.

When the model generates the second token, it does not reprocess the first token. Instead, it computes the new Key and Value vectors for the newly added token and appends them to the cache. When generating the third token, the model retrieves the stored Keys and Values for the first two tokens from the cache and only processes the new token’s vectors. This transforms the computational complexity of the decode phase from quadratic (re-processing all previous tokens each time) to linear (processing only the single new token while reading from memory).

Let’s return to our "blue sky" example. After the prefill phase, the KV cache holds the Key-Value pairs for the 10 tokens of the prompt. As the server generates "The," it stores the new pair. As it generates "sky," it stores another. By the time the model has generated "is," the cache holds 13 pairs. The GPU no longer performs heavy multiplications for the history; it simply performs fast memory reads to fetch the stored vectors. This makes the decode phase memory-bound rather than compute-bound. The speed of generating text now depends heavily on how quickly the GPU can fetch these cached values from its high-speed VRAM, a constraint that will prove central to the server's capacity in Section 5.

## 5. Memory Constraints on Users

Now that you understand the KV cache, the physical bottleneck becomes obvious. While the GPU has significant computational power (FLOPS), its memory (VRAM) is limited. The KV cache is not a temporary scratchpad that gets cleared after each response; it lives in GPU memory for the entire duration of a user’s session to avoid redundant calculations.

Let’s look at the math. For a model with 32 layers, a hidden dimension of 4096, and using a 2-byte (FP16) data format, the memory cost for the KV cache per token is calculated as:

`Memory per token = 2 (Key + Value) * 32 (layers) * 4096 (dim) * 2 bytes = 512 KB`

If our user’s prompt was 15 tokens and they generate a 500-token response, the total context length is 515 tokens. The memory footprint for this single user is approximately `515 * 512 KB ≈ 255 MB`.

Now, consider a high-end GPU like an NVIDIA A100, which has 80 GB of VRAM. A significant portion of this is reserved for the model’s weights themselves (often tens of gigabytes for a large LLM). Assume 60 GB is available for serving users. If each active user consumes 255 MB of VRAM for their KV cache, the server can only hold roughly `60,000 MB / 255 MB ≈ 235` concurrent users in memory at any given time.

If a 236th user requests an answer, their KV cache cannot fit. The server has two options:
1.  **Evict:** Swap the least active user’s cache to slower system RAM (CPU memory), which drastically slows down that user’s next response.
2.  **Reject:** Queue the new request until an existing user finishes and frees up memory.

This is why memory, not compute speed, often limits the number of simultaneous users (concurrency). As responses get longer, the cache grows linearly, eventually forcing the server to evict other users. This constraint dictates that a well-designed LLM server must be extremely efficient with memory allocation, constantly monitoring VRAM usage to decide which requests can be actively served and which must wait.

## 6. Dynamic Batching Techniques

Imagine the server is currently handling three independent requests: one from a user asking for a poem, one from an API client generating code, and one from a mobile app summarizing news. If the server processes these one at a time, the GPU spends the vast majority of its clock cycles idle, waiting for the previous request to finish its memory-bound operations before starting the next. This is where dynamic batching enters the picture.

In traditional software, a batch is a fixed-size chunk of data processed together. In LLM serving, "dynamic batching" is a flexible strategy where the inference engine maintains a queue of incoming requests and dynamically groups them into a single batch for the decode phase. The goal is to maximize GPU utilization by ensuring that the compute units are always busy working on multiple users’ tokens simultaneously.

Let’s continue our running example. Suppose the user asking about the blue sky is in the decode phase, having just generated the word "scattering." At the same moment, two other users have requests in the queue. The server’s scheduler checks the available VRAM (referenced in Section 5). It sees that the KV caches for these three users fit comfortably within the memory limits. Instead of waiting for the "sky" request to finish, it combines the current decode steps of all three users into a single batch.

Here is the key insight: the "sky" request is now at token 15, the "code" request is at token 42, and the "news" request is at token 7. Their contexts are different, and their KV caches are separate. However, the mathematical operations required to calculate the next token for each are identical in structure—they are all matrix multiplications involving attention and feed-forward layers. By batching them, the server performs these operations for all three users in a single GPU pass. The GPU’s massive parallel architecture is designed for exactly this: processing large matrices of numbers.

This increases throughput significantly. Instead of three separate sequential passes through the model, the server performs one pass that handles three users' computations concurrently. The latency for each individual user is not drastically reduced (they still wait for their specific token), but the total number of users served per second (throughput) spikes.

There is a trade-off, however. Batching too many users can lead to increased latency for each individual request because the GPU must process a larger batch size before moving to the next step. The server constantly balances this by monitoring GPU utilization and memory pressure. If the queue grows too long, it might process smaller batches to ensure low latency for waiting users, or it might pack more users into a batch if the GPU is underutilized. This dynamic adjustment ensures that the server remains responsive while maximizing the efficiency of the hardware, effectively smoothing out the bursty nature of user traffic.

## 7. Speculative Decoding Concept

Imagine you are watching our server handle the "weather in Paris" prompt from Part 1. The autoregressive loop in Part 2 is efficient in terms of compute, but it is slow in terms of latency. Why? Because generating each new token requires a full round trip through the massive transformer model to calculate the probability distribution. If the response requires 50 tokens, that is 50 sequential passes through the model. For a user waiting for a chat interface, this feels sluggish.

This is where speculative decoding enters the picture. Instead of waiting for the big, heavy model (let’s call it the "Target Model") to generate one token at a time, we introduce a second, much smaller and faster model (the "Draft Model"). This Draft Model is often a fraction of the size of the Target Model—perhaps a 1-billion-parameter version of a 70-billion-parameter system.

The process works in two stages: **Drafting** and **Verification**.

First, the Draft Model takes the current context and rapidly generates a sequence of *k* tokens in parallel. Because it is so small, it can do this almost instantly. Let’s say our Draft Model guesses the next five words for the blue sky question: "light", "hits", "atmosphere", "particles", "scatter".

Next, the server passes these five guessed tokens to the Target Model. Crucially, the Target Model does not generate one token; it processes all five of these candidates simultaneously in a single forward pass. The Target Model then evaluates the probability of each guessed token.

There are two outcomes:
1.  **Acceptance:** If the Target Model agrees with the Draft Model’s choices (based on the sampling strategy in Part 3), the server keeps all five tokens and appends them to the output in one go. The user effectively gets five words of progress with only one pass through the heavy model.
2.  **Rejection:** If the Target Model disagrees with a specific token (say, the third word), it stops the sequence. It discards the incorrect guess and all subsequent guesses. However, it *does* keep the token that it would have generated instead for that position. The server then resumes the normal decode loop from there.

Because the Draft Model is so much faster and cheaper to run, the cost of "guessing" is negligible compared to the cost of running the Target Model. If the Draft Model is even moderately accurate, the server generates multiple tokens per Target Model pass. This significantly reduces the latency for the user.

This technique trades a small amount of extra compute (running the Draft Model) for a large reduction in sequential latency. It turns the strictly sequential nature of the autoregressive loop into a "jump ahead" mechanism, provided the big model validates the small model’s predictions.

## 8. Combined Throughput Optimization

To understand how a production LLM server achieves high performance, we must look at how batching and speculative decoding work together. Individually, these techniques address different bottlenecks: dynamic batching maximizes the utilization of the GPU’s compute units by grouping multiple user requests, while speculative decoding optimizes the latency of the autoregressive loop by predicting multiple tokens in parallel. However, the true power of a modern inference engine lies in their synergy.

Consider our running example where a user asks, "Explain why the sky is blue." The server does not simply queue this request and wait for the GPU to be free. Instead, the scheduler aggregates this prompt with other concurrent requests to form a batch. If the GPU has enough VRAM (as discussed in Section 5), it processes these prompts together. This batch processing ensures that the expensive "prefill" and "decode" operations are not wasting cycles on idle memory access. The GPU is kept busy performing matrix multiplications for all active users simultaneously, maximizing throughput.

However, high throughput does not necessarily mean low latency for a single user. Here, speculative decoding enhances the experience. While the large Target Model is busy processing the batch of requests, it might still take several seconds to generate a 50-token response sequentially. By employing a small Draft Model to guess the next few tokens and verifying them in a single pass of the Target Model, the effective latency for each user is reduced. If the draft is correct, the server gains multiple tokens per iteration. This means that even within a large batch, the individual responses complete faster because fewer total forward passes are required per token.

This combination allows the server to scale horizontally and vertically. It can handle thousands of concurrent connections by efficiently packing their KV caches into GPU memory and batching their computations. Simultaneously, it ensures that each user experiences rapid token generation through speculative decoding. The result is a system that is both efficient in resource usage (high throughput) and responsive in user experience (low latency). By treating the GPU not as a single-threaded processor but as a parallel machine that must be kept saturated with work, the server can serve a vast number of users without compromising the quality or speed of the responses.

In conclusion, scaling LLM servers is not just about having a bigger model. It is about orchestrating the intricate dance of tokenization, attention caching, memory management, and parallel computation. By understanding these components—from the initial token conversion to the final batch verification—developers can appreciate the complex engineering required to deliver instant, intelligent responses at scale. The server is not just running a model; it is managing a high-throughput, memory-constrained pipeline that balances compute, latency, and concurrency to deliver value to every user, one token at a time.