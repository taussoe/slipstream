// C API of the engine (used by server/vserve.py through ctypes).
#include <exception>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cstdlib>
#include <memory>

#include <fstream>
#include <sstream>
#include <string>

#include <cuda_runtime.h>

#include "comm/comm.h"
#include "slipstream_version.h"
#include "models/dsv41.h"
#include "models/glimmer.h"
#include "models/glm5.h"
#include "models/inkling2.h"
#include "models/nemochonk.h"
#include "models/qwen35.h"
#include "models/qwen4exp.h"
#include "models/universal.h"
#include "runtime/generator.h"

using namespace ve;

// Two-node tensor parallelism (leader side): VE_TP_RANK=0 [VE_TP_IB=<verbs device>]; rank 1 runs
// `vrun <weights_r1> /dev/null` with VE_TP_RANK=1 VE_TP_PEER=<leader ip> and follows every model call.
static std::unique_ptr<Comm> make_comm() {
  const char* r = std::getenv("VE_TP_RANK");
  if (!r) return nullptr;
  const char* ib = std::getenv("VE_TP_IB");
  return std::make_unique<Comm>(std::atoi(r), ib ? ib : "rocep1s0f1,roceP2p1s0f1", "", 29555, Comm::slot_size((size_t)Qwen4Exp::MAX_ROWS / 2 * 2560 * 4));
}

// the weight file's model type ("model" in index.json): glm5_next, deepseek_v41, qwen3_5 or qwen4_exp
static std::unique_ptr<Model> open_model(const char* dir, double gb, Comm* comm) {
  std::ifstream f(std::string(dir) + "/index.json");
  char head[4096] = {};
  f.read(head, sizeof head - 1);
  if (std::string(head).find("\"glm5_next\"") != std::string::npos) return std::make_unique<Glm5>(dir, gb, comm);
  if (std::string(head).find("\"qwen3_5\"") != std::string::npos) return std::make_unique<Qwen35>(dir, gb, comm);
  if (std::string(head).find("\"muse_glimmer\"") != std::string::npos) return std::make_unique<MuseGlimmer>(dir, gb, comm);
  if (std::string(head).find("\"inkling2_loop\"") != std::string::npos) return std::make_unique<Inkling2>(dir, gb, comm);
  if (std::string(head).find("\"nemochonk\"") != std::string::npos) return std::make_unique<NemoChonk>(dir, gb, comm);
  if (std::string(head).find("\"universal\"") != std::string::npos ||
      std::string(head).find("\"llama\"") != std::string::npos ||
      std::string(head).find("\"mistral\"") != std::string::npos ||
      std::string(head).find("\"gemma\"") != std::string::npos)
    return std::make_unique<ve::models::UniversalModel>(dir, gb, comm);
  if (std::string(head).find("\"deepseek_v41\"") != std::string::npos) {   // + EXL3 overlay; VE_PF_ROWS, VE_MAX_POS
    const char* pr = std::getenv("VE_PF_ROWS");
    const char* mp = std::getenv("VE_MAX_POS");
    return std::make_unique<Dsv41>(dir, Dsv41::overlay_dir(dir), gb, comm, mp ? std::atoi(mp) : 16384, pr ? std::atoi(pr) : 512);
  }
  return std::make_unique<Qwen4Exp>(dir, gb, comm);
}

struct VeHandle {
  std::unique_ptr<Comm> comm;
  std::unique_ptr<Model> model;
  std::unique_ptr<Generator> gen;
  std::unique_ptr<Scheduler> sched;   // concurrent requests (VE_SLOTS sequences decode together)
  void* ka_buf = nullptr;             // small scratch buffer for non-destructive idle keep-alive pulse (GB10 slow-state guard)
  size_t ka_bytes = 0;
  VeHandle(const char* dir, double gb) : comm(make_comm()), model(open_model(dir, gb, comm.get())) {
    gen = std::make_unique<Generator>(*model);
    model->wait_host_prefetch();   // Qwen: serve only once the n-gram table is in page cache
    gen->calibrate();
    sched = std::make_unique<Scheduler>(*model, *gen);
    sched->set_keepalive([this] {
      model->keepalive();
      // Non-destructive 16 MiB device-memory stream pulse so GB10 never sits completely idle >13 min
      if (!ka_buf) {
        constexpr size_t N = 16ull << 20;
        if (cudaMalloc(&ka_buf, N) == cudaSuccess) ka_bytes = N;
        else { ka_buf = nullptr; ka_bytes = 0; }
      }
      if (ka_buf && ka_bytes >= 2) {
        const size_t half = ka_bytes / 2;
        cudaMemsetAsync(ka_buf, 0x5A, half, 0);
        cudaMemcpyAsync(static_cast<char*>(ka_buf) + half, ka_buf, half, cudaMemcpyDeviceToDevice, 0);
        cudaStreamSynchronize(0);
      }
    });
    gen->set_slow_recover([this] {
      // Active GB10 p-state wake-up burst: 4x 16 MiB D2D sweeps to push LPDDR5x + SM clocks back to P0
      if (!ka_buf) {
        constexpr size_t N = 16ull << 20;
        if (cudaMalloc(&ka_buf, N) == cudaSuccess) ka_bytes = N;
        else { ka_buf = nullptr; ka_bytes = 0; }
      }
      if (ka_buf && ka_bytes >= 2) {
        const size_t half = ka_bytes / 2;
        for (int i = 0; i < 4; i++) {
          cudaMemcpyAsync(static_cast<char*>(ka_buf) + half, ka_buf, half, cudaMemcpyDeviceToDevice, 0);
          cudaMemcpyAsync(ka_buf, static_cast<char*>(ka_buf) + half, half, cudaMemcpyDeviceToDevice, 0);
        }
        cudaStreamSynchronize(0);
        std::fprintf(stderr, "[telemetry] executed GB10 slow-state wake-up burst (64 MiB D2D)\n");
      }
    });
  }
  ~VeHandle() {
    sched.reset();
    if (ka_buf) { cudaFree(ka_buf); ka_buf = nullptr; }
    gen->prefix_flush();
    model->stop_follower();
  }
};

extern "C" {

typedef int (*ve_token_cb)(const int* tokens, int n, void* user);   // return 0 to stop; n = 0: between prompt chunks
typedef void (*ve_logprobs_cb)(const float* lp, const int* top_ids, const float* top_lp, int n, int top, void* user);

void* ve_open(const char* weights_dir, double arena_gb) {
  try { return new VeHandle(weights_dir, arena_gb); }
  catch (const std::exception& e) { std::fprintf(stderr, "ve_open: %s\n", e.what()); return nullptr; }
}

void ve_close(void* h) { delete static_cast<VeHandle*>(h); }

int ve_vocab(void* h) { return static_cast<VeHandle*>(h)->model->vocab(); }

// the context window the model was loaded with (positions; 0: the model does not report it)
int ve_max_pos(void* h) { return static_cast<VeHandle*>(h)->model->max_pos(); }

// the model's tokenizer.json: enables grammar-constrained decoding (ve_generate_ex json_mode). 0: ok
int ve_set_tokenizer(void* h, const char* tokenizer_json) {
  try {
    static_cast<VeHandle*>(h)->gen->set_grammars(tokenizer_json);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ve_set_tokenizer: %s\n", e.what());
    return -1;
  }
}

int ve_generate_ex(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                   unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                   ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                   int constraint_after, int constraint_escape);
int ve_generate_ex2(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb);

// returns the new token count; -1: engine error, -2: invalid json_schema (ve_generate_ex), -3 / -4 / -5: the model
// has no constrained decoding / penalties / logprobs (ve_generate_ex5)
// stats_out[9]: prompt_tokens, new_tokens, steps, drafted, accepted, prefill_s, decode_s, cached prompt tokens,
// max_new as admitted (an open request's cut to its slot)
int ve_generate(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                ve_token_cb cb, void* user, double* stats_out) {
  return ve_generate_ex(h, prompt, n_prompt, max_new, temperature, top_k, top_p, seed, draft, ignore_eos, stop_ids,
                        n_stop, cb, user, stats_out, 0, nullptr, -1, -1);
}

// ve_generate + grammar-constrained output: json_mode != 0 -> JSON matching json_schema (null / empty: any JSON),
// from the token after constraint_after (-1: from the first token); constraint_escape (-1: none) is also allowed at
// the first answer token and lifts the constraint (a tool call instead of the JSON answer)
int ve_generate_ex(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                   unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                   ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                   int constraint_after, int constraint_escape) {
  return ve_generate_ex2(h, prompt, n_prompt, max_new, temperature, top_k, top_p, seed, draft, ignore_eos, stop_ids, n_stop,
                         cb, user, stats_out, json_mode, json_schema, constraint_after, constraint_escape, 0.f, 0.f, 1.f, -1,
                         nullptr);
}

// ve_generate_ex + penalties: presence / frequency (OpenAI, over the generated tokens) and repetition (multiplicative, over
// prompt + generated; 1 = off) + logprobs (>= 0: lp_cb gets each token's log-probability and `logprobs` top
// alternatives, called before the token callback with the same tokens: lp[n], top_ids[n][logprobs], top_lp[n][logprobs];
// missing alternatives are id -1)
int ve_generate_ex4(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb, const int* cache_key, int n_grids,
                    const int* grids);
int ve_generate_ex5(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb, const int* cache_key, int n_grids,
                    const int* grids, int snap_at);
int ve_generate_ex6(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb, const int* cache_key, int n_grids,
                    const int* grids, int snap_at, float steer);
int ve_generate_ex7(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb, const int* cache_key, int n_grids,
                    const int* grids, int snap_at, float steer, float min_p);

int ve_generate_ex3(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb);

int ve_generate_ex2(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb) {
  return ve_generate_ex3(h, prompt, n_prompt, max_new, temperature, top_k, top_p, seed, draft, ignore_eos, stop_ids, n_stop,
                         cb, user, stats_out, json_mode, json_schema, constraint_after, constraint_escape, presence_penalty,
                         frequency_penalty, repetition_penalty, logprobs, lp_cb, 0, nullptr, nullptr, nullptr);
}

// vision: the largest image in tokens (0: the model has no vision tower) and the embedding width
int ve_vision_info(void* h, int* dim) {
  auto* v = static_cast<VeHandle*>(h);
  if (dim) *dim = v->model->image_dim();
  return v->model->vision_max_tokens();
}

// patches [t * gh * gw][1176] float32 (an image: t = 1; a video: t temporal pairs) -> out [t * gh * gw / 4][dim] bf16. 0: ok
int ve_vision_encode(void* h, const float* patches, int t, int gh, int gw, uint16_t* out) {
  try {
    return static_cast<VeHandle*>(h)->model->vision_encode(patches, t, gh, gw, out) ? 0 : -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ve_vision_encode: %s\n", e.what());
    return -1;
  }
}

// ve_generate_ex2 + images: prompt rows img_pos[i] .. + img_n[i] - 1 take the bf16 embeddings img_emb[i]
// ([img_n[i]][dim], ve_vision_encode) instead of their tokens'
int ve_generate_ex3(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb) {
  return ve_generate_ex4(h, prompt, n_prompt, max_new, temperature, top_k, top_p, seed, draft, ignore_eos, stop_ids, n_stop,
                         cb, user, stats_out, json_mode, json_schema, constraint_after, constraint_escape, presence_penalty,
                         frequency_penalty, repetition_penalty, logprobs, lp_cb, n_images, img_pos, img_n, img_emb, nullptr,
                         0, nullptr);
}

// ve_generate_ex3 + cache_key (null, or n_prompt ids the prefix cache compares instead of the prompt's: models whose
// image rows keep their placeholder token, e.g. Qwen's PLE reads it) + grids: n_grids (pos, gh, gw) triples, the
// prompt's images / video frame pairs as merged-patch grids at prompt positions pos .. pos + gh * gw - 1 (3D rope
// positions, Model::set_rope_grids)
int ve_generate_ex4(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb, const int* cache_key, int n_grids,
                    const int* grids) {
  return ve_generate_ex5(h, prompt, n_prompt, max_new, temperature, top_k, top_p, seed, draft, ignore_eos, stop_ids, n_stop,
                         cb, user, stats_out, json_mode, json_schema, constraint_after, constraint_escape, presence_penalty,
                         frequency_penalty, repetition_penalty, logprobs, lp_cb, n_images, img_pos, img_n, img_emb,
                         cache_key, n_grids, grids, 0);
}

// ve_generate_ex4 + snap_at: the prompt position where the prefix cache snapshots it (0: its end; GenParams::snap_at)
int ve_generate_ex5(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb, const int* cache_key, int n_grids,
                    const int* grids, int snap_at) {
  return ve_generate_ex6(h, prompt, n_prompt, max_new, temperature, top_k, top_p, seed, draft, ignore_eos, stop_ids,
                         n_stop, cb, user, stats_out, json_mode, json_schema, constraint_after, constraint_escape,
                         presence_penalty, frequency_penalty, repetition_penalty, logprobs, lp_cb, n_images, img_pos,
                         img_n, img_emb, cache_key, n_grids, grids, snap_at, 0.f);
}

// ve_generate_ex5 + steer: runtime residual-stream ablation strength (0.0 = stock, 1.0 = default abliterated; -6 if no
// steering file is loaded). Steered requests tag cache_key[0] with (steer, steer_hash) so stock and abliterated
// prompts never collide in RAM or disk prefix caches while still sharing prefixes among matching requests.
int ve_generate_ex6(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb, const int* cache_key, int n_grids,
                    const int* grids, int snap_at, float steer) {
  return ve_generate_ex7(h, prompt, n_prompt, max_new, temperature, top_k, top_p, seed, draft, ignore_eos, stop_ids,
                         n_stop, cb, user, stats_out, json_mode, json_schema, constraint_after, constraint_escape,
                         presence_penalty, frequency_penalty, repetition_penalty, logprobs, lp_cb, n_images, img_pos,
                         img_n, img_emb, cache_key, n_grids, grids, snap_at, steer, 0.f);
}

// ve_generate_ex6 + min_p: relative probability cutoff (0.0 = off; keeps tokens with P(tok) >= min_p * P(top1))
int ve_generate_ex7(void* h, const int* prompt, int n_prompt, int max_new, float temperature, int top_k, float top_p,
                    unsigned long long seed, int draft, int ignore_eos, const int* stop_ids, int n_stop,
                    ve_token_cb cb, void* user, double* stats_out, int json_mode, const char* json_schema,
                    int constraint_after, int constraint_escape, float presence_penalty, float frequency_penalty,
                    float repetition_penalty, int logprobs, ve_logprobs_cb lp_cb, int n_images, const int* img_pos,
                    const int* img_n, const uint16_t* const* img_emb, const int* cache_key, int n_grids,
                    const int* grids, int snap_at, float steer, float min_p) {
  auto* v = static_cast<VeHandle*>(h);
  if (n_prompt <= 0) { std::fprintf(stderr, "ve_generate: empty prompt\n"); return -1; }
  GenParams p;
  p.snap_at = snap_at > 0 && snap_at < n_prompt ? snap_at : 0;
  p.steer = std::isfinite(steer) && steer != 0.f ? steer : 0.f;
  p.min_p = std::isfinite(min_p) && min_p > 0.f ? min_p : 0.f;
  const size_t dim = v->model->image_dim();
  for (int i = 0; i < n_images; i++) {
    if (!dim || img_pos[i] < 0 || img_n[i] <= 0 || img_pos[i] + img_n[i] > n_prompt) {
      std::fprintf(stderr, "ve_generate: image %d out of range (pos %d, %d rows, prompt %d, dim %zu)\n", i, img_pos[i], img_n[i], n_prompt, dim);
      return -1;
    }
    p.images.push_back({img_pos[i], img_n[i], std::make_shared<const std::vector<uint16_t>>(img_emb[i], img_emb[i] + (size_t)img_n[i] * dim)});
  }
  if (cache_key) p.cache_key.assign(cache_key, cache_key + n_prompt);
  for (int i = 0; i < n_grids; i++) {
    const int* g = grids + 3 * i;
    if (g[1] <= 0 || g[2] <= 0 || g[0] < 0 || g[0] + g[1] * g[2] > n_prompt || (i && g[0] < grids[3 * i - 3] + grids[3 * i - 2] * grids[3 * i - 1])) {
      std::fprintf(stderr, "ve_generate: grid %d out of range or order (pos %d, %d x %d, prompt %d)\n", i, g[0], g[1], g[2], n_prompt);
      return -1;
    }
    p.rope_grids.insert(p.rope_grids.end(), g, g + 3);
  }
  p.presence_penalty = presence_penalty; p.frequency_penalty = frequency_penalty;
  p.repetition_penalty = repetition_penalty > 0.f ? repetition_penalty : 1.f;
  p.logprobs = lp_cb ? std::min(logprobs, 20) : -1;
  p.max_open = max_new < 0;   // negative: up to the context, as the caller's -room (see GenParams::max_open)
  p.max_new = max_new < 0 ? -max_new : max_new; p.temperature = temperature; p.top_k = top_k; p.top_p = top_p; p.seed = seed;
  p.draft = draft != 0; p.ignore_eos = ignore_eos != 0;
  p.stop_ids.assign(stop_ids, stop_ids + n_stop);
  p.json_mode = json_mode != 0;
  p.json_schema = json_schema ? json_schema : "";
  p.constraint_after = constraint_after; p.constraint_escape = constraint_escape;
  try {   // the grammar compiles here, on the caller's thread: an invalid schema fails only this request
    p.con = v->gen->make_constraint(p);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ve_generate: json_schema: %s\n", e.what());
    return -2;
  }
  // features the model lacks fail this request alone (-3 / -4 / -5); thrown on the scheduler thread they would fail
  // every running request and clear the prefix cache
  const Model& m = *v->model;
  if (p.con && !m.can_mask()) { std::fprintf(stderr, "ve_generate: this model has no constrained decoding\n"); return -3; }
  if (p.penalized() && !m.can_penalize()) {
    std::fprintf(stderr, "ve_generate: this model has no sampling penalties\n");
    return -4;
  }
  if (p.logprobs >= 0 && !m.can_logprobs()) { std::fprintf(stderr, "ve_generate: this model has no logprobs\n"); return -5; }
  if (p.steer != 0.f && !m.has_steer()) {
    std::fprintf(stderr, "ve_generate: steering requested (%.2f) but no VE_STEER file is loaded\n", p.steer);
    return -6;
  }
  if (p.steer != 0.f) {
    if (p.cache_key.empty()) p.cache_key.assign(prompt, prompt + n_prompt);
    uint32_t sb = 0;
    std::memcpy(&sb, &p.steer, 4);
    const uint32_t tag = ((uint32_t)p.cache_key[0] ^ (sb * 2654435761u) ^ (m.steer_hash() * 2246822519u) ^ 0x9E3779B9u) | 0x40000000u;
    p.cache_key[0] = (int)(tag & 0x7FFFFFFFu);
  }
  // thread-safe: concurrent callers are scheduled together (the token callback runs on the scheduler thread)
  GenStats st;
  try {
    LogprobsFn lpf;
    if (p.logprobs >= 0)
      lpf = [&](const std::vector<LpEntry>& es) {
        const int k = p.logprobs, n = (int)es.size();
        std::vector<float> lp(n), tlp((size_t)n * std::max(k, 1), -INFINITY);
        std::vector<int> ids((size_t)n * std::max(k, 1), -1);
        for (int i = 0; i < n; i++) {
          lp[i] = es[i].lp;
          for (size_t j = 0; j < es[i].ids.size() && (int)j < k; j++) { ids[(size_t)i * k + j] = es[i].ids[j]; tlp[(size_t)i * k + j] = es[i].lps[j]; }
        }
        lp_cb(lp.data(), ids.data(), tlp.data(), n, k, user);
      };
    st = v->sched->submit(std::vector<int>(prompt, prompt + n_prompt), p, [&](const std::vector<int>& t) {
      return cb ? cb(t.data(), (int)t.size(), user) != 0 : true;
    }, lpf);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ve_generate: %s\n", e.what());
    return -1;
  }
  if (stats_out) {
    stats_out[0] = st.prompt_tokens; stats_out[1] = st.new_tokens; stats_out[2] = st.steps;
    stats_out[3] = st.drafted; stats_out[4] = st.accepted; stats_out[5] = st.prefill_s; stats_out[6] = st.decode_s;
    stats_out[7] = st.cached_tokens;
    stats_out[8] = st.max_new;
  }
  return st.new_tokens;
}

// Runtime steering / abliteration helpers
int ve_has_steer(void* h) {
  auto* v = static_cast<VeHandle*>(h);
  return v->model->has_steer() ? 1 : 0;
}

int ve_load_steer(void* h, const char* path) {
  auto* v = static_cast<VeHandle*>(h);
  if (!path) return -1;
  bool ok = false;
  try {
    v->sched->run_exclusive([&] {
      ok = v->model->load_steer(path);
      if (ok) v->gen->prefix_clear();
    });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ve_load_steer: %s\n", e.what());
    return -1;
  }
  return ok ? 0 : -1;
}

// Calibration helper: runs `prompt` through the model (with steer=0, capturing the last token's post-MLP stream-mean
// hidden state per layer) and writes [L][D] float32 into `out`. Passing out == nullptr queries L and D only.
int ve_extract_hidden(void* h, const int* prompt, int n_prompt, float* out, int* out_layers, int* out_dim) {
  auto* v = static_cast<VeHandle*>(h);
  const int L = v->model->steer_layers();
  const int D = v->model->steer_dim();
  if (out_layers) *out_layers = L;
  if (out_dim) *out_dim = D;
  if (!out) return (L > 0 && D > 0) ? 0 : -1;
  if (L <= 0 || D <= 0 || !prompt || n_prompt <= 0) return -1;
  bool ok = false;
  try {
    v->sched->run_exclusive([&] {
      Model& m = *v->model;
      v->gen->prefix_clear();
      m.select_slot(0);
      m.reset();
      m.set_steer(0.f);
      m.set_hidden_capture(true);
      try {
        int pos = 0;
        const int cap = std::max(1, m.max_rows());
        while (pos < n_prompt) {
          const int left = n_prompt - pos;
          const int n = std::min(left, m.prefill_fit(pos, std::min(left, cap)));
          std::vector<int> chunk(prompt + pos, prompt + pos + n);
          m.step(chunk, pos);
          if (n <= m.max_r()) m.accept(n);
          pos += n;
        }
        std::vector<float> buf;
        ok = m.get_hidden_last(buf) && (int)buf.size() == L * D;
        if (ok) std::memcpy(out, buf.data(), buf.size() * sizeof(float));
      } catch (...) {
        m.set_hidden_capture(false);
        m.reset();
        throw;
      }
      m.set_hidden_capture(false);
      m.reset();
    });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ve_extract_hidden: %s\n", e.what());
    return -1;
  }
  return ok ? 0 : -1;
}

// Live engine telemetry (bandwidth + DGX Spark slow-state guard). Writes up to n doubles (12 fields) and returns count.
// [0] best_r1_ms, [1] last_step_ms, [2] last_step_r, [3] ema_r1_ms, [4] slow_state (0/1), [5] slow_episodes,
// [6] slow_steps, [7] total_decode_steps, [8] keepalive_pulses, [9] decode_bytes, [10] eff_gb_s, [11] peak_gb_s.
int ve_telemetry(void* h, double* out, int n) {
  if (!h || !out || n <= 0) return 0;
  const Telemetry t = static_cast<VeHandle*>(h)->gen->telemetry();
  const double vals[12] = {
      t.best_r1_ms, t.last_step_ms, (double)t.last_step_r, t.ema_r1_ms, t.slow_state ? 1.0 : 0.0,
      (double)t.slow_episodes, (double)t.slow_steps, (double)t.total_decode_steps, (double)t.keepalive_pulses,
      (double)t.decode_bytes, t.eff_gb_s, t.peak_gb_s,
  };
  const int k = std::min(n, 12);
  for (int i = 0; i < k; i++) out[i] = vals[i];
  return k;
}

const char* ve_version() {
  return SLIPSTREAM_VERSION;
}

}  // extern "C"
