#pragma once
// Native C++17 HTTP/1.1 + SSE streaming server directly on ve::Scheduler & ve::Generator.
// Zero external dependencies, zero Python GIL, zero ctypes/FFI overhead — builds inside the
// existing `cmake && make` flow as `slipstream-server`.
//
// Endpoints:
//   GET  /health, /v1/health       (empty 200 OK for load balancers / tool-eval-bench)
//   GET  /ui                       (embedded zero-dependency live DGX Spark dashboard)
//   GET  /telemetry, /v1/telemetry (live GB/s & DGX Spark slow-state JSON)
//   GET  /metrics                  (Prometheus text exposition format)
//   GET  /v1/models                (OpenAI model list)
//   POST /v1/completions           (token-id or raw prompt completion, stream or non-stream)
//   POST /v1/chat/completions      (chat completion + JSON grammar + <tool_call> parsing)
//   POST /v1/responses             (OpenAI Responses API, stream or non-stream)
//   POST /v1/messages              (Anthropic Messages API with real prompt-cache token counts)
#include <atomic>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "runtime/generator.h"

namespace ve::server {

struct Config {
  std::string host = "127.0.0.1";
  int port = 8080;
  std::string model_name = "slipstream";
  std::string api_key;          // optional Bearer / x-api-key auth
  std::string cors_origin = "*";
  int max_context = 32768;
  std::vector<int> stop_ids;    // default EOS / stop token IDs (e.g. from tokenizer.json / config.json)
};

// Pluggable text codec (e.g. BPE tokenizer or minimal whitespace/byte fallback for unit tests / raw token API)
struct TextCodec {
  std::function<std::vector<int>(const std::string&)> encode;
  std::function<std::string(const std::vector<int>&)> decode;
  std::function<std::string(const std::string& messages_json)> apply_chat_template;
};

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
  std::string authorization;
  std::string x_api_key;
};

// Pure HTTP request parser (exposed for unit tests without sockets)
bool parse_http_request(const std::string& raw, HttpRequest& out);
// Minimal JSON string escaper
std::string json_escape(const std::string& s);

class HttpServer {
 public:
  HttpServer(Config cfg, Model& model, Generator& gen, Scheduler& sched, TextCodec codec);
  ~HttpServer();

  // Bind socket and start accepting requests on a background thread (port 0 picks ephemeral port).
  bool start();
  int bound_port() const { return bound_port_; }
  void stop();
  // Format Prometheus text metrics snapshot
  std::string prometheus_metrics() const;
  // Format /telemetry JSON snapshot
  std::string telemetry_json() const;

 private:
  void accept_loop();
  void handle_client(int fd);
  bool check_auth(const HttpRequest& req) const;
  void send_response(int fd, int code, const char* status, const char* content_type, const std::string& body);
  void handle_generate(int fd, const HttpRequest& req, bool chat, bool responses_api, bool anthropic_api = false);

  Config cfg_;
  Model& model_;
  Generator& gen_;
  Scheduler& sched_;
  TextCodec codec_;
  int listen_fd_ = -1;
  int bound_port_ = 0;
  std::atomic<bool> stop_{false};
  std::atomic<unsigned long long> req_total_{0};
  std::atomic<unsigned long long> tok_total_{0};
  std::atomic<int> active_reqs_{0};
  std::thread accept_th_;
};

}  // namespace ve::server
