// Standalone native C++17 Slipstream HTTP/SSE server binary (`slipstream-server`).
// Links directly against the engine libraries with zero Python / ctypes overhead.
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <thread>

#include "comm/comm.h"
#include "models/dsv41.h"
#include "models/glimmer.h"
#include "models/glm5.h"
#include "models/inkling2.h"
#include "models/qwen35.h"
#include "models/qwen4exp.h"
#include "models/universal.h"
#include "runtime/generator.h"
#include "server/bpe_tokenizer.h"
#include "server/http_server.h"
#include "slipstream_version.h"

namespace {
std::atomic<bool> g_quit{false};
void on_sig(int) { g_quit = true; }

std::unique_ptr<ve::Comm> make_comm() {
  const char* r = std::getenv("VE_TP_RANK");
  if (!r) return nullptr;
  const char* ib = std::getenv("VE_TP_IB");
  return std::make_unique<ve::Comm>(std::atoi(r), ib ? ib : "rocep1s0f1,roceP2p1s0f1", "", 29555,
                                    ve::Comm::slot_size((size_t)ve::Qwen4Exp::MAX_ROWS / 2 * 2560 * 4));
}

std::unique_ptr<ve::Model> open_model(const std::string& dir, double gb, ve::Comm* comm) {
  std::ifstream f(dir + "/index.json");
  char head[4096] = {};
  f.read(head, sizeof(head) - 1);
  const std::string s(head);
  if (s.find("\"glm5_next\"") != std::string::npos) return std::make_unique<ve::Glm5>(dir, gb, comm);
  if (s.find("\"qwen3_5\"") != std::string::npos) return std::make_unique<ve::Qwen35>(dir, gb, comm);
  if (s.find("\"muse_glimmer\"") != std::string::npos) return std::make_unique<ve::MuseGlimmer>(dir, gb, comm);
  if (s.find("\"inkling2_loop\"") != std::string::npos) return std::make_unique<ve::Inkling2>(dir, gb, comm);
  if (s.find("\"universal\"") != std::string::npos || s.find("\"llama\"") != std::string::npos ||
      s.find("\"mistral\"") != std::string::npos || s.find("\"gemma\"") != std::string::npos)
    return std::make_unique<ve::models::UniversalModel>(dir, gb, comm);
  if (s.find("\"deepseek_v41\"") != std::string::npos) {
    const char* pr = std::getenv("VE_PF_ROWS");
    const char* mp = std::getenv("VE_MAX_POS");
    return std::make_unique<ve::Dsv41>(dir, ve::Dsv41::overlay_dir(dir), gb, comm,
                                       mp ? std::atoi(mp) : 16384, pr ? std::atoi(pr) : 512);
  }
  return std::make_unique<ve::Qwen4Exp>(dir, gb, comm);
}
}  // namespace

int main(int argc, char** argv) {
  std::string weights, tok_json, snapshot_dir;
  double arena_gb = 110.0;
  if (const char* e = std::getenv("VE_ARENA_GB"); e && *e) arena_gb = std::atof(e);
  ve::server::Config cfg;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--version" || a == "-V") {
      std::printf("slipstream-server %s\n", SLIPSTREAM_VERSION);
      return 0;
    }
    if (a == "--weights" && i + 1 < argc) weights = argv[++i];
    else if (a == "--tokenizer" && i + 1 < argc) tok_json = argv[++i];
    else if (a == "--snapshot" && i + 1 < argc) snapshot_dir = argv[++i];
    else if (a == "--host" && i + 1 < argc) cfg.host = argv[++i];
    else if (a == "--port" && i + 1 < argc) cfg.port = std::atoi(argv[++i]);
    else if ((a == "--arena-gb" || a == "--arena") && i + 1 < argc) arena_gb = std::atof(argv[++i]);
    else if ((a == "--model-name" || a == "--model") && i + 1 < argc) cfg.model_name = argv[++i];
    else if (a == "--api-key" && i + 1 < argc) cfg.api_key = argv[++i];
    else if (a == "--no-split-reasoning") { /* accepted for vserve.py CLI parity */ }
  }
  if (tok_json.empty() && !snapshot_dir.empty()) {
    tok_json = snapshot_dir + "/tokenizer.json";
  }
  if (weights.empty()) {
    std::fprintf(stderr, "usage: slipstream-server --weights <dir> [--snapshot <dir>|--tokenizer <tokenizer.json>] [--host 127.0.0.1] [--port 8080] [--arena-gb 110] [--model-name NAME]\n");
    return 1;
  }
  std::signal(SIGINT, on_sig);
  std::signal(SIGTERM, on_sig);

  auto comm = make_comm();
  auto model = open_model(weights, arena_gb, comm.get());
  ve::Generator gen(*model);
  model->wait_host_prefetch();
  gen.calibrate();
  if (!tok_json.empty()) gen.set_grammars(tok_json);
  if (model->max_pos() > 0) cfg.max_context = model->max_pos();
  ve::Scheduler sched(*model, gen);

  ve::server::BpeTokenizer bpe;
  ve::server::TextCodec codec;
  if (!tok_json.empty()) {
    if (bpe.load(tok_json)) {
      std::fprintf(stderr, "[slipstream-server] loaded native C++17 BPE tokenizer (%d vocab, eos=%d)\n",
                   bpe.vocab_size(), bpe.eos_id());
      if (bpe.eos_id() >= 0) cfg.stop_ids.push_back(bpe.eos_id());
      codec.encode = [&bpe](const std::string& t) { return bpe.encode(t); };
      codec.decode = [&bpe](const std::vector<int>& ids) { return bpe.decode(ids, true); };
    } else {
      std::fprintf(stderr, "[slipstream-server] warning: could not parse BPE tokenizer %s; falling back to byte codec\n",
                   tok_json.c_str());
    }
  }
  ve::server::HttpServer srv(cfg, *model, gen, sched, codec);
  if (!srv.start()) {
    std::fprintf(stderr, "slipstream-server: failed to bind %s:%d\n", cfg.host.c_str(), cfg.port);
    return 1;
  }
  std::fprintf(stderr, "[slipstream-server] v%s %s listening on http://%s:%d/v1 (native C++17)\n",
               SLIPSTREAM_VERSION, cfg.model_name.c_str(), cfg.host.c_str(), srv.bound_port());
  while (!g_quit) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  srv.stop();
  gen.prefix_flush();
  model->stop_follower();
  return 0;
}
