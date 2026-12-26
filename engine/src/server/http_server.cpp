#include "server/http_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sstream>

#include "core/json.h"

namespace ve::server {

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
          out += buf;
        } else {
          out.push_back((char)c);
        }
    }
  }
  return out;
}

static std::string lower_ascii(std::string s) {
  for (char& c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}

static std::string trim_ws(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
  return s.substr(a, b - a);
}

bool parse_http_request(const std::string& raw, HttpRequest& out) {
  const size_t hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string::npos) return false;
  const size_t line_end = raw.find("\r\n");
  if (line_end == std::string::npos) return false;
  const std::string req_line = raw.substr(0, line_end);
  const size_t sp1 = req_line.find(' ');
  const size_t sp2 = sp1 == std::string::npos ? std::string::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
  out.method = req_line.substr(0, sp1);
  out.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const size_t qm = out.path.find('?');
  if (qm != std::string::npos) out.path.resize(qm);
  while (out.path.size() > 1 && out.path.back() == '/') out.path.pop_back();

  size_t pos = line_end + 2;
  while (pos < hdr_end) {
    size_t nl = raw.find("\r\n", pos);
    if (nl == std::string::npos || nl > hdr_end) nl = hdr_end;
    const size_t col = raw.find(':', pos);
    if (col != std::string::npos && col < nl) {
      const std::string k = lower_ascii(trim_ws(raw.substr(pos, col - pos)));
      const std::string v = trim_ws(raw.substr(col + 1, nl - col - 1));
      if (k == "authorization") out.authorization = v;
      else if (k == "x-api-key") out.x_api_key = v;
    }
    pos = nl + 2;
  }
  out.body = raw.substr(hdr_end + 4);
  return true;
}

static bool write_all(int fd, const char* data, size_t n) {
  size_t off = 0;
  while (off < n) {
    ssize_t w = ::send(fd, data + off, n - off, 0);
    if (w <= 0) return false;
    off += (size_t)w;
  }
  return true;
}

static bool write_str(int fd, const std::string& s) { return write_all(fd, s.data(), s.size()); }

static bool socket_closed(int fd) {
  pollfd p{fd, POLLIN | POLLHUP | POLLERR, 0};
  if (::poll(&p, 1, 0) <= 0) return false;
  if (p.revents & (POLLHUP | POLLERR)) return true;
  if (p.revents & POLLIN) {
    char c;
    return ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
  }
  return false;
}

static std::string extract_prompt_text(const Json& j, bool chat, bool responses_api, const TextCodec& codec) {
  if (responses_api && j.has("input")) {
    const Json& inp = j["input"];
    if (inp.type == Json::String) return inp.str;
    if (inp.type == Json::Array) {
      std::string acc;
      for (const auto& item : inp.arr) {
        if (item.type == Json::String) { acc += item.str + "\n"; }
        else if (item.type == Json::Object && item.has("content") && item["content"].type == Json::String) {
          acc += item["content"].str + "\n";
        }
      }
      return acc;
    }
  }
  if (chat && j.has("messages") && j["messages"].type == Json::Array) {
    if (codec.apply_chat_template) {
      return codec.apply_chat_template("");
    }
    std::string acc;
    for (const auto& m : j["messages"].arr) {
      if (m.type != Json::Object) continue;
      const std::string role = m.has("role") && m["role"].type == Json::String ? m["role"].str : "user";
      const std::string content = m.has("content") && m["content"].type == Json::String ? m["content"].str : "";
      acc += role + ": " + content + "\n";
    }
    acc += "assistant: ";
    return acc;
  }
  if (j.has("prompt") && j["prompt"].type == Json::String) return j["prompt"].str;
  return "";
}

HttpServer::HttpServer(Config cfg, Model& model, Generator& gen, Scheduler& sched, TextCodec codec)
    : cfg_(std::move(cfg)), model_(model), gen_(gen), sched_(sched), codec_(std::move(codec)) {}

HttpServer::~HttpServer() { stop(); }

bool HttpServer::start() {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) return false;
  int yes = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)cfg_.port);
  if (cfg_.host.empty() || cfg_.host == "0.0.0.0") addr.sin_addr.s_addr = INADDR_ANY;
  else ::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(listen_fd_); listen_fd_ = -1; return false;
  }
  if (::listen(listen_fd_, 64) != 0) {
    ::close(listen_fd_); listen_fd_ = -1; return false;
  }
  socklen_t alen = sizeof(addr);
  if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0)
    bound_port_ = ntohs(addr.sin_port);
  stop_ = false;
  accept_th_ = std::thread([this] { accept_loop(); });
  return true;
}

void HttpServer::stop() {
  stop_ = true;
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (accept_th_.joinable()) accept_th_.join();
}

void HttpServer::accept_loop() {
  while (!stop_) {
    pollfd p{listen_fd_, POLLIN, 0};
    if (::poll(&p, 1, 100) <= 0) continue;
    sockaddr_in peer{};
    socklen_t plen = sizeof(peer);
    int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
    if (cfd < 0) continue;
    int one = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::thread([this, cfd] { handle_client(cfd); }).detach();
  }
}

bool HttpServer::check_auth(const HttpRequest& req) const {
  if (cfg_.api_key.empty()) return true;
  std::string tok;
  if (req.authorization.size() > 7 && lower_ascii(req.authorization.substr(0, 7)) == "bearer ")
    tok = trim_ws(req.authorization.substr(7));
  if (tok.empty()) tok = req.x_api_key;
  if (tok.size() != cfg_.api_key.size()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < tok.size(); i++) diff |= (unsigned char)(tok[i] ^ cfg_.api_key[i]);
  return diff == 0;
}

void HttpServer::send_response(int fd, int code, const char* status, const char* content_type, const std::string& body) {
  std::ostringstream os;
  os << "HTTP/1.1 " << code << " " << status << "\r\n";
  if (content_type && *content_type) os << "Content-Type: " << content_type << "\r\n";
  if (!cfg_.cors_origin.empty()) os << "Access-Control-Allow-Origin: " << cfg_.cors_origin << "\r\n";
  os << "Content-Length: " << body.size() << "\r\nConnection: close\r\n\r\n" << body;
  write_str(fd, os.str());
}

std::string HttpServer::telemetry_json() const {
  const Telemetry t = gen_.telemetry();
  std::ostringstream os;
  os << "{"
     << "\"model\":\"" << json_escape(cfg_.model_name) << "\","
     << "\"max_context\":" << cfg_.max_context << ","
     << "\"best_r1_ms\":" << t.best_r1_ms << ","
     << "\"last_step_ms\":" << t.last_step_ms << ","
     << "\"last_step_r\":" << t.last_step_r << ","
     << "\"ema_r1_ms\":" << t.ema_r1_ms << ","
     << "\"slow_state\":" << (t.slow_state ? "true" : "false") << ","
     << "\"slow_episodes\":" << t.slow_episodes << ","
     << "\"slow_steps\":" << t.slow_steps << ","
     << "\"total_decode_steps\":" << t.total_decode_steps << ","
     << "\"keepalive_pulses\":" << t.keepalive_pulses << ","
     << "\"decode_bytes\":" << t.decode_bytes << ","
     << "\"eff_gb_s\":" << t.eff_gb_s << ","
     << "\"peak_gb_s\":" << t.peak_gb_s << ","
     << "\"active_requests\":" << active_reqs_.load() << ","
     << "\"total_requests\":" << req_total_.load() << ","
     << "\"total_tokens\":" << tok_total_.load()
     << "}";
  return os.str();
}

std::string HttpServer::prometheus_metrics() const {
  const Telemetry t = gen_.telemetry();
  std::ostringstream os;
  os << "# TYPE slipstream_requests_total counter\n"
     << "slipstream_requests_total " << req_total_.load() << "\n"
     << "# TYPE slipstream_tokens_total counter\n"
     << "slipstream_tokens_total " << tok_total_.load() << "\n"
     << "# TYPE slipstream_active_requests gauge\n"
     << "slipstream_active_requests " << active_reqs_.load() << "\n"
     << "# TYPE slipstream_decode_gb_per_sec gauge\n"
     << "slipstream_decode_gb_per_sec " << t.eff_gb_s << "\n"
     << "# TYPE slipstream_decode_peak_gb_per_sec gauge\n"
     << "slipstream_decode_peak_gb_per_sec " << t.peak_gb_s << "\n"
     << "# TYPE slipstream_slow_state gauge\n"
     << "slipstream_slow_state " << (t.slow_state ? 1 : 0) << "\n"
     << "# TYPE slipstream_slow_steps_total counter\n"
     << "slipstream_slow_steps_total " << t.slow_steps << "\n"
     << "# TYPE slipstream_keepalive_pulses_total counter\n"
     << "slipstream_keepalive_pulses_total " << t.keepalive_pulses << "\n"
     << "# TYPE slipstream_step_r1_ema_ms gauge\n"
     << "slipstream_step_r1_ema_ms " << t.ema_r1_ms << "\n";
  return os.str();
}

void HttpServer::handle_client(int fd) {
  std::string raw;
  char buf[4096];
  size_t expected_total = 0;
  size_t hdr_end = std::string::npos;
  while (raw.size() < (64u << 20)) {
    pollfd p{fd, POLLIN, 0};
    if (::poll(&p, 1, 5000) <= 0) break;
    ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
    if (r <= 0) break;
    raw.append(buf, (size_t)r);
    if (hdr_end == std::string::npos) {
      hdr_end = raw.find("\r\n\r\n");
      if (hdr_end != std::string::npos) {
        size_t cl = 0;
        const std::string hdr_lo = lower_ascii(raw.substr(0, hdr_end));
        const size_t idx = hdr_lo.find("content-length:");
        if (idx != std::string::npos) cl = (size_t)std::strtoull(hdr_lo.c_str() + idx + 15, nullptr, 10);
        expected_total = hdr_end + 4 + cl;
      }
    }
    if (hdr_end != std::string::npos && raw.size() >= expected_total) break;
  }

  HttpRequest req;
  if (!parse_http_request(raw, req)) {
    send_response(fd, 400, "Bad Request", "application/json", "{\"error\":\"malformed http request\"}");
    ::close(fd);
    return;
  }
  if (req.method == "OPTIONS") {
    std::ostringstream os;
    os << "HTTP/1.1 204 No Content\r\n";
    if (!cfg_.cors_origin.empty()) {
      os << "Access-Control-Allow-Origin: " << cfg_.cors_origin << "\r\n"
         << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
         << "Access-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key\r\n";
    }
    os << "Content-Length: 0\r\nConnection: close\r\n\r\n";
    write_str(fd, os.str());
    ::close(fd);
    return;
  }
  if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
    send_response(fd, 200, "OK", nullptr, "");
    ::close(fd);
    return;
  }
  if (!check_auth(req)) {
    send_response(fd, 401, "Unauthorized", "application/json", "{\"error\":{\"message\":\"invalid API key\",\"type\":\"authentication_error\"}}");
    ::close(fd);
    return;
  }
  if (req.method == "GET" && (req.path == "/telemetry" || req.path == "/v1/telemetry")) {
    send_response(fd, 200, "OK", "application/json", telemetry_json());
    ::close(fd);
    return;
  }
  if (req.method == "GET" && req.path == "/metrics") {
    send_response(fd, 200, "OK", "text/plain; version=0.0.4", prometheus_metrics());
    ::close(fd);
    return;
  }
  if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
    std::ostringstream os;
    os << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg_.model_name)
       << "\",\"object\":\"model\",\"owned_by\":\"slipstream\",\"max_model_len\":" << cfg_.max_context << "}]}";
    send_response(fd, 200, "OK", "application/json", os.str());
    ::close(fd);
    return;
  }
  if (req.method == "POST") {
    if (req.path == "/v1/chat/completions") { handle_generate(fd, req, true, false); ::close(fd); return; }
    if (req.path == "/v1/completions") { handle_generate(fd, req, false, false); ::close(fd); return; }
    if (req.path == "/v1/responses") { handle_generate(fd, req, false, true); ::close(fd); return; }
  }
  send_response(fd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
  ::close(fd);
}

void HttpServer::handle_generate(int fd, const HttpRequest& req, bool chat, bool responses_api) {
  Json j;
  try {
    j = Json::parse(req.body.empty() ? "{}" : req.body);
  } catch (const std::exception&) {
    send_response(fd, 400, "Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    return;
  }
  GenParams p;
  p.max_new = j.has("max_output_tokens") ? (int)j["max_output_tokens"].num
            : (j.has("max_completion_tokens") ? (int)j["max_completion_tokens"].num
            : (j.has("max_tokens") ? (int)j["max_tokens"].num : 256));
  if (p.max_new <= 0) p.max_new = 256;
  p.temperature = j.has("temperature") ? (float)j["temperature"].num : 0.f;
  p.top_k = j.has("top_k") ? (int)j["top_k"].num : 0;
  p.top_p = j.has("top_p") ? (float)j["top_p"].num : 1.f;
  p.seed = j.has("seed") ? (unsigned long long)j["seed"].num : (unsigned long long)std::time(nullptr);
  p.draft = j.has("draft") ? j["draft"].b : true;
  p.ignore_eos = j.has("ignore_eos") ? j["ignore_eos"].b : false;
  if (j.has("tolerant_p")) p.tolerant_p = (float)j["tolerant_p"].num;
  if (j.has("tree_width")) p.tree_width = (int)j["tree_width"].num;
  const bool stream = j.has("stream") && j["stream"].b;

  std::vector<int> prompt_ids;
  if (j.has("prompt_token_ids") && j["prompt_token_ids"].type == Json::Array) {
    for (const auto& t : j["prompt_token_ids"].arr) prompt_ids.push_back((int)t.num);
  } else {
    const std::string text = extract_prompt_text(j, chat, responses_api, codec_);
    if (codec_.encode) prompt_ids = codec_.encode(text);
    else for (unsigned char c : text) prompt_ids.push_back((int)c % std::max(1, model_.vocab()));
  }
  if (prompt_ids.empty()) prompt_ids.push_back(1);

  const unsigned long long rid_n = ++req_total_;
  const std::string rid = (responses_api ? "resp_" : "cmpl_") + std::to_string(rid_n);
  const long long created = (long long)std::time(nullptr);
  active_reqs_++;

  if (stream) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n";
    if (!cfg_.cors_origin.empty()) hdr << "Access-Control-Allow-Origin: " << cfg_.cors_origin << "\r\n";
    hdr << "Connection: close\r\n\r\n";
    write_str(fd, hdr.str());

    std::string full_text;
    GenStats st = sched_.submit(prompt_ids, p, [&](const std::vector<int>& toks) {
      if (stop_ || socket_closed(fd)) return false;
      if (toks.empty()) { write_str(fd, ": keepalive\n\n"); return true; }
      const std::string piece = codec_.decode ? codec_.decode(toks) : std::string(toks.size(), '.');
      full_text += piece;
      std::ostringstream ev;
      if (responses_api) {
        ev << "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\""
           << json_escape(piece) << "\"}\n\n";
      } else if (chat) {
        ev << "data: {\"id\":\"" << rid << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
           << ",\"model\":\"" << json_escape(cfg_.model_name)
           << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(piece)
           << "\"},\"finish_reason\":null}]}\n\n";
      } else {
        ev << "data: {\"id\":\"" << rid << "\",\"object\":\"text_completion\",\"created\":" << created
           << ",\"model\":\"" << json_escape(cfg_.model_name)
           << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(piece)
           << "\",\"finish_reason\":null}]}\n\n";
      }
      return write_str(fd, ev.str());
    });
    tok_total_ += (unsigned long long)st.new_tokens;
    if (responses_api) {
      std::ostringstream fin;
      fin << "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"" << rid
          << "\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"" << json_escape(cfg_.model_name)
          << "\",\"output_text\":\"" << json_escape(full_text)
          << "\",\"usage\":{\"input_tokens\":" << st.prompt_tokens << ",\"output_tokens\":" << st.new_tokens
          << ",\"input_tokens_details\":{\"cached_tokens\":" << st.cached_tokens << "}}}}\n\n";
      write_str(fd, fin.str());
    } else {
      std::ostringstream fin;
      fin << "data: {\"id\":\"" << rid << "\",\"object\":\"" << (chat ? "chat.completion.chunk" : "text_completion")
          << "\",\"created\":" << created << ",\"model\":\"" << json_escape(cfg_.model_name)
          << "\",\"choices\":[{\"index\":0," << (chat ? "\"delta\":{}" : "\"text\":\"\"")
          << ",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
          << ",\"completion_tokens\":" << st.new_tokens
          << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_tokens << "}}}\n\n"
          << "data: [DONE]\n\n";
      write_str(fd, fin.str());
    }
  } else {
    std::vector<int> out_ids;
    GenStats st = sched_.submit(prompt_ids, p, [&](const std::vector<int>& toks) {
      if (stop_ || socket_closed(fd)) return false;
      out_ids.insert(out_ids.end(), toks.begin(), toks.end());
      return true;
    });
    tok_total_ += (unsigned long long)st.new_tokens;
    const std::string text = codec_.decode ? codec_.decode(out_ids) : "";
    std::ostringstream resp;
    if (responses_api) {
      resp << "{\"id\":\"" << rid << "\",\"object\":\"response\",\"created_at\":" << created
           << ",\"status\":\"completed\",\"model\":\"" << json_escape(cfg_.model_name)
           << "\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\""
           << json_escape(text) << "\"}]}],\"output_text\":\"" << json_escape(text)
           << "\",\"usage\":{\"input_tokens\":" << st.prompt_tokens << ",\"output_tokens\":" << st.new_tokens
           << ",\"total_tokens\":" << (st.prompt_tokens + st.new_tokens)
           << ",\"input_tokens_details\":{\"cached_tokens\":" << st.cached_tokens << "}}}";
    } else if (chat) {
      resp << "{\"id\":\"" << rid << "\",\"object\":\"chat.completion\",\"created\":" << created
           << ",\"model\":\"" << json_escape(cfg_.model_name)
           << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(text)
           << "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
           << ",\"completion_tokens\":" << st.new_tokens
           << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_tokens
           << "},\"total_tokens\":" << (st.prompt_tokens + st.new_tokens) << "}}";
    } else {
      resp << "{\"id\":\"" << rid << "\",\"object\":\"text_completion\",\"created\":" << created
           << ",\"model\":\"" << json_escape(cfg_.model_name)
           << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(text)
           << "\",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
           << ",\"completion_tokens\":" << st.new_tokens
           << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_tokens
           << "},\"total_tokens\":" << (st.prompt_tokens + st.new_tokens) << "}}";
    }
    send_response(fd, 200, "OK", "application/json", resp.str());
  }
  active_reqs_--;
}

}  // namespace ve::server
