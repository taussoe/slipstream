#include "safetensors.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#include "check.h"

namespace ve {

const char* dtype_name(DType d) {
  switch (d) {
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::BF16: return "BF16";
    case DType::F8_E4M3: return "F8_E4M3";
    case DType::U8: return "U8";
    case DType::I8: return "I8";
    case DType::I32: return "I32";
    case DType::U32: return "U32";
    case DType::I64: return "I64";
    case DType::U16: return "U16";
    case DType::I16: return "I16";
    case DType::BOOL: return "BOOL";
    default: return "UNKNOWN";
  }
}

size_t dtype_size(DType d) {
  switch (d) {
    case DType::F32: case DType::I32: case DType::U32: return 4;
    case DType::F16: case DType::BF16: case DType::U16: case DType::I16: return 2;
    case DType::I64: return 8;
    case DType::F8_E4M3: case DType::U8: case DType::I8: case DType::BOOL: return 1;
    default: return 0;
  }
}

static DType parse_dtype(const std::string& s) {
  if (s == "F32") return DType::F32;
  if (s == "F16") return DType::F16;
  if (s == "BF16") return DType::BF16;
  if (s == "F8_E4M3") return DType::F8_E4M3;
  if (s == "U8") return DType::U8;
  if (s == "I8") return DType::I8;
  if (s == "I32") return DType::I32;
  if (s == "U32") return DType::U32;
  if (s == "I64") return DType::I64;
  if (s == "U16") return DType::U16;
  if (s == "I16") return DType::I16;
  if (s == "BOOL") return DType::BOOL;
  return DType::UNKNOWN;
}

int64_t TensorInfo::numel() const {
  int64_t n = 1;
  for (auto d : shape) n *= d;
  return n;
}

// --- just enough JSON for safetensors headers: objects, arrays, strings, integers ---
namespace {
struct Json {
  const char* p;
  const char* end;
  void ws() { while (p < end && std::isspace((unsigned char)*p)) p++; }
  void expect(char c) {
    ws();
    VE_CHECK(p < end && *p == c, "json: expected '%c' got '%c'", c, p < end ? *p : '?');
    p++;
  }
  bool peek(char c) { ws(); return p < end && *p == c; }
  std::string str() {
    expect('"');
    std::string s;
    while (p < end && *p != '"') {
      if (*p == '\\') { p++; VE_CHECK(p < end, "json: bad escape"); }
      s += *p++;
    }
    expect('"');
    return s;
  }
  int64_t integer() {
    ws();
    char* e;
    long long v = std::strtoll(p, &e, 10);
    VE_CHECK(e != p, "json: expected integer");
    p = e;
    return v;
  }
  void skip() {  // skip any value
    ws();
    if (*p == '"') { str(); return; }
    if (*p == '{') {
      p++;
      if (peek('}')) { p++; return; }
      do { str(); expect(':'); skip(); } while (peek(',') && ++p);
      expect('}');
      return;
    }
    if (*p == '[') {
      p++;
      if (peek(']')) { p++; return; }
      do { skip(); } while (peek(',') && ++p);
      expect(']');
      return;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']') p++;  // number / literal
  }
};
}  // namespace

void SafeTensors::index_file(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  VE_CHECK(fd >= 0, "open %s", path.c_str());
  uint64_t hlen = 0;
  VE_CHECK(::pread(fd, &hlen, 8, 0) == 8, "read header len %s", path.c_str());
  std::string header(hlen, '\0');
  VE_CHECK(::pread(fd, header.data(), hlen, 8) == (ssize_t)hlen, "read header %s", path.c_str());
  ::close(fd);
  const uint64_t data_start = 8 + hlen;

  Json j{header.data(), header.data() + header.size()};
  j.expect('{');
  if (!j.peek('}')) {
    do {
      std::string name = j.str();
      j.expect(':');
      if (name == "__metadata__") { j.skip(); continue; }
      TensorInfo t;
      t.name = name;
      t.file = path;
      uint64_t b = 0, e = 0;
      j.expect('{');
      do {
        std::string key = j.str();
        j.expect(':');
        if (key == "dtype") t.dtype = parse_dtype(j.str());
        else if (key == "shape") {
          j.expect('[');
          if (!j.peek(']')) do { t.shape.push_back(j.integer()); } while (j.peek(',') && ++j.p);
          j.expect(']');
        } else if (key == "data_offsets") {
          j.expect('['); b = j.integer(); j.expect(','); e = j.integer(); j.expect(']');
        } else j.skip();
      } while (j.peek(',') && ++j.p);
      j.expect('}');
      t.offset = data_start + b;
      t.nbytes = e - b;
      VE_CHECK(t.dtype != DType::UNKNOWN, "unknown dtype for %s", name.c_str());
      VE_CHECK((uint64_t)t.numel() * dtype_size(t.dtype) == t.nbytes, "size mismatch for %s", name.c_str());
      tensors_[name] = std::move(t);
    } while (j.peek(',') && ++j.p);
  }
  j.expect('}');
}

SafeTensors::SafeTensors(const std::string& dir) {
  DIR* d = opendir(dir.c_str());
  VE_CHECK(d, "opendir %s", dir.c_str());
  while (dirent* e = readdir(d)) {
    std::string n = e->d_name;
    if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files_.push_back(dir + "/" + n);
  }
  closedir(d);
  std::sort(files_.begin(), files_.end());
  VE_CHECK(!files_.empty(), "no .safetensors in %s", dir.c_str());
  for (auto& f : files_) index_file(f);
}

const TensorInfo* SafeTensors::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const TensorInfo& SafeTensors::get(const std::string& name) const {
  const TensorInfo* t = find(name);
  VE_CHECK(t, "tensor not found: %s", name.c_str());
  return *t;
}

}  // namespace ve
