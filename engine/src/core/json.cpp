#include "json.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "check.h"

namespace ve {

namespace {
struct P {
  const char* p;
  const char* e;
  void ws() { while (p < e && std::isspace((unsigned char)*p)) p++; }
  char peek() { ws(); return p < e ? *p : '\0'; }
  void expect(char c) {
    ws();
    VE_CHECK(p < e && *p == c, "json: expected '%c' at offset", c);
    p++;
  }
  std::string string() {
    expect('"');
    std::string s;
    while (p < e && *p != '"') {
      if (*p == '\\') {
        p++;
        VE_CHECK(p < e, "json: bad escape");
        switch (*p) {
          case 'n': s += '\n'; break;
          case 't': s += '\t'; break;
          case 'r': s += '\r'; break;
          case 'b': s += '\b'; break;
          case 'f': s += '\f'; break;
          case 'u': {  // keep \uXXXX as UTF-8 for the BMP
            VE_CHECK(e - p > 4, "json: bad \\u");
            unsigned cp = std::strtoul(std::string(p + 1, p + 5).c_str(), nullptr, 16);
            p += 4;
            if (cp < 0x80) s += (char)cp;
            else if (cp < 0x800) { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 0x3F)); }
            else { s += (char)(0xE0 | (cp >> 12)); s += (char)(0x80 | ((cp >> 6) & 0x3F)); s += (char)(0x80 | (cp & 0x3F)); }
            break;
          }
          default: s += *p;
        }
        p++;
      } else {
        s += *p++;
      }
    }
    expect('"');
    return s;
  }
  Json value() {
    Json j;
    char c = peek();
    if (c == '{') {
      j.type = Json::Object; p++;
      if (peek() == '}') { p++; return j; }
      while (true) {
        std::string k = string();
        expect(':');
        j.obj.emplace(std::move(k), value());
        if (peek() == ',') { p++; continue; }
        expect('}');
        return j;
      }
    }
    if (c == '[') {
      j.type = Json::Array; p++;
      if (peek() == ']') { p++; return j; }
      while (true) {
        j.arr.push_back(value());
        if (peek() == ',') { p++; continue; }
        expect(']');
        return j;
      }
    }
    if (c == '"') { j.type = Json::String; j.str = string(); return j; }
    if (!std::strncmp(p, "true", 4)) { j.type = Json::Bool; j.b = true; p += 4; return j; }
    if (!std::strncmp(p, "false", 5)) { j.type = Json::Bool; p += 5; return j; }
    if (!std::strncmp(p, "null", 4)) { p += 4; return j; }
    char* end;
    j.num = std::strtod(p, &end);
    VE_CHECK(end != p, "json: unexpected character '%c'", *p);
    j.type = Json::Number;
    p = end;
    return j;
  }
};
}  // namespace

Json Json::parse(const std::string& text) {
  P p{text.data(), text.data() + text.size()};
  return p.value();
}

Json Json::parse_file(const std::string& path) {
  std::ifstream f(path);
  VE_CHECK(f.good(), "open %s", path.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return parse(ss.str());
}

const Json& Json::operator[](const std::string& k) const {
  auto it = obj.find(k);
  VE_CHECK(type == Object && it != obj.end(), "json: missing key '%s'", k.c_str());
  return it->second;
}

double Json::as_double() const {
  VE_CHECK(type == Number || type == Bool, "json: not a number");
  return type == Bool ? (b ? 1 : 0) : num;
}

const std::string& Json::as_str() const {
  VE_CHECK(type == String, "json: not a string");
  return str;
}

}  // namespace ve
