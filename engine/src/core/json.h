#pragma once
// Minimal JSON DOM (objects, arrays, strings, numbers, bools, null) for index/config files.
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ve {

class Json {
 public:
  enum Type { Null, Bool, Number, String, Array, Object };
  Type type = Null;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Json> arr;
  std::map<std::string, Json> obj;

  static Json parse(const std::string& text);
  static Json parse_file(const std::string& path);

  const Json& operator[](const std::string& k) const;
  const Json& operator[](size_t i) const { return arr.at(i); }
  bool has(const std::string& k) const { return type == Object && obj.count(k); }
  double as_double() const;
  long long as_int() const { return (long long)as_double(); }
  const std::string& as_str() const;
  size_t size() const { return type == Array ? arr.size() : obj.size(); }
};

}  // namespace ve
