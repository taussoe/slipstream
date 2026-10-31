#pragma once
// Minimal safetensors reader: parses the JSON header of each shard and indexes tensors by name.
// Data is never mmapped; the loader streams byte ranges with pread (see loader.h).
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ve {

enum class DType { F32, F16, BF16, F8_E4M3, U8, I8, I32, U32, I64, U16, I16, BOOL, UNKNOWN };

const char* dtype_name(DType d);
size_t dtype_size(DType d);

struct TensorInfo {
  std::string name;
  DType dtype = DType::UNKNOWN;
  std::vector<int64_t> shape;
  std::string file;      // shard path
  uint64_t offset = 0;   // absolute byte offset in the shard file
  uint64_t nbytes = 0;
  int64_t numel() const;
};

class SafeTensors {
 public:
  // Opens every *.safetensors file in `dir` (a HF snapshot dir) and indexes all tensors.
  explicit SafeTensors(const std::string& dir);
  const TensorInfo& get(const std::string& name) const;
  const TensorInfo* find(const std::string& name) const;
  const std::map<std::string, TensorInfo>& all() const { return tensors_; }
  const std::vector<std::string>& files() const { return files_; }

 private:
  void index_file(const std::string& path);
  std::map<std::string, TensorInfo> tensors_;
  std::vector<std::string> files_;
};

}  // namespace ve
