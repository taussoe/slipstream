// vinspect: index a HF snapshot directory and summarise it.
//   vinspect <snapshot_dir>                 totals per dtype + tensor count
//   vinspect <snapshot_dir> <substring>     list matching tensors (name dtype shape bytes)
//   vinspect <snapshot_dir> --load <name>   stream one tensor to the GPU and report GB/s
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "core/check.h"
#include "core/memory.h"
#include "core/safetensors.h"

using namespace ve;

static std::string shape_str(const TensorInfo& t) {
  std::string s = "[";
  for (size_t i = 0; i < t.shape.size(); i++) s += (i ? "," : "") + std::to_string(t.shape[i]);
  return s + "]";
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s snapshot_dir [filter | --load name]\n", argv[0]); return 1; }
  SafeTensors st(argv[1]);
  if (argc == 4 && !std::strcmp(argv[2], "--load")) {
    const TensorInfo& t = st.get(argv[3]);
    Arena arena(t.nbytes + 4096);
    Loader loader;
    void* dst = arena.alloc(t.nbytes);
    auto t0 = std::chrono::steady_clock::now();
    loader.read_to_device(t.file, t.offset, t.nbytes, dst);
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s %s %s %.1f MB in %.3f s = %.2f GB/s\n", t.name.c_str(), dtype_name(t.dtype),
                shape_str(t).c_str(), t.nbytes / 1e6, s, t.nbytes / s / 1e9);
    return 0;
  }
  if (argc == 3) {
    for (auto& [name, t] : st.all())
      if (name.find(argv[2]) != std::string::npos)
        std::printf("%-90s %-8s %-22s %12llu\n", name.c_str(), dtype_name(t.dtype), shape_str(t).c_str(),
                    (unsigned long long)t.nbytes);
    return 0;
  }
  std::map<std::string, std::pair<size_t, uint64_t>> by;
  uint64_t total = 0;
  for (auto& [name, t] : st.all()) {
    auto& e = by[dtype_name(t.dtype)];
    e.first++; e.second += t.nbytes; total += t.nbytes;
  }
  std::printf("%zu files, %zu tensors, %.2f GB\n", st.files().size(), st.all().size(), total / 1e9);
  for (auto& [d, e] : by) std::printf("  %-8s %6zu tensors %10.2f GB\n", d.c_str(), e.first, e.second / 1e9);
  return 0;
}
