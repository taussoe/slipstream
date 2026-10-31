// vload: load a slipstream weight dir onto the GPU and report sizes/time.  usage: vload <dir> [arena_GB]
#include <cstdio>
#include <cstdlib>

#include "core/vbin.h"

using namespace ve;

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s <dir> [arena_GB]\n", argv[0]); return 1; }
  const double gb = argc > 2 ? std::atof(argv[2]) : 100.0;
  Arena arena((size_t)(gb * 1e9));
  Loader loader;
  VBin vb(argv[1], arena, loader, {"ngram_embedding."});
  const Json& c = vb.config();
  std::printf("model layers=%lld hidden=%lld experts=%lld; arena used %.2f GB\n", c["num_hidden_layers"].as_int(),
              c["hidden_size"].as_int(), c["num_experts"].as_int(), arena.used() / 1e9);
  const Fp4Matrix& m = vb.fp4("lm_head.weight");
  std::printf("lm_head fp4 n=%d k=%d scale2=%g\n", m.n, m.k, m.scale2);
  return 0;
}
